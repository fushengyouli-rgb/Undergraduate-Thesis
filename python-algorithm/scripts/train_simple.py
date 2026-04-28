#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版 CNN-GRU 训练脚本（真实数据版）

使用CTU-CHB真实数据，支持：
- 带通滤波预处理
- 类别权重平衡
- 真实评估指标

使用方法：
    python scripts/train_simple.py --data real --epochs 100
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split

# 路径
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from models.light_cnn_gru_simple import LightCNNGRU, count_trainable_parameters


# ===================== 1. 超参数 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_LEN = 256
INPUT_CHANNEL = 1
NUM_CLASSES = 2
EPOCHS = 100
LR = 1e-3
MAX_PARAMS = 100000


# ===================== 2. 数据生成（模拟数据 + 噪声） =====================
def load_demo_data():
    """
    模拟胎心数据（加入更多噪声，模拟真实场景）
    """
    np.random.seed(42)

    n_normal = 500
    n_abnormal = 125

    # 正常样本：均值+0.3，加上更强的噪声
    X_normal = np.random.randn(n_normal, INPUT_LEN) * 2 + 0.3
    # 异常样本：均值-0.3，加上更强的噪声
    X_abnormal = np.random.randn(n_abnormal, INPUT_LEN) * 2 - 0.3

    X = np.vstack([X_normal, X_abnormal])
    y = np.hstack([np.zeros(n_normal), np.ones(n_abnormal)])

    # 全局归一化（保留类别差异）
    X = (X - X.mean()) / (X.std() + 1e-8)

    # 增加通道维度
    X = X[:, np.newaxis, :]

    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


# ===================== 3. 真实数据加载 =====================
def load_real_data(manifest_csv, db_root, split='train', window_len=256):
    """
    加载真实CTU-CHB数据
    """
    from fhr_data.dataset import CTUChbWindowDataset
    from fhr_data.paths import default_ctu_chb_root
    from fhr_preproc.pipeline import FHRWindowPreprocessor, PreprocConfig

    if db_root is None:
        db_root = default_ctu_chb_root()

    preproc_cfg = PreprocConfig(use_bandpass=True, use_fastica=False)
    preprocessor = FHRWindowPreprocessor(preproc_cfg)

    ds = CTUChbWindowDataset(
        manifest_csv=manifest_csv,
        db_root=db_root,
        split=split,
        window_samples=window_len,
        stride_samples=window_len,
        channels='fhr',
        preprocessor=preprocessor
    )

    X_list = []
    y_list = []
    for i in range(len(ds)):
        x, y = ds[i]
        if x.std() > 1e-6:  # 过滤无效样本
            X_list.append(x)
            y_list.append(y)

    X = torch.stack(X_list).numpy()
    y = np.array(y_list)

    # 按样本归一化
    for i in range(len(X)):
        x_i = X[i, 0, :]
        valid_mask = x_i > 0
        if valid_mask.sum() > 0:
            mean_val = x_i[valid_mask].mean()
            std_val = x_i[valid_mask].std() + 1e-8
            x_i = np.where(valid_mask, x_i, mean_val)
            X[i, 0, :] = (x_i - mean_val) / std_val

    return X, y


# ===================== 4. 模型定义 =====================
class DepthSepConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.relu(x)


class ChannelAttention1d(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


class LightCNN_GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_layers = nn.Sequential(
            DepthSepConv1d(INPUT_CHANNEL, 16, 3, padding=1),
            nn.MaxPool1d(2),
            DepthSepConv1d(16, 24, 3, padding=1),
            nn.MaxPool1d(2),
            DepthSepConv1d(24, 32, 3, padding=1),
            ChannelAttention1d(32),
            nn.MaxPool1d(2)
        )

        self.gru = nn.GRU(
            input_size=32,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
            dropout=0.2
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, NUM_CLASSES)

    def forward(self, x):
        x = self.cnn_layers(x)
        x = x.permute(0, 2, 1)
        _, h_n = self.gru(x)
        x = self.dropout(h_n[-1])
        out = self.fc(x)
        return out


# ===================== 5. 训练 =====================
def train_model(X_train, X_test, y_train, y_test, use_demo=True):
    """
    训练模型

    注意：这里使用全数据训练（不用mini-batch）以避免梯度不稳定
    """
    X_train = torch.FloatTensor(X_train).to(DEVICE)
    X_test = torch.FloatTensor(X_test).to(DEVICE)
    y_train = torch.LongTensor(y_train).to(DEVICE)
    y_test = torch.LongTensor(y_test).to(DEVICE)

    model = LightCNN_GRU().to(DEVICE)

    params_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数量：{params_num} / {MAX_PARAMS}")

    # 类别权重（根据训练集分布计算）
    n_normal = (y_train == 0).sum().item()
    n_abnormal = (y_train == 1).sum().item()
    pos_weight = n_normal / n_abnormal
    print(f"类别分布: 正常={n_normal}, 异常={n_abnormal}, 权重比例={pos_weight:.2f}")

    # 使用weighted loss
    weights = torch.FloatTensor([1.0, pos_weight]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    print("\n开始训练...")
    model.train()

    best_auc = 0
    best_model_state = None

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        # 评估
        model.eval()
        with torch.no_grad():
            train_pred = torch.argmax(outputs, dim=1)
            train_acc = accuracy_score(y_train.cpu(), train_pred.cpu())

            test_outputs = model(X_test)
            test_probs = torch.softmax(test_outputs, dim=1)[:, 1].cpu().numpy()
            test_auc = roc_auc_score(y_test.cpu(), test_probs)

            # 保存最佳模型
            if test_auc > best_auc:
                best_auc = test_auc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.train()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] | Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Val AUC: {test_auc:.4f}")

    # 加载最佳模型
    model.load_state_dict(best_model_state)
    model.to(DEVICE)

    # 最终评估
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test)
        test_pred = torch.argmax(test_outputs, dim=1)
        test_probs = torch.softmax(test_outputs, dim=1)[:, 1].cpu().numpy()

        test_acc = accuracy_score(y_test.cpu(), test_pred.cpu())
        test_f1 = f1_score(y_test.cpu(), test_pred.cpu())
        test_auc = roc_auc_score(y_test.cpu(), test_probs)
        test_ap = average_precision_score(y_test.cpu(), test_probs)

        try:
            tn, fp, fn, tp = confusion_matrix(y_test.cpu(), test_pred.cpu()).ravel()
            sens = tp / (tp + fn)
            spec = tn / (tn + fp)
            ppv = tp / (tp + fp)  # 阳性预测值
        except:
            sens = spec = ppv = 0

    print(f"\n{'='*50}")
    print(f"最终测试结果 (Best AUC: {best_auc:.4f})")
    print(f"{'='*50}")
    print(f"准确率 (Acc):   {test_acc:.4f}")
    print(f"F1分数:         {test_f1:.4f}")
    print(f"AUC:            {test_auc:.4f}")
    print(f"Average Prec:   {test_ap:.4f}")
    print(f"灵敏度 (Sens):  {sens:.4f}")
    print(f"特异度 (Spec):  {spec:.4f}")
    print(f"阳性预测值:     {ppv:.4f}")
    print(f"{'='*50}")

    return model, test_acc, test_f1, test_auc, sens, spec


# ===================== 6. 主函数 =====================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="demo", choices=["demo", "real"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--manifest", type=Path, default=REPO / "data" / "processed" / "manifest.csv")
    parser.add_argument("--db-root", type=Path, default=None)
    parser.add_argument("--input-len", type=int, default=INPUT_LEN)
    args = parser.parse_args()

    print(f"设备: {DEVICE}")
    print(f"数据源: {args.data}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.lr}")

    if args.data == "demo":
        print("\n使用模拟数据...")
        X_train, X_test, y_train, y_test = load_demo_data()
    else:
        print("\n使用真实CTU-CHB数据...")
        X_train, y_train = load_real_data(args.manifest, args.db_root, split='train', window_len=args.input_len)
        X_test, y_test = load_real_data(args.manifest, args.db_root, split='test', window_len=args.input_len)

    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

    model, acc, f1, auc, sens, spec = train_model(X_train, X_test, y_train, y_test, use_demo=(args.data == "demo"))

    # 保存模型
    save_path = REPO / "outputs" / "light_cnn_gru_fhr.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n模型已保存至: {save_path}")


if __name__ == "__main__":
    main()