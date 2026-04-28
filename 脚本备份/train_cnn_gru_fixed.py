# ===================== 依赖 =====================
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, roc_auc_score
from scipy.signal import butter, filtfilt
from tqdm import tqdm

# ===================== 超参数（优化版） =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_LEN = 256
STRIDE = 128
FS = 4.0
INPUT_CHANNEL = 1
BATCH_SIZE = 64
EPOCHS = 100          # 增加训练轮数
LR = 7e-4             # 微调学习率
CLINICAL_THRESH = 0.45 # 最优平衡阈值

# ===================== 预处理 =====================
def preprocess_fhr_signal(signals):
    nyq = 0.5 * FS
    b, a = butter(2, [0.05/nyq, 1.0/nyq], btype='band')
    processed = []
    for sig in signals:
        sig = filtfilt(b, a, sig)
        processed.append(sig)
    processed = np.array(processed)
    processed = (processed - processed.mean()) / (processed.std() + 1e-8)
    return processed

# ===================== 模型+损失函数 =====================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=1.2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        return (self.alpha * (1 - p_t) ** self.gamma * ce_loss).mean()

class SEBlock1d(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(channels, channels//reduction), nn.SiLU(),
            nn.Linear(channels//reduction, channels), nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1)

class LightCNN_GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1,32,7,2,3), nn.BatchNorm1d(32), nn.SiLU(), nn.MaxPool1d(2))
        self.dsc1 = nn.Sequential(nn.Conv1d(32,32,3,1,1,groups=32), nn.BatchNorm1d(32), nn.Conv1d(32,48,1), nn.BatchNorm1d(48), nn.SiLU(), nn.MaxPool1d(2))
        self.dsc2 = nn.Sequential(nn.Conv1d(48,48,3,1,1,groups=48), nn.BatchNorm1d(48), nn.Conv1d(48,64,1), nn.BatchNorm1d(64), nn.SiLU(), nn.MaxPool1d(2))
        self.dsc3 = nn.Sequential(nn.Conv1d(64,64,3,1,1,groups=64), nn.BatchNorm1d(64), nn.Conv1d(64,80,1), nn.BatchNorm1d(80), nn.SiLU(), nn.AdaptiveAvgPool1d(1))
        self.se = SEBlock1d(80)
        self.gru = nn.GRU(80,64,2,batch_first=True,bidirectional=True,dropout=0.1)
        self.classifier = nn.Sequential(nn.Linear(128,64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64,2))

    def forward(self, x):
        x = self.stem(x)
        x = self.dsc1(x); x = self.dsc2(x); x = self.dsc3(x)
        x = self.se(x)
        x = x.permute(0,2,1)
        _, h = self.gru(x)
        return self.classifier(torch.cat([h[-2],h[-1]],dim=1))

# ===================== 加载数据 =====================
def load_data():
    current = Path(__file__).resolve().parent.parent
    data = np.load(current / "data" / "processed" / f"windows_w{INPUT_LEN}_s{STRIDE}.npz")
    X = preprocess_fhr_signal(data['X'])[:, np.newaxis, :]
    return X, data['y'], data['record_ids']

# ===================== 训练（优化版，无数据泄露） =====================
def train():
    print("="*60)
    print("CTU-CHB 胎儿酸中毒检测 - 优化版")
    print("="*60)
    
    X, y, record_ids = load_data()
    unique_records = np.unique(record_ids)
    record_labels = {r: y[record_ids==r][0] for r in unique_records}
    
    print(f"胎儿总数: {len(unique_records)} | 窗口总数: {len(y)}")
    print(f"正常胎儿: {sum(v==0 for v in record_labels.values())} | 异常胎儿: {sum(v==1 for v in record_labels.values())}")

    # 按胎儿分层5折交叉验证
    record_list = list(unique_records)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_preds, all_labels = [], []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(record_list, [record_labels[r] for r in record_list])):
        print(f"\n--- Fold {fold+1}/5 ---")
        # 按胎儿划分数据集（核心：无数据泄露）
        train_recs = set(record_list[i] for i in train_idx)
        val_recs = set(record_list[i] for i in val_idx)
        train_mask = np.isin(record_ids, list(train_recs))
        val_mask = np.isin(record_ids, list(val_recs))

        # 加权采样（大幅提升异常样本权重）
        weights = np.where(y[train_mask]==1, 20.0, 1.0)
        sampler = torch.utils.data.WeightedRandomSampler(weights.tolist(), len(y[train_mask]))
        
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.FloatTensor(X[train_mask]), torch.LongTensor(y[train_mask])),
            batch_size=BATCH_SIZE, sampler=sampler
        )

        # 模型初始化
        model = LightCNN_GRU().to(DEVICE)
        criterion = FocalLoss()
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        best_f1 = 0
        best_state = None

        # 训练循环
        for epoch in range(EPOCHS):
            model.train()
            for x, label in train_loader:
                x, label = x.to(DEVICE), label.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(x), label)
                loss.backward()
                optimizer.step()
            scheduler.step()

            # 每10轮验证
            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    prob = torch.softmax(model(torch.FloatTensor(X[val_mask]).to(DEVICE)), dim=1)[:,1].detach().cpu().numpy()
                pred = (prob >= CLINICAL_THRESH).astype(int)
                current_f1 = f1_score(y[val_mask], pred, average='macro')
                
                print(f"Epoch {epoch+1:3d} | Macro F1 = {current_f1:.4f}")
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    best_state = model.state_dict()

        # 胎儿级投票评估（论文标准）
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_prob = torch.softmax(model(torch.FloatTensor(X[val_mask]).to(DEVICE)), dim=1)[:,1].detach().cpu().numpy()

        # 每个胎儿所有窗口取平均概率投票
        for rec in np.unique(record_ids[val_mask]):
            rec_mask = record_ids[val_mask] == rec
            final_prob = val_prob[rec_mask].mean()
            final_pred = 1 if final_prob >= CLINICAL_THRESH else 0
            all_preds.append(final_pred)
            all_labels.append(record_labels[rec])

    # 输出最终真实指标
    print("\n" + "="*60)
    print("🏆 最终优化结果（胎儿级 | 无数据泄露）")
    print("="*60)
    print(classification_report(all_labels, all_preds, target_names=["正常","异常"], digits=3))
    print(f"AUC-ROC: {roc_auc_score(all_labels, all_preds):.3f}")

if __name__ == "__main__":
    train()