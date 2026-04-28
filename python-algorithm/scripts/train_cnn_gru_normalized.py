"""
标准CNN-GRU基准网络训练脚本（带数据标准化）

与 train_light_cnn_gru.py 的区别：
1. 添加了数据集均值/标准差标准化
2. 确保训练稳定性
"""

from __future__ import annotations

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fhr_data.dataset import CTUChbWindowDataset
from fhr_data.paths import default_ctu_chb_root
from fhr_preproc.pipeline import FHRWindowPreprocessor, PreprocConfig
from models.standard_cnn_gru import StandardCNNGRU
from models.light_cnn_gru import LightCNNGRU


def count_trainable_parameters(model: nn.Module) -> int:
    """统计可训练参数数量"""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_dataset_stats(dataset: CTUChbWindowDataset) -> tuple[torch.Tensor, torch.Tensor]:
    """计算数据集的均值和标准差"""
    print("正在计算数据集均值和标准差...")
    all_samples = []
    for i in range(len(dataset)):
        x, _ = dataset[i]
        all_samples.append(x)

    all_samples = torch.stack(all_samples)  # (N, C, L)
    mean = all_samples.mean(dim=(0, 2), keepdim=True)  # (C, 1)
    std = all_samples.std(dim=(0, 2), keepdim=True)  # (C, 1)
    std = torch.clamp(std, min=1e-6)  # 防止除零
    print(f"数据集统计: 均值={mean.squeeze().tolist()}, 标准差={std.squeeze().tolist()}")
    return mean, std


class NormalizedDataset(torch.utils.data.Dataset):
    """对数据集进行标准化封装"""

    def __init__(self, base_dataset: CTUChbWindowDataset, mean: torch.Tensor, std: torch.Tensor):
        self.base_dataset = base_dataset
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.base_dataset[idx]
        x = (x - self.mean) / self.std  # 标准化
        return x, y


def main() -> int:
    parser = argparse.ArgumentParser(description="训练带标准化的CNN-GRU模型")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--model", choices=["standard", "light"], default="standard")
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stop", type=int, default=0)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--channels", choices=["fhr", "fhr_uc"], default="fhr_uc")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    db_root = default_ctu_chb_root()
    manifest = Path("data/processed/manifest.csv")

    if db_root is None or not manifest.is_file():
        print("请先运行 scripts/build_manifest.py", file=sys.stderr)
        return 2

    # 预处理
    pre = FHRWindowPreprocessor(PreprocConfig(use_bandpass=True, use_fastica=False))
    print(f"预处理管道已启用：带通滤波")
    print(f"输入配置：channels={args.channels}, window={args.window}, stride={args.stride}")

    # 创建数据集
    train_ds = CTUChbWindowDataset(
        manifest_csv=manifest,
        db_root=db_root,
        split="train",
        window_samples=args.window,
        stride_samples=args.stride,
        channels=args.channels,
        preprocessor=pre,
    )
    test_ds = CTUChbWindowDataset(
        manifest_csv=manifest,
        db_root=db_root,
        split="test",
        window_samples=args.window,
        stride_samples=args.stride,
        channels=args.channels,
        preprocessor=pre,
    )

    # 计算标准化参数
    mean, std = compute_dataset_stats(train_ds)

    # 包装为标准化数据集
    train_ds = NormalizedDataset(train_ds, mean, std)
    test_ds = NormalizedDataset(test_ds, mean, std)

    # 类别分布
    all_labels = []
    for i in range(len(train_ds)):
        _, label = train_ds[i]
        all_labels.append(label.item())
    all_labels = np.array(all_labels)
    label_counts = np.bincount(all_labels, minlength=2)
    neg_count, pos_count = label_counts[0], label_counts[1]
    print(f"数据集类别分布：正常(0)={neg_count}, 异常(1)={pos_count}, 正例比例={pos_count/(neg_count+pos_count):.2%}")

    c = args.window  # 通道数
    loader_tr = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    loader_te = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"训练样本数: {len(train_ds)}, 测试样本数: {len(test_ds)}")

    device = torch.device(args.device)

    # 根据模型类型选择
    if args.model == "standard":
        model = StandardCNNGRU(in_channels=2, num_classes=2).to(device)
    else:
        model = LightCNNGRU(in_channels=2, num_classes=2).to(device)

    n_params = count_trainable_parameters(model)
    print(f"架构={args.model}  可训练参数量: {n_params}")

    # 损失函数
    class_weights = torch.tensor([1.0, args.pos_weight], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    print(f"使用加权 CrossEntropyLoss（class_weights={class_weights.tolist()}）")

    # 优化器
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 学习率调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(loader_tr) * args.epochs, eta_min=1e-6)
    print("使用余弦退火调度器")

    def eval_metrics(loader):
        """评估模型"""
        model.eval()
        correct = total = tp = fp = fn = tn = 0
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                probs = torch.softmax(logits, dim=1)[:, 1]
                pred = logits.argmax(dim=1)
                correct += int((pred == yb).sum().item())
                total += yb.numel()
                tp += int(((pred == 1) & (yb == 1)).sum().item())
                fp += int(((pred == 1) & (yb == 0)).sum().item())
                fn += int(((pred == 0) & (yb == 1)).sum().item())
                tn += int(((pred == 0) & (yb == 0)).sum().item())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        acc = correct / max(total, 1)
        precision = tp / max(tp + fp, 1e-8)
        recall = tp / max(tp + fn, 1e-8)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        specificity = tn / max(tn + fp, 1e-8)
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.5

        return {"acc": acc, "f1": f1, "recall": recall, "precision": precision, "specificity": specificity, "auc": auc}

    # 早停
    best_f1 = 0.0
    best_metrics = None
    no_improve = 0
    patience = args.early_stop

    print(f"\n{'='*80}")
    print(f"开始训练: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}")
    print(f"{'='*80}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n = 0

        pbar = tqdm(loader_tr, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            opt.step()
            scheduler.step()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            running_loss += float(loss.item()) * xb.size(0)
            n += xb.size(0)

        train_loss = running_loss / max(n, 1)
        metrics = eval_metrics(loader_te)

        lr = opt.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss={train_loss:.4f} | "
            f"Acc={metrics['acc']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"Sens={metrics['recall']:.4f} | "
            f"Spec={metrics['specificity']:.4f} | "
            f"AUC={metrics['auc']:.4f} | "
            f"LR={lr:.2e}"
        )

        # 保存最佳模型
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_metrics = metrics.copy()
            no_improve = 0
            save_path = Path(f"data/processed/{args.model}_cnn_gru_normalized.pt")
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1

        # 早停
        if patience > 0 and no_improve >= patience:
            print(f"\n早停：连续 {patience} 轮无改善")
            break

    print(f"\n{'='*80}")
    print(f"训练完成!")
    print(f"最佳 F1={best_f1:.4f} | Acc={best_metrics['acc']:.4f} | Sens={best_metrics['recall']:.4f} | Spec={best_metrics['specificity']:.4f} | AUC={best_metrics['auc']:.4f}")
    print(f"{'='*80}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
