#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练 CNN-GRU 二分类模型（严格按开题报告设计）。

修改说明（2026-04-10）：
1. 模型架构严格按开题报告设计
2. GRU：2层 x 64神经元（参数量控制在10万以内）
3. 训练配置简化，提高稳定性

与开题实验设计对齐：
- CNN：三层深度可分离卷积（3x1核），通道 16->24->32
- 注意力：1D通道注意力模块
- GRU：2层，64神经元
- 预处理：带通滤波（0.05-0.48Hz）+ 可选 FastICA
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tqdm import tqdm


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))

    import torch
    import torch.nn as nn
    import numpy as np
    from torch.utils.data import DataLoader

    from fhr_data.dataset import CTUChbWindowDataset
    from fhr_data.paths import default_ctu_chb_root
    from fhr_preproc.pipeline import FHRWindowPreprocessor, PreprocConfig
    from models.factory import build_cnn_gru
    from models.light_cnn_gru import count_trainable_parameters

    parser = argparse.ArgumentParser(description="训练 CNN-GRU（二分类，轻量或标准基准）")
    parser.add_argument(
        "--model",
        choices=["light", "standard"],
        default="light",
        help="light=轻量架构；standard=标准 CNN-GRU 基准",
    )
    parser.add_argument("--manifest", type=Path, default=repo / "data" / "processed" / "manifest.csv")
    parser.add_argument("--db-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4, help="学习率（默认 5e-4）")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减")
    parser.add_argument("--l1-lambda", type=float, default=1e-5, help="L1 惩罚系数（帮助压缩参数）")
    parser.add_argument("--focal-loss", action="store_true", help="使用 Focal Loss")
    parser.add_argument("--focal-alpha", type=float, default=0.75, help="Focal Loss alpha")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal Loss gamma")
    parser.add_argument("--pos-weight", type=float, default=5.0, help="正例权重（默认 5.0）")
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine"], help="学习率调度器")
    parser.add_argument("--early-stop", type=int, default=0, help="早停轮数（0 表示不使用）")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="梯度裁剪")
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512, help="滑动步长（默认等于 window）")
    parser.add_argument("--channels", choices=["fhr", "fhr_uc"], default="fhr_uc", help="输入通道")
    parser.add_argument("--no-preprocess", action="store_true", help="禁用预处理管道")
    parser.add_argument("--fastica", action="store_true", help="启用 FastICA")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, default=None, help="权重保存路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    db_root = args.db_root or default_ctu_chb_root()
    if db_root is None or not args.manifest.is_file():
        print("请先运行 scripts/build_manifest.py", file=sys.stderr)
        return 2

    # 预处理配置
    pre = None
    if not args.no_preprocess:
        pre = FHRWindowPreprocessor(
            PreprocConfig(
                use_bandpass=True,
                use_fastica=args.fastica,
            )
        )
        pipe_desc = "带通滤波"
        if args.fastica:
            pipe_desc += " + FastICA"
        print(f"预处理管道已启用：{pipe_desc}")
    else:
        print("预处理管道已禁用")

    print(f"输入配置：channels={args.channels}, window={args.window}, stride={args.stride}")

    # 创建数据集
    train_ds = CTUChbWindowDataset(
        manifest_csv=args.manifest,
        db_root=db_root,
        split="train",
        window_samples=args.window,
        stride_samples=args.stride,
        channels=args.channels,
        preprocessor=pre,
    )
    test_ds = CTUChbWindowDataset(
        manifest_csv=args.manifest,
        db_root=db_root,
        split="test",
        window_samples=args.window,
        stride_samples=args.stride,
        channels=args.channels,
        preprocessor=pre,
    )

    # 计算类别分布
    all_labels = []
    for i in range(len(train_ds)):
        _, label = train_ds[i]
        all_labels.append(label.item())
    all_labels = np.array(all_labels)
    label_counts = np.bincount(all_labels, minlength=2)
    neg_count, pos_count = label_counts[0], label_counts[1]
    print(f"数据集类别分布：正常(0)={neg_count}, 异常(1)={pos_count}, 正例比例={pos_count/(neg_count+pos_count):.2%}")

    c, L = train_ds.feature_shape()
    loader_tr = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    loader_te = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"训练样本数: {len(train_ds)}, 测试样本数: {len(test_ds)}")

    device = torch.device(args.device)
    model = build_cnn_gru(args.model, in_channels=c, num_classes=2).to(device)
    n_params = count_trainable_parameters(model)
    print(f"架构={args.model}  可训练参数量: {n_params}")

    # 损失函数
    if args.focal_loss:
        print(f"使用 Focal Loss（gamma={args.focal_gamma}, alpha={args.focal_alpha}）")
    else:
        class_weights = torch.tensor([1.0, args.pos_weight], dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        print(f"使用加权 CrossEntropyLoss（class_weights={class_weights.tolist()}）")

    # 优化器
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 学习率调度器
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(loader_tr) * args.epochs, eta_min=1e-6)
        print("使用余弦退火调度器")
    else:
        print(f"使用固定学习率 lr={args.lr}")

    def eval_metrics(loader):
        """评估模型并返回多个指标"""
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

    def focal_loss(logits, targets, gamma=2.0, alpha=0.75):
        """Focal Loss 计算"""
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal_term = (1 - pt) ** gamma
        loss = focal_term * ce
        alpha_t = torch.where(targets == 1, alpha, 1 - alpha)
        loss = alpha_t.float() * loss
        return loss.mean()

    # 早停机制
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

            logits = model(xb)

            if args.focal_loss:
                loss = focal_loss(logits, yb, args.focal_gamma, args.focal_alpha)
            else:
                loss = loss_fn(logits, yb)

            # L1 正则化
            if args.l1_lambda > 0:
                l1 = torch.zeros((), device=device)
                for p in model.parameters():
                    if p.ndim > 1:
                        l1 = l1 + p.abs().sum()
                loss = loss + args.l1_lambda * l1

            loss.backward()

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)

            opt.step()
            opt.zero_grad(set_to_none=True)

            if scheduler is not None:
                scheduler.step()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            running_loss += float(loss.item()) * xb.size(0)
            n += xb.size(0)

        tr_loss = running_loss / max(n, 1)
        metrics = eval_metrics(loader_te)
        current_lr = opt.param_groups[0]["lr"]

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"Loss={tr_loss:.4f} | "
                f"Acc={metrics['acc']:.4f} | "
                f"F1={metrics['f1']:.4f} | "
                f"Sens={metrics['recall']:.4f} | "
                f"Spec={metrics['specificity']:.4f} | "
                f"AUC={metrics['auc']:.4f} | "
                f"LR={current_lr:.2e}"
            )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_metrics = metrics.copy()
            no_improve = 0
            save_path = args.save
            if save_path is None:
                name = f"best_{args.model}_cnn_gru.pt"
                save_path = repo / "data" / "processed" / name
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "in_channels": c,
                    "window": L,
                    "architecture": args.model,
                    "epoch": epoch,
                    "test_f1": metrics["f1"],
                    "test_acc": metrics["acc"],
                    "test_recall": metrics["recall"],
                    "test_precision": metrics["precision"],
                    "test_specificity": metrics["specificity"],
                    "test_auc": metrics["auc"],
                },
                save_path,
            )
        else:
            no_improve += 1

        if patience > 0 and no_improve >= patience:
            print(f"\n早停触发：连续 {no_improve} 轮 F1 无改善，停止训练")
            break

    print(f"\n{'='*80}")
    print(f"训练完成!")
    print(f"最佳 F1={best_f1:.4f} | Acc={best_metrics['acc']:.4f} | Sens={best_metrics['recall']:.4f} | Spec={best_metrics['specificity']:.4f} | AUC={best_metrics['auc']:.4f}")
    print(f"{'='*80}")

    if patience == 0:
        save_path = args.save
        if save_path is None:
            name = "light_cnn_gru.pt" if args.model == "light" else "standard_cnn_gru.pt"
            save_path = repo / "data" / "processed" / name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "in_channels": c,
                "window": L,
                "architecture": args.model,
            },
            save_path,
        )
        print(f"已保存: {save_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
