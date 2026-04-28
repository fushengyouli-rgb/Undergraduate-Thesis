#!/usr/bin/env python3
"""
一键生成论文对比报告（5 折）：SVM / 轻量 CNN-GRU / 标准 CNN-GRU。

输出文件
--------
- JSON：每个方法的折内准确率、F1、召回、平衡准确率、混淆矩阵、参数量、推理时间
- CSV：可直接贴到论文表格的扁平结构（均值+标准差）

说明
----
- 划分单位为 record_id（记录级分层），避免同一记录窗口泄漏。
- SVM 使用手工统计特征，符合“传统方法基线”。
- CNN 可分别跑 light 与 standard；默认每折各训练 1 个 epoch 便于快速初步结果。
- 数据类别不平衡时，单看 accuracy 容易“看起来都一样”；因此本脚本默认额外输出
  ``macro_f1``、正类召回 ``recall_pos``、``balanced_acc`` 与混淆矩阵。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))

    # CPU BLAS 线程：与机器逻辑核心数对齐（本机 7500F 为 12 线程）；在 torch 导入前设置
    import os

    _cpu = os.cpu_count() or 12
    _omp = str(max(1, _cpu))
    os.environ.setdefault("OMP_NUM_THREADS", _omp)
    os.environ.setdefault("MKL_NUM_THREADS", _omp)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", _omp)

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.amp import GradScaler, autocast

    torch.set_num_threads(max(1, _cpu))
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from torch.utils.data import DataLoader, WeightedRandomSampler

    from fhr_data.dataset import CTUChbWindowDataset
    from fhr_data.paths import default_ctu_chb_root
    from fhr_eval.features import svm_feature_vector
    from fhr_preproc.pipeline import FHRWindowPreprocessor, PreprocConfig
    from models.factory import build_cnn_gru
    from models.light_cnn_gru import count_trainable_parameters
    from fhr_augmentation import MixupAugmenter

    class FocalLoss(nn.Module):
        """Focal Loss for imbalanced binary classification.
        FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
        gamma: focusing parameter (default 2) — down-weights easy negatives
        alpha: class weight factor — balances positive/negative
        """

        def __init__(
            self,
            gamma: float = 2.0,
            alpha: float | None = None,
            reduction: str = "mean",
            label_smoothing: float = 0.0,
        ) -> None:
            """初始化 Focal Loss。

            参数
            ----
            gamma : float
                聚焦参数，用于降低易分类样本的权重（gamma 越大，对难分类样本关注越多）
            alpha : float | None
                正类权重因子。alpha=0.75 表示正类损失是负类的 3 倍
            reduction : str
                损失聚合方式："mean"、"sum" 或 "none"
            label_smoothing : float
                标签平滑系数，将硬标签 y 转换为 (1-smoothing)*y + smoothing/2
                有助于防止模型过度自信，提升泛化能力
            """
            super().__init__()
            self.gamma = gamma
            self.alpha = alpha
            self.reduction = reduction
            self.label_smoothing = label_smoothing

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            # 应用标签平滑：将原始标签转换为软标签
            if self.label_smoothing > 0:
                num_classes = logits.size(-1)
                # 将 targets 转换为 one-hot，然后平滑，最后转回类别索引概率
                targets_smooth = targets.float().unsqueeze(-1)
                one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(-1), 1.0)
                smooth_targets = one_hot * (1 - self.label_smoothing) + self.label_smoothing / num_classes
                ce = -torch.sum(smooth_targets * torch.log_softmax(logits, dim=-1), dim=-1)
                pt = torch.exp(-ce)
            else:
                ce = nn.functional.cross_entropy(logits, targets, reduction="none")
                pt = torch.exp(-ce)

            focal_term = (1 - pt) ** self.gamma
            loss = focal_term * ce

            if self.alpha is not None:
                alpha_t = torch.full_like(targets, self.alpha, dtype=torch.float32)
                alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
                loss = alpha_t * loss

            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            return loss

    parser = argparse.ArgumentParser(description="生成 5 折对比报告（SVM + light/standard CNN-GRU）")
    parser.add_argument("--manifest", type=Path, default=repo / "data" / "processed" / "manifest.csv")
    parser.add_argument("--db-root", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--channels", choices=["fhr", "fhr_uc"], default="fhr")
    parser.add_argument("--no-preprocess", action="store_true")
    parser.add_argument("--no-bandpass", action="store_true")
    parser.add_argument("--fastica", action="store_true")
    parser.add_argument("--max-svm-train", type=int, default=12000)
    parser.add_argument("--max-svm-val", type=int, default=4000, help="0 表示全量验证窗口")
    parser.add_argument("--cnn-epochs", type=int, default=20, help="每折 CNN 训练轮数；0 表示跳过 CNN")
    parser.add_argument("--batch-size", type=int, default=None, help="默认：CUDA 时 512，CPU 时 256")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto=有 CUDA 则用 GPU，否则 CPU；也可显式指定 cuda / cpu",
    )
    parser.add_argument("--no-amp", action="store_true", help="禁用混合精度（仅 CUDA 时默认开启 AMP）")
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="标签平滑系数（0 表示不使用），推荐值 0.05-0.15，有助于防止过度自信",
    )
    parser.add_argument(
        "--focal-alpha",
        type=float,
        default=0.75,
        help="Focal Loss 的 alpha 参数，正类损失权重（默认 0.75）",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal Loss 的 gamma 参数，聚焦参数（默认 2.0）",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.0,
        help="阈值搜索时的最小召回率约束（0 表示不约束），设为 0.3-0.5 可优先保证召回率",
    )
    parser.add_argument(
        "--threshold-bias",
        type=float,
        default=0.0,
        help="决策阈值偏置，正值降低阈值（提高召回率），负值提高阈值（提高精确率）",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="Mixup 增强的 alpha 参数（0 表示不使用 Mixup），推荐值 0.2-0.4",
    )
    parser.add_argument(
        "--mixup-prob",
        type=float,
        default=0.5,
        help="每批次应用 Mixup 的概率（默认 0.5）",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker 数；默认 min(6, CPU 逻辑核心数-2)，0=串行",
    )
    parser.add_argument("--out-json", type=Path, default=repo / "data" / "processed" / "benchmark_report.json")
    parser.add_argument("--out-csv", type=Path, default=repo / "data" / "processed" / "benchmark_report.csv")
    args = parser.parse_args()

    def _resolve_device(s: str) -> torch.device:
        s = (s or "auto").strip().lower()
        if s in ("auto", ""):
            if torch.cuda.is_available():
                return torch.device("cuda", index=0)
            return torch.device("cpu")
        d = torch.device(s)
        if d.type == "cuda" and not torch.cuda.is_available():
            print("警告: 请求 CUDA 但当前环境不可用，已退回 CPU。", file=sys.stderr, flush=True)
            return torch.device("cpu")
        return d

    device = _resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        # 4070 等 Ada 架构上通常可略快；若数值不稳可改回 default
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    nw_default = max(0, min(6, (os.cpu_count() or 8) - 2))
    num_workers = nw_default if args.num_workers is None else args.num_workers
    batch_size = (512 if device.type == "cuda" else 256) if args.batch_size is None else args.batch_size

    db_root = args.db_root or default_ctu_chb_root()
    if db_root is None or not args.manifest.is_file():
        print("请先运行 scripts/build_manifest.py，并检查 --manifest / --db-root。", file=sys.stderr)
        return 2

    pin_memory = device.type == "cuda"
    _dl_kw: dict = {"num_workers": num_workers, "pin_memory": pin_memory}
    if num_workers > 0:
        _dl_kw["persistent_workers"] = True

    print(
        f"[benchmark] device={device} amp={use_amp} batch_size={batch_size} "
        f"num_workers={num_workers} cudnn.benchmark={getattr(torch.backends.cudnn, 'benchmark', False)}",
        flush=True,
    )

    full = pd.read_csv(args.manifest)
    meta = full.drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    rec_ids = meta["record_id"].astype(str).values
    y_rec = meta["label_acidosis_risk"].astype(int).values

    pre = None
    if not args.no_preprocess:
        pre = FHRWindowPreprocessor(
            PreprocConfig(
                use_bandpass=not args.no_bandpass,
                use_fastica=args.fastica,
            )
        )

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    results = {
        "config": {
            "folds": args.folds,
            "seed": args.seed,
            "window": args.window,
            "stride": args.stride,
            "channels": args.channels,
            "cnn_epochs": args.cnn_epochs,
            "device": str(device),
            "amp": use_amp,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "label_smoothing": args.label_smoothing,
            "focal_alpha": args.focal_alpha,
            "focal_gamma": args.focal_gamma,
            "min_recall": args.min_recall,
            "threshold_bias": args.threshold_bias,
            "mixup_alpha": args.mixup_alpha,
            "mixup_prob": args.mixup_prob,
        },
        "methods": {
            "svm": {
                "acc_per_fold": [],
                "macro_f1_per_fold": [],
                "recall_pos_per_fold": [],
                "balanced_acc_per_fold": [],
                "confusion_matrix_per_fold": [],
                "infer_ms_per_sample_per_fold": [],
                "params": 0,
            },
            "light_cnn_gru": {
                "acc_per_fold": [],
                "macro_f1_per_fold": [],
                "recall_pos_per_fold": [],
                "balanced_acc_per_fold": [],
                "confusion_matrix_per_fold": [],
                "infer_ms_per_sample_per_fold": [],
                "params": None,
            },
            "standard_cnn_gru": {
                "acc_per_fold": [],
                "macro_f1_per_fold": [],
                "recall_pos_per_fold": [],
                "balanced_acc_per_fold": [],
                "confusion_matrix_per_fold": [],
                "infer_ms_per_sample_per_fold": [],
                "params": None,
            },
        },
    }

    def collect_svm(ds: CTUChbWindowDataset, rng: np.random.Generator, n_max: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(ds)
        if n_max > 0 and n_max < n:
            idx = rng.choice(n, size=n_max, replace=False)
        else:
            idx = np.arange(n, dtype=np.int64)
        xs = []
        ys = []
        for i in idx:
            x, y = ds[int(i)]
            xs.append(svm_feature_vector(x.numpy()))
            ys.append(int(y.item()))
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)

    def search_threshold_with_recall_constraint(
        probs: np.ndarray,
        y_true: np.ndarray,
        min_recall: float = 0.0,
        bias: float = 0.0,
    ) -> tuple[float, float, float]:
        """搜索满足召回率约束的最优决策阈值。

        该函数在 [0.05, 0.95] 范围内搜索最优阈值：
        - 如果设置了 min_recall，则优先满足召回率约束，在约束条件下最大化 F1
        - 如果未设置约束，则直接最大化 macro F1
        - bias 参数会对最终阈值进行偏移调整

        参数
        ----
        probs : np.ndarray
            正类预测概率，形状 (N,)
        y_true : np.ndarray
            真实标签，形状 (N,)
        min_recall : float
            最小召回率要求（0 表示不约束）
        bias : float
            阈值偏移量，正值降低阈值提高召回率

        返回
        ----
        (best_thr, best_f1, recall)
            最优阈值、最优 F1 分数、对应召回率
        """
        best_thr, best_f1, best_recall = 0.5, 0.0, 0.0

        if min_recall > 0:
            # 召回率约束模式：在满足最小召回率的前提下最大化 F1
            # 首先找到满足约束的阈值范围
            valid_thresholds = []
            for thr in np.arange(0.05, 0.96, 0.02):
                preds = (probs >= thr).astype(np.int64)
                recall = recall_score(y_true, preds, pos_label=1, zero_division=0)
                if recall >= min_recall:
                    f1 = f1_score(y_true, preds, average="macro", zero_division=0)
                    valid_thresholds.append((thr, f1, recall))

            if valid_thresholds:
                # 在满足约束的阈值中选择 F1 最高的
                best_thr, best_f1, best_recall = max(valid_thresholds, key=lambda x: x[1])
            else:
                # 如果没有阈值满足召回率约束，选择召回率最接近约束的
                for thr in np.arange(0.05, 0.96, 0.02):
                    preds = (probs >= thr).astype(np.int64)
                    recall = recall_score(y_true, preds, pos_label=1, zero_division=0)
                    f1 = f1_score(y_true, preds, average="macro", zero_division=0)
                    if recall > best_recall:
                        best_recall = recall
                        best_f1 = f1
                        best_thr = thr
        else:
            # 无约束模式：直接最大化 F1
            for thr in np.arange(0.05, 0.96, 0.02):
                preds = (probs >= thr).astype(np.int64)
                f1 = f1_score(y_true, preds, average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
            # 计算最终召回率
            preds = (probs >= best_thr).astype(np.int64)
            best_recall = recall_score(y_true, preds, pos_label=1, zero_division=0)

        # 应用阈值偏置：将阈值向偏置方向调整
        best_thr = max(0.05, min(0.95, best_thr + bias))

        return best_thr, best_f1, best_recall

    for fold, (tr_idx, va_idx) in enumerate(skf.split(rec_ids, y_rec), start=1):
        train_r = set(rec_ids[tr_idx].tolist())
        val_r = set(rec_ids[va_idx].tolist())
        ds_tr = CTUChbWindowDataset(
            args.manifest,
            db_root,
            split=None,
            record_ids=train_r,
            apply_noise=True,
            window_samples=args.window,
            stride_samples=args.stride,
            channels=args.channels,
            train_noise_percent=5.0,
            preprocessor=pre,
        )
        ds_va = CTUChbWindowDataset(
            args.manifest,
            db_root,
            split=None,
            record_ids=val_r,
            apply_noise=False,
            window_samples=args.window,
            stride_samples=args.stride,
            channels=args.channels,
            train_noise_percent=0.0,
            preprocessor=pre,
        )
        rng = np.random.default_rng(args.seed + fold)

        # ----- SVM baseline -----
        xtr, ytr = collect_svm(ds_tr, rng, args.max_svm_train)
        xva, yva = collect_svm(ds_va, rng, args.max_svm_val if args.max_svm_val > 0 else 0)
        svm = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", LinearSVC(max_iter=8000, dual=False, random_state=args.seed, class_weight="balanced")),
            ]
        )
        svm.fit(xtr, ytr)
        t0 = time.perf_counter()
        # SVM 阈值优化：先用 decision_function 得分，再用 macro-F1 搜最优阈值（支持召回率约束）
        dec_scores = svm.decision_function(xva)
        dec_norm = 1.0 / (1.0 + np.exp(-dec_scores))  # sigmoid 归一化到 [0,1]
        best_thr_svm, best_f1_svm, recall_svm = search_threshold_with_recall_constraint(
            dec_norm, yva, min_recall=args.min_recall, bias=args.threshold_bias
        )
        pred = (dec_norm >= best_thr_svm).astype(np.int64)
        t1 = time.perf_counter()
        acc = float((pred == yva).mean())
        macro_f1 = float(best_f1_svm)
        recall_pos = float(recall_score(yva, pred, pos_label=1, zero_division=0))
        bal_acc = float(balanced_accuracy_score(yva, pred))
        cm = confusion_matrix(yva, pred, labels=[0, 1]).tolist()
        ms_per_sample = float((t1 - t0) * 1000.0 / max(len(yva), 1))
        results["methods"]["svm"]["acc_per_fold"].append(acc)
        results["methods"]["svm"]["macro_f1_per_fold"].append(best_f1_svm)
        results["methods"]["svm"]["recall_pos_per_fold"].append(recall_pos)
        results["methods"]["svm"]["balanced_acc_per_fold"].append(bal_acc)
        results["methods"]["svm"]["confusion_matrix_per_fold"].append(cm)
        results["methods"]["svm"]["infer_ms_per_sample_per_fold"].append(ms_per_sample)
        results["methods"]["svm"].setdefault("best_thr_per_fold", []).append(float(best_thr_svm))
        print(
            f"fold {fold}/{args.folds}  SVM acc={acc:.4f} f1={best_f1_svm:.4f} "
            f"recall+={recall_pos:.4f} bal_acc={bal_acc:.4f} thr={best_thr_svm:.2f} infer={ms_per_sample:.4f} ms/sample"
        )

        if args.cnn_epochs <= 0:
            continue

        # ----- CNN models -----
        loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, **_dl_kw)
        loader_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, **_dl_kw)
        c_in, _ = ds_tr.feature_shape()

        for arch, key in [("light", "light_cnn_gru"), ("standard", "standard_cnn_gru")]:
            model = build_cnn_gru(arch, in_channels=c_in, num_classes=2).to(device)
            if results["methods"][key]["params"] is None:
                results["methods"][key]["params"] = count_trainable_parameters(model)

            # ---- 平衡采样：轻微 oversample 正类，不要极端 ----
            # 使用 sqrt 平衡比：比原始分布更均衡，但不会走到 1:1 那样极端
            y_all = []
            for _, yb in loader_tr:
                y_all.extend(yb.numpy().tolist())
            y_all_np = np.array(y_all, dtype=np.int64)
            n0, n1 = int(np.sum(y_all_np == 0)), int(np.sum(y_all_np == 1))
            # sqrt-balanced: minority gets sqrt(n_major/n_minor) boost, not full ratio
            ratio = max(n0 / max(n1, 1), 1.0)
            boost = int(np.sqrt(ratio))  # ~2-3x boost for minority
            weights = np.where(y_all_np == 0, 1.0, boost)
            sample_weights = weights.tolist()
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            loader_tr_balanced = DataLoader(ds_tr, batch_size=batch_size, sampler=sampler, **_dl_kw)

            # ---- Focal Loss：支持标签平滑和可调参数 ----
            # alpha: 正类权重（0.75 表示正类损失权重更高，用于处理类别不平衡）
            # gamma: 聚焦参数（2.0 意味着对难分类样本的关注度更高）
            # label_smoothing: 标签平滑系数，防止模型过度自信
            loss_fn = FocalLoss(
                gamma=args.focal_gamma,
                alpha=args.focal_alpha,
                label_smoothing=args.label_smoothing,
            )
            # ---- Mixup 数据增强初始化 ----
            # Mixup 通过混合两个样本及其标签来增强数据，提高泛化能力
            mixup_aug = MixupAugmenter(alpha=args.mixup_alpha, num_classes=2) if args.mixup_alpha > 0 else None
            # AdamW 优化器：weight_decay=1e-4 实现 L2 正则化
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            # 余弦退火热启动学习率调度器：
            # T_0=5 表示前 5 个 epoch 使用余弦退火，之后重启
            # T_mult=2 表示每次重启后周期翻倍
            # eta_min=1e-6 设置最低学习率下限
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5, T_mult=2, eta_min=1e-6)
            scaler = GradScaler("cuda", enabled=use_amp)

            best_f1 = -1.0
            best_state = None
            patience = 5
            no_improve = 0
            actual_epochs = 0

            for ep in range(args.cnn_epochs):
                model.train()
                for xb, yb in loader_tr_balanced:
                    xb = xb.to(device, non_blocking=pin_memory)
                    yb = yb.to(device, non_blocking=pin_memory)

                    # ---- Mixup 数据增强 ----
                    # 以一定概率对批次应用 Mixup
                    if mixup_aug is not None and np.random.random() < args.mixup_prob:
                        # Mixup 增强：将两个样本及其标签混合
                        # x_mixed: 混合后的输入
                        # y_a, y_b: 两个样本的 One-Hot 标签
                        # lam: 混合系数 λ
                        xb, y_a_onehot, y_b_onehot, lam = mixup_aug(xb, yb)
                        # 混合样本使用加权交叉熵损失
                        opt.zero_grad(set_to_none=True)
                        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            logits = model(xb)
                            # 加权损失：L = λ * L(y_a) + (1-λ) * L(y_b)
                            loss_a = nn.functional.cross_entropy(logits, y_a_onehot, reduction="none")
                            loss_b = nn.functional.cross_entropy(logits, y_b_onehot, reduction="none")
                            loss = lam * loss_a + (1 - lam) * loss_b
                            loss = loss.mean()
                    else:
                        # 正常训练（不使用 Mixup）
                        opt.zero_grad(set_to_none=True)
                        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            loss = loss_fn(model(xb), yb)
                    if use_amp:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        opt.step()

                # Early eval after each epoch
                model.eval()
                ep_true, ep_pred = [], []
                with torch.no_grad():
                    for xb, yb in loader_va:
                        xb = xb.to(device, non_blocking=pin_memory)
                        ep_true.extend(yb.cpu().numpy().tolist())
                        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            logits = model(xb)
                        ep_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                ep_f1 = f1_score(ep_true, ep_pred, average="macro", zero_division=0)
                scheduler.step()
                actual_epochs += 1
                if ep_f1 > best_f1:
                    best_f1 = ep_f1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)

            # ---- 在验证集上搜索最优决策阈值 ----
            # 收集验证集 logits（不是预测结果），用 macro-F1 找最优阈值
            model.eval()
            all_true = []
            all_logits = []
            infer_ms_total = 0.0
            infer_n = 0
            with torch.no_grad():
                for xb, yb in loader_va:
                    xb = xb.to(device, non_blocking=pin_memory)
                    yb = yb.to(device, non_blocking=pin_memory)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    s = time.perf_counter()
                    with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        logits = model(xb)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    e = time.perf_counter()
                    all_true.extend(yb.cpu().numpy().tolist())
                    all_logits.append(logits.cpu())
                    infer_ms_total += (e - s) * 1000.0
                    infer_n += yb.numel()
            y_true_np = np.asarray(all_true, dtype=np.int64)
            all_logits_cat = torch.cat(all_logits, dim=0)  # (N, 2)
            all_probs = torch.softmax(all_logits_cat, dim=1)[:, 1].numpy()  # P(pos | 1)

            # 搜索阈值：使用召回率约束的阈值搜索策略（步长 0.02，覆盖 [0.05, 0.95]）
            best_thr, best_thr_f1, _ = search_threshold_with_recall_constraint(
                all_probs, y_true_np, min_recall=args.min_recall, bias=args.threshold_bias
            )

            # 用最优阈值做最终预测
            y_pred_np = (all_probs >= best_thr).astype(np.int64)

            acc_cnn = float((y_true_np == y_pred_np).mean())
            macro_f1_cnn = float(best_thr_f1)
            recall_pos_cnn = float(recall_score(y_true_np, y_pred_np, pos_label=1, zero_division=0))
            bal_acc_cnn = float(balanced_accuracy_score(y_true_np, y_pred_np))
            cm_cnn = confusion_matrix(y_true_np, y_pred_np, labels=[0, 1]).tolist()
            ms_cnn = float(infer_ms_total / max(infer_n, 1))
            results["methods"][key]["acc_per_fold"].append(acc_cnn)
            results["methods"][key]["macro_f1_per_fold"].append(macro_f1_cnn)
            results["methods"][key]["recall_pos_per_fold"].append(recall_pos_cnn)
            results["methods"][key]["balanced_acc_per_fold"].append(bal_acc_cnn)
            results["methods"][key]["confusion_matrix_per_fold"].append(cm_cnn)
            results["methods"][key]["infer_ms_per_sample_per_fold"].append(ms_cnn)
            results["methods"][key].setdefault("best_thr_per_fold", []).append(float(best_thr))
            print(
                f"              {arch} acc={acc_cnn:.4f} f1={macro_f1_cnn:.4f} "
                f"recall+={recall_pos_cnn:.4f} bal_acc={bal_acc_cnn:.4f} "
                f"thr={best_thr:.2f} infer={ms_cnn:.4f} ms/sample"
            )

    # 聚合
    for method_name, payload in results["methods"].items():
        accs = payload["acc_per_fold"]
        infs = payload["infer_ms_per_sample_per_fold"]
        payload["acc_mean"] = float(np.mean(accs)) if accs else None
        payload["acc_std"] = float(np.std(accs)) if accs else None
        payload["macro_f1_mean"] = float(np.mean(payload["macro_f1_per_fold"])) if payload["macro_f1_per_fold"] else None
        payload["macro_f1_std"] = float(np.std(payload["macro_f1_per_fold"])) if payload["macro_f1_per_fold"] else None
        payload["recall_pos_mean"] = (
            float(np.mean(payload["recall_pos_per_fold"])) if payload["recall_pos_per_fold"] else None
        )
        payload["recall_pos_std"] = (
            float(np.std(payload["recall_pos_per_fold"])) if payload["recall_pos_per_fold"] else None
        )
        payload["balanced_acc_mean"] = (
            float(np.mean(payload["balanced_acc_per_fold"])) if payload["balanced_acc_per_fold"] else None
        )
        payload["balanced_acc_std"] = (
            float(np.std(payload["balanced_acc_per_fold"])) if payload["balanced_acc_per_fold"] else None
        )
        payload["infer_ms_per_sample_mean"] = float(np.mean(infs)) if infs else None
        payload["infer_ms_per_sample_std"] = float(np.std(infs)) if infs else None
        if payload["params"] is None:
            payload["params"] = 0

    # 写 JSON
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 写 CSV（论文表格友好）
    rows = []
    for name, payload in results["methods"].items():
        rows.append(
            {
                "method": name,
                "acc_mean": payload["acc_mean"],
                "acc_std": payload["acc_std"],
                "macro_f1_mean": payload["macro_f1_mean"],
                "macro_f1_std": payload["macro_f1_std"],
                "recall_pos_mean": payload["recall_pos_mean"],
                "recall_pos_std": payload["recall_pos_std"],
                "balanced_acc_mean": payload["balanced_acc_mean"],
                "balanced_acc_std": payload["balanced_acc_std"],
                "params": payload["params"],
                "infer_ms_per_sample_mean": payload["infer_ms_per_sample_mean"],
                "infer_ms_per_sample_std": payload["infer_ms_per_sample_std"],
            }
        )
    import pandas as _pd

    _pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"已写入: {args.out_json}")
    print(f"已写入: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
