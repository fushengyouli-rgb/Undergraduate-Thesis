#!/usr/bin/env python3
"""
按 **记录（record）** 分层的 K 折交叉验证（与开题「方案验证与优化」一致）。

设计要点
--------
- **划分单位**：折在 ``record_id`` 上分层，避免同一产程记录泄漏到训练与验证。
- **SVM 传统基线**：手工统计特征 + 标准化 + 线性 SVM，对应开题中的传统方法对照。
- **深度模型（可选）**：``--cnn-epochs > 0`` 时每折从头训练，可通过 ``--cnn-arch`` 切换
  **轻量 CNN-GRU** 与 **标准 CNN-GRU 基准**。

示例::

	cd python-algorithm
	python scripts/cross_validate.py --folds 5 --max-svm-train 8000
	python scripts/cross_validate.py --cnn-epochs 1 --cnn-arch light --batch-size 128
	python scripts/cross_validate.py --cnn-epochs 1 --cnn-arch standard --batch-size 128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
	repo = Path(__file__).resolve().parents[1]
	sys.path.insert(0, str(repo))

	import numpy as np
	import pandas as pd
	import torch
	import torch.nn as nn
	from sklearn.model_selection import StratifiedKFold
	from sklearn.pipeline import Pipeline
	from sklearn.preprocessing import StandardScaler
	from sklearn.svm import LinearSVC
	from torch.utils.data import DataLoader

	from fhr_data.dataset import CTUChbWindowDataset
	from fhr_data.paths import default_ctu_chb_root
	from fhr_eval.features import svm_feature_vector
	from fhr_preproc.pipeline import FHRWindowPreprocessor, PreprocConfig
	from models.factory import build_cnn_gru
	from models.light_cnn_gru import count_trainable_parameters

	parser = argparse.ArgumentParser(description="记录级分层 K 折：SVM 基线 + 可选 CNN-GRU（轻量或标准）")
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
	parser.add_argument("--max-svm-train", type=int, default=12_000, help="每折训练 SVM 最多使用的窗口数（随机子采样，加速）")
	parser.add_argument("--max-svm-val", type=int, default=4_000, help="每折验证 SVM 最多窗口数；0 表示全量")
	parser.add_argument(
		"--cnn-epochs",
		type=int,
		default=0,
		help=">0 时每折训练 CNN-GRU 的 epoch 数（轻量或标准由 --cnn-arch 指定）",
	)
	parser.add_argument(
		"--cnn-arch",
		choices=["light", "standard"],
		default="light",
		help="light=轻量方案；standard=开题标准 CNN-GRU 基准（常规卷积）",
	)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--device", default="cpu")
	parser.add_argument("--out-json", type=Path, default=repo / "data" / "processed" / "cv_results.json")
	args = parser.parse_args()

	db_root = args.db_root or default_ctu_chb_root()
	if db_root is None or not args.manifest.is_file():
		print("请先运行 scripts/build_manifest.py", file=sys.stderr)
		return 2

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

	# 分层对象：记录级标签（每条胎心记录一个 pH 二分类标签）
	skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
	svm_accs: list[float] = []
	cnn_accs: list[float] = []

	def collect_svm(ds: CTUChbWindowDataset, rng: np.random.Generator, n_max: int) -> tuple[np.ndarray, np.ndarray]:
		"""将窗口张量转为 SVM 特征矩阵；必要时子采样以控制耗时。"""
		n = len(ds)
		if n_max > 0 and n_max < n:
			idx = rng.choice(n, size=n_max, replace=False)
		else:
			idx = np.arange(n, dtype=np.int64)
		Xs = []
		ys = []
		for i in idx:
			x, y = ds[int(i)]
			Xs.append(svm_feature_vector(x.numpy()))
			ys.append(int(y.item()))
		return np.stack(Xs, axis=0), np.asarray(ys, dtype=np.int64)

	for fold, (tr_rec_idx, va_rec_idx) in enumerate(skf.split(rec_ids, y_rec)):
		# 本折的训练 / 验证记录集合（互斥）
		train_r = set(rec_ids[tr_rec_idx].tolist())
		val_r = set(rec_ids[va_rec_idx].tolist())

		# 训练窗：允许高斯噪声增强；验证窗：不做噪声，保持分布稳定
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
		Xtr, ytr = collect_svm(ds_tr, rng, args.max_svm_train)
		if args.max_svm_val and args.max_svm_val > 0:
			Xva, yva = collect_svm(ds_va, rng, args.max_svm_val)
		else:
			Xva, yva = collect_svm(ds_va, rng, 0)

		# 传统流水线：特征标准化 + 线性 SVM（样本量通常大于特征维，dual=False）
		clf = Pipeline(
			[
				("scaler", StandardScaler()),
				("svc", LinearSVC(max_iter=8000, dual=False, random_state=args.seed)),
			]
		)
		clf.fit(Xtr, ytr)
		svm_acc = float((clf.predict(Xva) == yva).mean())
		svm_accs.append(svm_acc)
		print(f"fold {fold + 1}/{args.folds}  SVM val_acc={svm_acc:.4f}  (train_windows={len(ytr)}, val_windows={len(yva)})")

		if args.cnn_epochs > 0:
			device = torch.device(args.device)
			c_in, _L = ds_tr.feature_shape()
			# 与训练脚本共用工厂，保证「标准 / 轻量」结构一致
			model = build_cnn_gru(args.cnn_arch, in_channels=c_in, num_classes=2).to(device)
			if fold == 0:
				print(
					f"         [{args.cnn_arch}] CNN 可训练参数: {count_trainable_parameters(model)}",
				)
			opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
			loss_fn = nn.CrossEntropyLoss()
			loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=0)
			loader_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=0)
			for _ in range(args.cnn_epochs):
				model.train()
				for xb, yb in loader_tr:
					xb = xb.to(device)
					yb = yb.to(device)
					opt.zero_grad(set_to_none=True)
					loss_fn(model(xb), yb).backward()
					opt.step()
			model.eval()
			correct = 0
			total = 0
			with torch.no_grad():
				for xb, yb in loader_va:
					xb = xb.to(device)
					yb = yb.to(device)
					pred = model(xb).argmax(dim=1)
					correct += int((pred == yb).sum().item())
					total += yb.numel()
			c_acc = correct / max(total, 1)
			cnn_accs.append(c_acc)
			print(f"         [{args.cnn_arch}] CNN val_acc={c_acc:.4f}")

	out = {
		"folds": args.folds,
		"seed": args.seed,
		"svm_val_acc_per_fold": svm_accs,
		"svm_val_acc_mean": float(np.mean(svm_accs)),
		"svm_val_acc_std": float(np.std(svm_accs)),
		"max_svm_train": args.max_svm_train,
		"max_svm_val": args.max_svm_val,
		"cnn_epochs": args.cnn_epochs,
	}
	if args.cnn_epochs > 0:
		out["cnn_architecture"] = args.cnn_arch
	if cnn_accs:
		out["cnn_val_acc_per_fold"] = cnn_accs
		out["cnn_val_acc_mean"] = float(np.mean(cnn_accs))
		out["cnn_val_acc_std"] = float(np.std(cnn_accs))

	args.out_json.parent.mkdir(parents=True, exist_ok=True)
	args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
	print(f"已写入: {args.out_json}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
