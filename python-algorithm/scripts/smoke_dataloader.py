#!/usr/bin/env python3
"""
快速检查 Dataset 与 DataLoader：打印一批数据的 shape 与 dtype。

在 python-algorithm 目录执行::

	python scripts/smoke_dataloader.py
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
	repo = Path(__file__).resolve().parents[1]
	sys.path.insert(0, str(repo))

	import torch
	from torch.utils.data import DataLoader

	from fhr_data.dataset import CTUChbWindowDataset
	from fhr_data.paths import default_ctu_chb_root

	manifest = repo / "data" / "processed" / "manifest.csv"
	db_root = default_ctu_chb_root()
	if db_root is None or not manifest.is_file():
		print("请先运行: python scripts/build_manifest.py", file=sys.stderr)
		return 2

	ds = CTUChbWindowDataset(
		manifest_csv=manifest,
		db_root=db_root,
		split="train",
		window_samples=512,
		stride_samples=512,
		channels="fhr",
	)
	c, L = ds.feature_shape()
	print(f"样本张量形状 (C, L) = ({c}, {L})，len(dataset) = {len(ds)}")

	loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
	xb, yb = next(iter(loader))
	print(f"batch x: {tuple(xb.shape)} dtype={xb.dtype}  # 期望 (N, C, L)")
	print(f"batch y: {tuple(yb.shape)} dtype={yb.dtype}  # 期望 (N,)")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
