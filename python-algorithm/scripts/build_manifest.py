#!/usr/bin/env python3
"""
命令行：生成 manifest.csv / manifest_meta.json（及可选 npy）。

用法示例（在 python-algorithm 目录下）::

	python scripts/build_manifest.py
	python scripts/build_manifest.py --db-root "D:\\data\\ctu-chb\\..."
	python scripts/build_manifest.py --ph-threshold 7.10 --seed 0 --export-npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_to_path() -> None:
	repo = Path(__file__).resolve().parents[1]
	if str(repo) not in sys.path:
		sys.path.insert(0, str(repo))


def main() -> int:
	_add_repo_to_path()
	from fhr_data.manifest import build_manifest
	from fhr_data.paths import default_ctu_chb_root

	parser = argparse.ArgumentParser(description="构建 CTU-CHB 数据 manifest（7:3 划分 + 训练集噪声说明）")
	parser.add_argument(
		"--db-root",
		type=Path,
		default=None,
		help="CTU-CHB 解压目录（含 .hea/.dat）；默认自动推断论文工程下的标准路径",
	)
	parser.add_argument(
		"--out-dir",
		type=Path,
		default=Path(__file__).resolve().parents[1] / "data" / "processed",
		help="输出目录（将写入 manifest.csv 等）",
	)
	parser.add_argument(
		"--ph-threshold",
		type=float,
		default=7.05,
		help="pH 二分类阈值：低于该值 label=1（酸中毒高风险）。论文中请说明依据。",
	)
	parser.add_argument("--train-ratio", type=float, default=0.7, help="训练集比例，默认 0.7")
	parser.add_argument("--seed", type=int, default=42, help="划分与噪声的随机种子")
	parser.add_argument(
		"--noise-percent",
		type=float,
		default=5.0,
		help="训练集导出 fhr_noisy 时使用的相对噪声比例（%%），默认 5",
	)
	parser.add_argument(
		"--export-npy",
		action="store_true",
		help="额外导出 npy/fhr 与训练集 fhr_noisy（数据量较大，按需开启）",
	)
	args = parser.parse_args()

	db_root = args.db_root or default_ctu_chb_root()
	if db_root is None:
		print("未找到默认数据目录，请使用 --db-root 指定 CTU-CHB 根路径。", file=sys.stderr)
		return 2

	csv_path = build_manifest(
		db_root=db_root,
		out_dir=args.out_dir,
		ph_threshold=args.ph_threshold,
		train_ratio=args.train_ratio,
		seed=args.seed,
		noise_percent=args.noise_percent,
		export_noisy_npy=args.export_npy,
	)
	print(f"已写入: {csv_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
