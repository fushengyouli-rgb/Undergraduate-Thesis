"""
生成数据清单（manifest）：供训练脚本、交叉验证与论文表格复现实验划分。

输出
----
- manifest.csv：人类可读
- manifest_meta.json：随机种子、pH 阈值、噪声比例等元数据，便于论文复现
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fhr_data.ctu_chb import binary_label_from_ph, list_record_stems, load_record
from fhr_data.noise import add_gaussian_noise_fhr
from fhr_data.split import stratified_train_test_split


def build_manifest(
	*,
	db_root: Path,
	out_dir: Path,
	ph_threshold: float = 7.05,
	train_ratio: float = 0.7,
	seed: int = 42,
	noise_percent: float = 5.0,
	export_noisy_npy: bool = False,
) -> Path:
	"""
	扫描 db_root，构建带 split / label 的 manifest；可选导出训练集加噪后的 .npy 片段。

	参数
	----
	ph_threshold : float
		pH 低于该阈值记为阳性类 1（论文中请引用临床或文献依据）。
	noise_percent : float
		仅对 **训练集** 导出的 `fhr_noisy` 使用；测试集保持原始 FHR 便于公平评估。
	export_noisy_npy : bool
		为 True 时，在 out_dir/npy 下写入每条记录的 fhr、fhr_noisy（仅 train split 写 fhr_noisy）。
	"""
	out_dir.mkdir(parents=True, exist_ok=True)
	stems = list_record_stems(db_root)
	rows: list[dict] = []
	skipped: list[tuple[str, str]] = []

	for rid in stems:
		rec, err = load_record(db_root, rid)
		if rec is None:
			skipped.append((rid, err or "unknown"))
			continue
		label = binary_label_from_ph(rec.ph, ph_threshold)
		rows.append(
			{
				"record_id": rec.record_id,
				"pH": rec.ph,
				"label_acidosis_risk": label,
				"fs_hz": rec.fs_hz,
				"n_samples": int(rec.fhr_bpm.shape[0]),
			}
		)

	if not rows:
		raise RuntimeError("没有可用记录：请检查 db_root 或 pH 注释是否缺失。")

	df = pd.DataFrame(rows)
	train_ids, test_ids = stratified_train_test_split(
		df["record_id"].astype(str).tolist(),
		df["label_acidosis_risk"].astype(int).tolist(),
		train_ratio=train_ratio,
		seed=seed,
	)
	df["split"] = df["record_id"].map(lambda x: "train" if x in train_ids else "test")

	csv_path = out_dir / "manifest.csv"
	df.sort_values(["split", "record_id"]).to_csv(csv_path, index=False)

	meta = {
		"db_root": str(db_root.resolve()),
		"ph_threshold": ph_threshold,
		"label_definition": "label_acidosis_risk=1 当且仅当 pH < ph_threshold",
		"train_ratio": train_ratio,
		"random_seed": seed,
		"noise_percent_train_only": noise_percent,
		"n_records_used": int(len(df)),
		"n_skipped": len(skipped),
		"skipped_examples": skipped[:20],
		"skipped_note": "仅展示前 20 条跳过原因；完整列表见 skipped_full.json",
	}
	(out_dir / "manifest_meta.json").write_text(
		json.dumps(meta, ensure_ascii=False, indent=2),
		encoding="utf-8",
	)
	(out_dir / "skipped_full.json").write_text(
		json.dumps(skipped, ensure_ascii=False, indent=2),
		encoding="utf-8",
	)

	if export_noisy_npy:
		npy_dir = out_dir / "npy"
		npy_dir.mkdir(parents=True, exist_ok=True)
		rng = np.random.default_rng(seed)
		for _, row in df.iterrows():
			rec, err = load_record(db_root, str(row["record_id"]))
			if rec is None:
				continue
			rid = rec.record_id
			fhr = np.asarray(rec.fhr_bpm, dtype=np.float32)
			np.save(npy_dir / f"{rid}_fhr.npy", fhr)
			if str(row["split"]) == "train":
				noisy = add_gaussian_noise_fhr(fhr, noise_percent=noise_percent, rng=rng)
				np.save(npy_dir / f"{rid}_fhr_noisy.npy", noisy)

	return csv_path
