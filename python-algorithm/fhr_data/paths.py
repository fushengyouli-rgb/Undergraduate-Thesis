"""
路径解析：在「论文工程根目录」下定位 CTU-CHB 解压目录。
"""

from __future__ import annotations

from pathlib import Path


def thesis_root() -> Path:
	"""本仓库假定结构：Undergraduate Thesis/python-algorithm/fhr_data/*.py。"""
	return Path(__file__).resolve().parents[2]


def default_ctu_chb_root() -> Path | None:
	"""
	默认数据根目录（含若干 *.hea / *.dat）。
	若你解压路径不同，请在 CLI 传入 --db-root。
	"""
	candidate = (
		thesis_root()
		/ "ctu-chb-intrapartum-cardiotocography-database-1.0.0"
		/ "ctu-chb-intrapartum-cardiotocography-database-1.0.0"
	)
	return candidate if candidate.is_dir() else None
