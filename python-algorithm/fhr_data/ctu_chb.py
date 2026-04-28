"""
CTU-CHB 记录读取与标签解析。

标注约定：
- FHR：.hea 中第一个通道，单位 bpm；0 常表示缺失/无信号（读数时需掩码处理）。
- UC：宫缩通道，单位 nd（与数据库说明一致）。
- pH：来自 .hea 注释区「Outcome measures」；缺失 pH 的记录默认跳过（不参与划分）。
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb


@contextmanager
def _working_directory(path: Path):
	prev = os.getcwd()
	os.chdir(path)
	try:
		yield
	finally:
		os.chdir(prev)


@dataclass(frozen=True)
class RecordSignals:
	"""单条记录读入后的张量与元信息（便于后续预处理/切窗）。"""

	record_id: str
	"""记录号，与文件名 stem 一致，如 1001。"""

	fhr_bpm: np.ndarray
	"""胎心率序列，形状 (T,) float32。"""

	uc: np.ndarray
	"""宫缩序列，形状 (T,) float32。"""

	fs_hz: float
	"""采样率（Hz），CTU-CHB 通常为 4。"""

	ph: float
	"""脐血 pH（来自头文件注释）。"""


_PH_PATTERN = re.compile(r"pH\s+([0-9]+\.[0-9]+)")


def parse_ph_from_wfdb_comments(comments: list[str]) -> float | None:
	"""
	从 wfdb.rdsamp 返回的 comments 列表中解析 pH。
	原始头文件中为「#pH 7.xx」，此处条目通常已去掉前缀 #。
	"""
	text = "\n".join(comments)
	m = _PH_PATTERN.search(text)
	if not m:
		return None
	return float(m.group(1))


def list_record_stems(db_root: Path) -> list[str]:
	"""列出 db_root 下所有 WFDB 记录名（*.hea 的 stem），按字符串排序。"""
	stems = sorted({p.stem for p in db_root.glob("*.hea")})
	return stems


def load_record(db_root: Path, record_id: str) -> tuple[RecordSignals | None, str | None]:
	"""
	读取单条记录。成功返回 (RecordSignals, None)；失败返回 (None, 错误说明)。
	wfdb 在 Windows 绝对路径下易误判为远程 URL，故使用临时 chdir。
	"""
	try:
		with _working_directory(db_root):
			sig, meta = wfdb.rdsamp(record_id)
	except Exception as exc:  # noqa: BLE001 — 数据盘版本差异，统一向上抛说明
		return None, f"wfdb 读取失败: {exc}"

	comments = meta.get("comments") or []
	ph = parse_ph_from_wfdb_comments(comments)
	if ph is None:
		return None, "头文件中未解析到 pH，已跳过（避免无标签样本混入训练）"

	fs = float(meta.get("fs", 0) or 0)
	names = meta.get("sig_name") or []
	if sig.ndim != 2 or sig.shape[1] < 2:
		return None, f"通道数异常: shape={getattr(sig, 'shape', None)}"

	# 按 CTU-CHB 约定：前两列一般为 FHR、UC（与 .hea 中 sig_name 一致）
	fhr_idx = 0
	uc_idx = 1
	if len(names) >= 2 and str(names[0]).upper() != "FHR":
		# 保守处理：若命名异常，仍默认第 0 列为 FHR
		pass

	fhr = np.asarray(sig[:, fhr_idx], dtype=np.float32)
	uc = np.asarray(sig[:, uc_idx], dtype=np.float32)
	return (
		RecordSignals(
			record_id=record_id,
			fhr_bpm=fhr,
			uc=uc,
			fs_hz=fs,
			ph=ph,
		),
		None,
	)


def binary_label_from_ph(ph: float, threshold: float) -> int:
	"""
	二分类标签定义（论文中需写明阈值来源与临床含义）。

	默认策略：pH < threshold 记为阳性类 1（酸中毒风险高），否则 0。
	常见阈值：7.05（偏严格）或 7.10；可在命令行调整。
	"""
	return 1 if ph < threshold else 0
