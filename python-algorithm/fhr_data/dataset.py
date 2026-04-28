"""
PyTorch Dataset：按 manifest 做滑窗采样，输出形状与 Conv1d / CNN-GRU 常见写法对齐。

张量约定（最小可跑通版本）
------------------------
- ``x``：``float32``，形状 ``(C, L)``
    - ``C``：通道数。``channels="fhr"`` 时 ``C=1``（仅胎心率）；``channels="fhr_uc"`` 时 ``C=2``（FHR + 宫缩）。
    - ``L``：``window_samples``，时间维长度（采样点数，非秒）。
- ``y``：``int64`` 标量，与 manifest 中 ``label_acidosis_risk`` 一致。

后续可在模型里将 ``x`` 直接送入 ``nn.Conv1d(in_channels=C, kernel_size=k, ...)``；
若子模块需要 ``(B, L, C)``，可使用 ``x.transpose(1, 2)``。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from fhr_data.ctu_chb import RecordSignals, load_record
from fhr_data.noise import add_gaussian_noise_fhr

if TYPE_CHECKING:
	from fhr_preproc.pipeline import FHRWindowPreprocessor


def _build_window_index(
	*,
	lengths: list[tuple[str, int]],
	window_samples: int,
	stride_samples: int,
	labels: list[tuple[str, int]],
) -> list[tuple[str, int, int]]:
	"""
	根据每条记录长度生成 (record_id, start, label) 列表；不足一窗的记录跳过。
	"""
	label_map = {rid: y for rid, y in labels}
	index: list[tuple[str, int, int]] = []
	for rid, T in lengths:
		if T < window_samples:
			continue
		y = int(label_map[rid])
		for start in range(0, T - window_samples + 1, stride_samples):
			index.append((rid, start, y))
	return index


@lru_cache(maxsize=128)
def _cached_record(db_root: str, record_id: str) -> RecordSignals:
	"""按记录缓存，减轻 DataLoader 随机访问同一文件的 IO 压力。"""
	rec, err = load_record(Path(db_root), record_id)
	if rec is None:
		raise RuntimeError(f"无法加载记录 {record_id}: {err}")
	return rec


class CTUChbWindowDataset(Dataset):
	"""
	基于 ``manifest.csv`` 的滑窗数据集。

	参数
	----
	manifest_csv : Path
		由 ``scripts/build_manifest.py`` 生成的清单。
	db_root : Path
		CTU-CHB 数据根目录（与 manifest 构建时一致）。
	split : {"train", "test"} | None
		按 manifest 的 ``split`` 列筛选；若提供 ``record_ids`` 则可传 ``None``（忽略该列）。
	record_ids : set[str] | None
		若提供，则 **忽略** ``split`` 列，仅保留这些 ``record_id``（用于 K 折按记录划分）。
	apply_noise : bool | None
		是否对 FHR 施加 ``train_noise_percent`` 高斯噪声；``None`` 时若未使用 ``record_ids`` 则等价于 ``split=="train"``，若使用 ``record_ids`` 则默认 ``False``（交叉验证训练折需显式传 ``True``）。
	window_samples : int
		每窗采样点数 ``L``。例如采样率 4 Hz、窗长 128 点 = 32 秒。
	stride_samples : int
		窗滑动步长（点）。与 ``window_samples`` 相等时为无重叠切窗。
	channels : {"fhr", "fhr_uc"}
		``fhr``：单通道 ``C=1``；``fhr_uc``：FHR 与 UC 双通道 ``C=2``。
	train_noise_percent : float
		仅当 ``split=="train"`` 时，对 **FHR 通道** 施加 ``add_gaussian_noise_fhr``；测试集不加噪。
	preprocessor : FHRWindowPreprocessor | None
		若提供，则在加噪之后对窗口做插值/带通/ICA（ICA 需同窗宫缩 UC，即使 ``channels="fhr"`` 也会读取 UC）。
	"""

	def __init__(
		self,
		manifest_csv: Path,
		db_root: Path,
		*,
		split: str | None = "train",
		record_ids: set[str] | None = None,
		apply_noise: bool | None = None,
		window_samples: int = 512,
		stride_samples: int = 512,
		channels: str = "fhr",
		train_noise_percent: float = 5.0,
		preprocessor: FHRWindowPreprocessor | None = None,
	) -> None:
		super().__init__()
		if record_ids is None:
			if split not in {"train", "test"}:
				raise ValueError('未提供 record_ids 时，split 须为 "train" 或 "test"')
		if channels not in {"fhr", "fhr_uc"}:
			raise ValueError('channels 仅支持 "fhr" 或 "fhr_uc"')
		if window_samples <= 0 or stride_samples <= 0:
			raise ValueError("window_samples / stride_samples 必须为正整数")

		self._db_root = str(Path(db_root).resolve())
		self._window = int(window_samples)
		self._stride = int(stride_samples)
		self._channels = channels
		self._train_noise_percent = float(train_noise_percent)
		self._pre = preprocessor

		if apply_noise is None:
			self._apply_noise = bool(record_ids is None and split == "train")
		else:
			self._apply_noise = bool(apply_noise)

		df = pd.read_csv(manifest_csv)
		if record_ids is not None:
			df = df[df["record_id"].astype(str).isin(record_ids)].reset_index(drop=True)
		else:
			if split is None:
				raise ValueError("未提供 record_ids 时，split 不能为 None")
			df = df[df["split"].astype(str) == split].reset_index(drop=True)
		if df.empty:
			raise RuntimeError("筛选后 manifest 为空：请检查 split / record_ids")

		lengths = [(str(r.record_id), int(r.n_samples)) for r in df.itertuples(index=False)]
		labels = [(str(r.record_id), int(r.label_acidosis_risk)) for r in df.itertuples(index=False)]
		self._index = _build_window_index(
			lengths=lengths,
			window_samples=self._window,
			stride_samples=self._stride,
			labels=labels,
		)
		if not self._index:
			raise RuntimeError(
				"没有任何窗口：请减小 window_samples 或 stride_samples，或检查 n_samples 是否过短。"
			)

	def __len__(self) -> int:
		return len(self._index)

	def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
		record_id, start, y = self._index[idx]
		rec = _cached_record(self._db_root, record_id)

		end = start + self._window
		fhr = np.asarray(rec.fhr_bpm[start:end], dtype=np.float32)
		uc_full = np.asarray(rec.uc[start:end], dtype=np.float32)

		if self._apply_noise and self._train_noise_percent > 0:
			fhr = add_gaussian_noise_fhr(
				fhr,
				noise_percent=self._train_noise_percent,
			)

		fhr_p = fhr
		uc_p = uc_full
		if self._pre is not None:
			cfg = self._pre.cfg
			uc_arg = uc_full if (self._channels == "fhr_uc" or cfg.use_fastica) else None
			fhr_p, uc_p = self._pre(fhr, uc_arg)

		if self._channels == "fhr":
			x = np.asarray(fhr_p, dtype=np.float32)[np.newaxis, :]
		else:
			x = np.stack([np.asarray(fhr_p, dtype=np.float32), np.asarray(uc_p, dtype=np.float32)], axis=0)

		xt = torch.from_numpy(x)
		yt = torch.tensor(y, dtype=torch.long)
		return xt, yt

	def feature_shape(self) -> tuple[int, int]:
		"""返回单个样本的 ``(C, L)``，便于构建模型时设置 ``in_channels`` 等。"""
		c = 1 if self._channels == "fhr" else 2
		return c, self._window
