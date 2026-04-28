"""
将插值、带通、ICA 组合为可在 Dataset 中调用的可配置流水线。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhr_preproc.filters import bandpass_sos_zero_phase
from fhr_preproc.ica import fastica_fhr_component
from fhr_preproc.missing import interpolate_nonpositive_1d


@dataclass(frozen=True)
class PreprocConfig:
	"""预处理超参（训练与推理应保持一致，便于写入论文复现小节）。"""

	fs_hz: float = 4.0
	"""与 CTU-CHB 头文件一致。"""

	bandpass_low_hz: float = 0.05
	"""带通下截止（Hz），抑制过低频基线漂移。"""

	bandpass_high_hz: float = 0.48
	"""带通上截止（Hz），需小于 fs/2。"""

	butter_order: int = 4
	use_bandpass: bool = True
	use_fastica: bool = False
	"""默认关闭：逐窗 FastICA 很慢，适合小样本消融；大规模训练可仅用带通或离线特征。"""
	ica_random_state: int = 0


class FHRWindowPreprocessor:
	"""
	对单个窗口 ``(L,)`` 的 FHR（及可选 UC）做处理。

	返回
	----
	(fhr_out, uc_out)
		若配置为仅输出单通道模型输入，Dataset 仍可能只取 ``fhr_out``；
		``uc_out`` 为带通后的宫缩（无 UC 输入时为全零 float32 数组）。
	"""

	def __init__(self, config: PreprocConfig | None = None) -> None:
		self.cfg = config or PreprocConfig()

	def __call__(self, fhr: np.ndarray, uc: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
		f = interpolate_nonpositive_1d(np.asarray(fhr, dtype=np.float32))
		if uc is None:
			u = np.zeros_like(f, dtype=np.float32)
			has_uc = False
		else:
			u = interpolate_nonpositive_1d(np.asarray(uc, dtype=np.float32))
			has_uc = True

		if self.cfg.use_bandpass:
			f = bandpass_sos_zero_phase(
				f,
				fs_hz=self.cfg.fs_hz,
				low_hz=self.cfg.bandpass_low_hz,
				high_hz=self.cfg.bandpass_high_hz,
				order=self.cfg.butter_order,
			)
			u = bandpass_sos_zero_phase(
				u,
				fs_hz=self.cfg.fs_hz,
				low_hz=self.cfg.bandpass_low_hz,
				high_hz=self.cfg.bandpass_high_hz,
				order=self.cfg.butter_order,
			)

		if self.cfg.use_fastica and has_uc:
			f = fastica_fhr_component(
				f,
				u,
				random_state=self.cfg.ica_random_state,
			)

		if not has_uc:
			u = np.zeros_like(f, dtype=np.float32)

		return f.astype(np.float32), u.astype(np.float32)
