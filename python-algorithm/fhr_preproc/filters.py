"""
带通滤波：抑制慢漂移与高频抖动（相对 4 Hz 采样而言）。

注意：截止频率需小于奈奎斯特频率 fs/2；默认上截止取 0.48 Hz 留有裕量。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_sos_zero_phase(
	x: np.ndarray,
	*,
	fs_hz: float,
	low_hz: float,
	high_hz: float,
	order: int = 4,
) -> np.ndarray:
	"""
	零相位带通（SOS + filtfilt）。输入为一维序列，返回 float32。

	针对短序列的保护逻辑：
	- scipy.signal.sosfiltfilt 内部需要 padlen 个点做首尾延拓
	- 当信号长度 < 2*padlen+1 时会抛出 "length of x must be greater than padlen"
	- 本函数在调用 filtfilt 之前自动将过短序列对称填充至安全长度
	"""
	sig = np.asarray(x, dtype=np.float64)

	# SOS 滤波器的节数 = ceil(order/2)，每个节贡献 3*(len(sos)-1) 延迟
	# 保守估计 padlen ≈ max(3*len(sos), 1)，对 order=4 的 SOS padlen ≈ 21~27
	# filtfilt 需要信号长度 > 2*padlen+1，保守取 55 作为最小安全长度
	min_safe_len = 55

	if sig.size < min_safe_len:
		pad_needed = min_safe_len - sig.size
		front_pad = pad_needed // 2
		back_pad = pad_needed - front_pad
		sig = np.concatenate([
			np.full(front_pad, sig[0], dtype=np.float64),
			sig,
			np.full(back_pad, sig[-1], dtype=np.float64),
		])

	nyq = 0.5 * float(fs_hz)
	lo = max(low_hz / nyq, 1e-6)
	hi = min(high_hz / nyq, 0.999)
	if lo >= hi:
		raise ValueError(f"带通无效: low_hz={low_hz}, high_hz={high_hz}, fs_hz={fs_hz}")
	sos = butter(order, [lo, hi], btype="bandpass", output="sos")
	y = sosfiltfilt(sos, sig)
	return y.astype(np.float32)
