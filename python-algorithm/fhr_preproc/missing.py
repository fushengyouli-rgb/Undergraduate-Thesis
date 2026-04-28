"""
CTU-CHB 中 FHR/UC 常以 0 表示缺失；窗口内做线性插值，避免滤波器被脉冲干扰。
"""

from __future__ import annotations

import numpy as np


def interpolate_nonpositive_1d(x: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
	"""
	将 ``x <= 0`` 视为无效，在窗口内做 1D 线性插值；若有效点少于 2 个则原样返回。
	"""
	a = np.asarray(x, dtype=np.float64)
	valid = a > eps
	if valid.all() or not valid.any():
		return a.astype(np.float32)
	idx = np.arange(a.size, dtype=np.float64)
	good = np.where(valid)[0]
	a_out = np.interp(idx, good, a[good]).astype(np.float32)
	return a_out
