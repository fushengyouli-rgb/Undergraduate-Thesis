"""
高斯噪声：模拟采集与传输中的小幅随机干扰（训练阶段数据增强）。

定义（与开题「5% 高斯噪声」对齐，便于写进论文）：
- 令有效样本为 FHR>0 的点（0 在 CTU-CHB 中多表示缺失）。
- 以这些点的标准差 sigma_s 为尺度，叠加独立同分布 N(0, (r * sigma_s)^2)，其中 r = noise_percent/100。
- 对 FHR<=0 的位置保持为 0，不注入噪声，避免把「缺失」伪造成真实测量。
"""

from __future__ import annotations

import numpy as np


def add_gaussian_noise_fhr(
	fhr_bpm: np.ndarray,
	*,
	noise_percent: float = 5.0,
	rng: np.random.Generator | None = None,
) -> np.ndarray:
	"""
	对胎心率序列施加相对标准差为 noise_percent% 的高斯噪声，返回 float32 新数组。
	"""
	if rng is None:
		rng = np.random.default_rng()
	x = np.asarray(fhr_bpm, dtype=np.float32)
	out = x.copy()
	valid = x > 0
	if not np.any(valid):
		return out
	sigma_s = float(np.std(x[valid]))
	if sigma_s <= 0:
		return out
	r = float(noise_percent) / 100.0
	n = rng.normal(loc=0.0, scale=r * sigma_s, size=x.shape).astype(np.float32)
	out[valid] = out[valid] + n[valid]
	# 心率不应为负；截断在合理生理范围（可按需调整）
	out[valid] = np.clip(out[valid], 20.0, 240.0)
	return out
