"""
传统机器学习基线用的手工特征：由预处理后的窗口张量 ``(C, L)`` 提取固定长度向量。

论文说明：与端到端 CNN-GRU 对照，体现「浅层特征 + SVM」与深度模型的差异。
"""

from __future__ import annotations

import numpy as np


def svm_feature_vector(x_cl: np.ndarray) -> np.ndarray:
	"""
	参数
	----
	x_cl : ndarray, shape (C, L)
		与 Dataset 输出一致；默认使用第 0 通道（FHR）统计，若 C>1 则追加 UC 通道的均值/标准差。
	"""
	x = np.asarray(x_cl, dtype=np.float64)
	if x.ndim != 2 or x.shape[1] < 2:
		raise ValueError(f"期望 (C, L) 且 L>=2，收到 shape={x.shape}")

	f0 = x[0]
	valid = f0 > 0
	if not np.any(valid):
		f0 = np.zeros_like(f0)

	def stats(v: np.ndarray) -> list[float]:
		vv = v[valid] if valid.any() else v
		if vv.size == 0:
			return [0.0] * 7
		return [
			float(np.mean(vv)),
			float(np.std(vv)),
			float(np.min(vv)),
			float(np.max(vv)),
			float(np.median(vv)),
			float(np.percentile(vv, 10)),
			float(np.percentile(vv, 90)),
		]

	feats: list[float] = stats(f0)
	feats.append(float(np.mean(valid)) if valid.any() else 0.0)
	d1 = np.diff(f0)
	feats.append(float(np.mean(np.abs(d1))))
	feats.append(float(np.std(d1)))
	if d1.size > 1:
		d2 = np.diff(d1)
		feats.append(float(np.std(d2)))
	else:
		feats.append(0.0)

	if x.shape[0] > 1:
		u = x[1]
		feats.append(float(np.mean(u)))
		feats.append(float(np.std(u)))

	return np.asarray(feats, dtype=np.float32)
