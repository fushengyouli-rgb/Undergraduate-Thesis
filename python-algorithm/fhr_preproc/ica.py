"""
FastICA：在窗口内对 [FHR, UC] 两通道做盲源分离，选取与滤波后 FHR 最相关的一列作为胎儿心率主导分量。

说明：此为工程上的最小可用启发式；正式论文可补充与频域/专家标注的一致性分析。
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import FastICA


def fastica_fhr_component(
	fhr_bp: np.ndarray,
	uc_bp: np.ndarray,
	*,
	random_state: int = 0,
	max_iter: int = 500,
) -> np.ndarray:
	"""
	输入已带通、已插值的同长度向量；返回与 ``fhr_bp`` 皮尔逊相关绝对值最大的独立分量。
	"""
	f = np.asarray(fhr_bp, dtype=np.float64).ravel()
	u = np.asarray(uc_bp, dtype=np.float64).ravel()
	if f.size != u.size or f.size < 8:
		return f.astype(np.float32)
	x = np.column_stack([f, u])
	ica = FastICA(n_components=2, random_state=random_state, max_iter=max_iter, tol=1e-3)
	try:
		s = ica.fit_transform(x)
	except Exception:
		return f.astype(np.float32)
	best_i = 0
	best_c = -1.0
	for i in range(s.shape[1]):
		c = np.corrcoef(s[:, i], f)[0, 1]
		ac = abs(float(c)) if np.isfinite(c) else 0.0
		if ac > best_c:
			best_c = ac
			best_i = i
	out = s[:, best_i].astype(np.float32)
	return out
