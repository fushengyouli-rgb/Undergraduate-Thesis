"""
训练 / 测试划分：按记录 ID 分层抽样，类别比例为胎儿 pH 二分类标签。
"""

from __future__ import annotations

import numpy as np


def stratified_train_test_split(
	record_ids: list[str],
	labels: list[int],
	*,
	train_ratio: float = 0.7,
	seed: int = 42,
) -> tuple[set[str], set[str]]:
	"""
	按标签分层，将 record_ids 划分为训练集与测试集（互斥）。

	参数
	----
	train_ratio : float
		训练集所占比例（默认 0.7，即 7:3）。
	"""
	if len(record_ids) != len(labels):
		raise ValueError("record_ids 与 labels 长度不一致")
	rng = np.random.default_rng(seed)
	ids = np.array(record_ids, dtype=object)
	y = np.array(labels, dtype=np.int64)
	train: set[str] = set()
	test: set[str] = set()
	for cls in np.unique(y):
		mask = y == cls
		sub = ids[mask]
		order = rng.permutation(len(sub))
		sub = sub[order]
		n_train = int(round(len(sub) * train_ratio))
		train.update(sub[:n_train].tolist())
		test.update(sub[n_train:].tolist())
	return train, test
