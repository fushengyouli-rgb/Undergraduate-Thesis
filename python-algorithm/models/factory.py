"""
根据开题中的模型分工，从统一入口构造 CNN-GRU 变体（便于训练脚本与交叉验证脚本复用）。
"""

from __future__ import annotations

import torch.nn as nn

from models.light_cnn_gru import LightCNNGRU
from models.standard_cnn_gru import StandardCNNGRU


def build_cnn_gru(
	architecture: str,
	*,
	in_channels: int,
	num_classes: int = 2,
) -> nn.Module:
	"""
	参数
	----
	architecture : {"light", "standard"}
		- ``light``：深度可分离卷积 + 通道注意力 + GRU（自拟轻量化方案）。
		- ``standard``：常规 Conv1d 堆叠 + GRU（深度基准）。
	"""
	key = architecture.strip().lower()
	if key == "light":
		return LightCNNGRU(in_channels=in_channels, num_classes=num_classes)
	if key == "standard":
		return StandardCNNGRU(in_channels=in_channels, num_classes=num_classes)
	raise ValueError(f"未知 architecture={architecture!r}，仅支持 light / standard")
