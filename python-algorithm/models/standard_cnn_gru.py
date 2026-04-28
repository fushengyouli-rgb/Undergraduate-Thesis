"""
标准 CNN-GRU 基准网络（与开题中「深度学习基准 / 标准 CNN-GRU」对应）。

与 ``light_cnn_gru.LightCNNGRU`` 的对照关系（便于论文表格说明）
------------------------------------------------------------------
1. **卷积**：本模块使用 **常规 ``nn.Conv1d``**（完整卷积核），**不使用**深度可分离卷积。
2. **通道宽度**：三层卷积通道数取 **32 → 64 → 128**，参数量通常 **高于** 轻量模型（16→24→32 + 注意力）。
3. **注意力**：基准结构 **不引入** 通道注意力，突出「经典 CNN + RNN」栈式组合。
4. **GRU**：与轻量模型一致采用 **2 层**、``hidden_size=64``、``batch_first=True``，便于在 **相同循环结构** 下对比卷积与前端的差异。

输入 / 输出
-----------
- 输入：``(N, C, L)``，与 ``CTUChbWindowDataset``、轻量模型完全一致。
- 输出：``(N, num_classes)`` 的 logits。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _ConvBnReLU1d(nn.Module):
	"""单层常规一维卷积 + BN + ReLU（基准 CNN 的基本积木）。"""

	def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
		super().__init__()
		# 开题所述「卷积核 3×1」在一维信号上等价于 kernel_size=3 的 Conv1d
		self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
		self.bn = nn.BatchNorm1d(out_ch)
		self.act = nn.ReLU(inplace=True)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.act(self.bn(self.conv(x)))


class StandardCNNGRU(nn.Module):
	"""
	标准 CNN-GRU：3 层常规卷积提取局部模式 + 双层 GRU 建模时序依赖 + 线性分类头。

	说明：不在此处做 L1/剪枝；压缩实验请使用轻量模型脚本或另行包装。
	"""

	def __init__(
		self,
		in_channels: int = 1,
		num_classes: int = 2,
		gru_hidden: int = 64,
		gru_layers: int = 2,
		dropout: float = 0.1,
	) -> None:
		super().__init__()
		# 三层卷积，通道逐级加宽（基准网络常见设计）
		self.block1 = _ConvBnReLU1d(in_channels, 32)
		self.block2 = _ConvBnReLU1d(32, 64)
		self.block3 = _ConvBnReLU1d(64, 128)
		# 与开题一致：2 层 GRU，隐藏维 64
		self.gru = nn.GRU(
			input_size=128,
			hidden_size=gru_hidden,
			num_layers=gru_layers,
			batch_first=True,
			dropout=dropout if gru_layers > 1 else 0.0,
		)
		self.head = nn.Linear(gru_hidden, num_classes)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (N, C, L)
		x = self.block1(x)
		x = self.block2(x)
		x = self.block3(x)
		# GRU 期望 (N, T, F)：T 为时间步，F 为每步特征维（此处为卷积通道）
		x = x.transpose(1, 2)
		_, h_n = self.gru(x)
		# 取最后一层的最终隐状态作为序列表示
		return self.head(h_n[-1])
