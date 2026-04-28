"""
轻量 CNN-GRU（开题自拟「轻量化 CNN-GRU 混合模型」实现骨架）。

优化版本增加了以下改进：
1. 残差连接：缓解深层网络的梯度消失问题，提高训练稳定性
2. 多头自注意力机制：增强时序建模能力，捕获多尺度依赖关系
3. 可配置的特征维度扩展：提供更灵活的模型容量
4. 更大的隐藏层维度：适应更长窗口的序列建模

CNN：三层 **深度可分离** 一维卷积，核长 3（对应「3×1」局部模式），通道 16→24→32。
注意力：一维 **通道注意力** + **多头自注意力**，强化异常时段对应的高响应通道。
GRU：**2 层**、隐藏维 **128**（增强长序列建模能力，与更长窗口配合）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparableConv1d(nn.Module):
    """深度可分离一维卷积：depthwise(k=3) + pointwise(1x1) + BN + LeakyReLU。

    深度可分离卷积将标准卷积分解为两步：
    1. 逐通道卷积（Depthwise）：每个输入通道独立滤波
    2. 逐点卷积（Pointwise）：1x1 卷积融合通道信息

    相比标准卷积，参数量和计算量大幅减少（约为标准卷积的 1/3）。
    使用 LeakyReLU 替代 ReLU，缓解梯度消失问题。
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_ch,
            in_ch,
            kernel_size,
            padding=padding,
            groups=in_ch,  # 逐通道卷积
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        # LeakyReLU：允许负值有小幅梯度，缓解"死神经元"问题
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class ChannelAttention1d(nn.Module):
    """Squeeze-Excitation 风格的一维通道注意力（对时间维做全局平均池化）。

    通过压缩（Squeeze）和激励（Excitation）操作学习通道重要性权重：
    - Squeeze：全局平均池化，将 (N, C, L) 压缩为 (N, C, 1)
    - Excitation：两层全连接学习通道间依赖，输出通道权重
    - Scale：将学习到的权重与原始特征相乘

    该机制可以让模型自适应地强调重要的通道特征。
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hid = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, hid, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(hid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(self.pool(x))
        return x * w


class ResidualSeparableConv(nn.Module):
    """带残差连接的深度可分离卷积块。

    残差连接的核心思想：将输入直接传递到输出并与卷积结果相加
    output = F(x) + x

    优点：
    1. 缓解梯度消失：梯度可以直接反向传播到浅层
    2. 提高训练稳定性：恒等映射保证至少不会变差
    3. 加速收敛：模型更容易学习到好的表示
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.conv = SeparableConv1d(in_ch, out_ch, kernel_size, padding)
        # 当输入输出通道不同时，需要 1x1 卷积调整维度以进行残差连接
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, 1, bias=False)
        # 初始时衰减残差路径的权重，使模型更容易从普通卷积开始学习
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差连接：output = conv(x) + alpha * shortcut(x)
        return self.conv(x) + self.alpha * self.shortcut(x)


class MultiHeadSelfAttention1d(nn.Module):
    """多头自注意力机制，用于捕获时序数据中的长距离依赖关系。

    原理：
    - 将输入序列映射到 Query、Key、Value 三个空间
    - 计算 Query 和 Key 的相似度得到注意力权重
    - 用注意力权重对 Value 加权求和得到输出

    多头机制：
    - 将特征分成多个头（head），每个头独立计算注意力
    - 不同头可以关注不同类型的依赖关系（如短期/长期）
    - 最终将各头的结果拼接起来

    优点：
    1. 捕获任意位置的依赖关系（比 RNN 更高效）
    2. 允许模型同时关注多个不同的依赖模式
    3. 注意力权重可解释性强
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 线性投影层，将输入映射到 Q、K、V 空间
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        # 输出投影层
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        # 缩放因子：防止点积值过大导致 softmax 梯度消失
        self.scale = self.head_dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数
        ----
        x : torch.Tensor, shape (N, T, E)
            N: batch size, T: 序列长度, E: 嵌入维度

        返回
        ----
        torch.Tensor, shape (N, T, E)
            增强后的序列表示
        """
        N, T, E = x.shape

        # 生成 Q、K、V：形状 (N, T, 3*E) -> (N, T, 3, num_heads, head_dim) -> (3, N, num_heads, T, head_dim)
        qkv = self.qkv(x).reshape(N, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, N, num_heads, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 计算注意力分数：QK^T / sqrt(d_k)
        # 形状 (N, num_heads, T, T)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)  # 在 Key 维度做 softmax
        attn = self.dropout(attn)

        # 用注意力权重对 V 加权求和
        # 形状 (N, num_heads, T, head_dim)
        out = attn @ v

        # 重新调整形状：各头拼接 -> 线性投影
        out = out.transpose(1, 2).reshape(N, T, E)
        out = self.proj(out)
        out = self.dropout(out)

        return out


class LightCNNGRU(nn.Module):
	"""轻量 CNN-GRU 模型（严格按开题报告设计）。

	架构说明（与开题报告「轻量化 CNN-GRU 混合模型设计与优化」章节对齐）：
	1. CNN 特征提取器：三层 **深度可分离** 一维卷积，通道 16→24→32，核长 3（对应「3×1」局部模式）
	2. 通道注意力：1D **通道注意力** 模块，强化重要通道的特征响应
	3. GRU 序列建模：**2层**、**隐藏维64**（与开题要求一致），捕获长时依赖
	4. 分类头：单层线性分类器，降低参数量

	目标：参数量控制在 10 万以内，准确率 ≥95%

	输入：张量 (N, C, L) ，N=batch, C=通道数, L=序列长度
	输出：张量 (N, num_classes) 的分类 logits
	"""

	def __init__(
		self,
		in_channels: int = 1,
		num_classes: int = 2,
		gru_hidden: int = 64,  # 开题要求：64神经元
		gru_layers: int = 2,   # 开题要求：2层
		dropout: float = 0.2,  # 适中dropout，防止过拟合
	) -> None:
		super().__init__()

		# CNN 特征提取器：三层深度可分离卷积（开题要求）
		self.stem = SeparableConv1d(in_channels, 16)    # 16通道
		self.block1 = ResidualSeparableConv(16, 24)     # 24通道
		self.block2 = ResidualSeparableConv(24, 32)     # 32通道

		# 通道注意力：1D通道注意力模块（开题要求）
		self.ca = ChannelAttention1d(32, reduction=4)

		# GRU 序列建模层（开题要求：2层×64神经元）
		self.gru = nn.GRU(
			input_size=32,
			hidden_size=gru_hidden,
			num_layers=gru_layers,
			batch_first=True,
			dropout=dropout if gru_layers > 1 else 0.0,
		)

		# 分类头：简化为单层全连接（降低参数量）
		self.head = nn.Linear(gru_hidden, num_classes)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		前向传播。

		参数
		----
		x : torch.Tensor, shape (N, C, L)
			N: batch size, C: 输入通道数, L: 序列长度

		返回
		----
		torch.Tensor, shape (N, num_classes)
			分类 logits（未归一化的预测分数）
		"""
		# CNN 特征提取：三层深度可分离卷积
		x = self.stem(x)   # (N, 16, L)
		x = self.block1(x)  # (N, 24, L)，带残差连接
		x = self.block2(x)  # (N, 32, L)，带残差连接

		# 通道注意力加权（开题要求）
		x = self.ca(x)  # (N, 32, L)

		# GRU 序列建模
		x_gru = x.transpose(1, 2)  # (N, L, 32)
		_, h_n = self.gru(x_gru)  # h_n: (2, N, 64)

		# 取最后一层的隐状态作为序列表示
		seq_rep = h_n[-1]  # (N, 64)

		# 分类
		logits = self.head(seq_rep)  # (N, 2)
		return logits


def count_trainable_parameters(model: nn.Module) -> int:
    """统计模型中可训练参数的数量（不包括冻结的参数）。"""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
