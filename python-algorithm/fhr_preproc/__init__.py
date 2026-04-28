"""
胎心窗口级预处理：缺失插值、带通滤波、可选 FastICA 分离（需 FHR+UC 双通道信息）。

论文撰写提示
------------
- 带通上下限与采样率 fs 一起写清；CTU-CHB 为 4 Hz 的胎心率时间序列（bpm），非原始超声多普勒波形。
- FastICA 为探索性分离：可将「与原始 FHR 相关性绝对值最大」的分量作为胎儿心率主导成分（需在文中说明启发式依据）。
"""

from fhr_preproc.pipeline import FHRWindowPreprocessor, PreprocConfig

__all__ = ["FHRWindowPreprocessor", "PreprocConfig"]
