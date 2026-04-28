"""
CTU-CHB（PhysioNet）胎心数据管线：扫描记录、解析临床标签、划分训练/测试集、训练集高斯噪声增强。

说明（论文可引用）：
- 默认按脐血 pH 阈值做二分类（可配置），与常见宫内窘迫相关研究一致。
- 划分单位：单条胎心记录（一个 .hea/.dat），避免同一记录同时出现在训练与测试。
- 若需按产妇/胎儿聚类进一步防止泄漏，可在 manifest 中扩展分组字段后再分层划分。
"""

from fhr_data.dataset import CTUChbWindowDataset
from fhr_data.manifest import build_manifest
from fhr_data.paths import default_ctu_chb_root

__all__ = ["build_manifest", "default_ctu_chb_root", "CTUChbWindowDataset"]
