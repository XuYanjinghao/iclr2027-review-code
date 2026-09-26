"""
RDT/DiT模块

包含：
- RDT: 原始RDT模型（保留兼容性）
- DexDiT: DexterousMapping的DiT模型（Intent/Vision交替注意力）
- blocks: 基础构建块
"""

from .model import RDT, DexDiT
from .blocks import (
    RDTBlock, 
    DexBlock, 
    CrossAttention, 
    TimestepEmbedder, 
    FinalLayer,
    MultiHeadOutput
)

__all__ = [
    'RDT',
    'DexDiT',
    'RDTBlock',
    'DexBlock',
    'CrossAttention',
    'TimestepEmbedder',
    'FinalLayer',
    'MultiHeadOutput',
]
