"""
执行主体条件编码模块 (Actor Condition)

功能：编码执行主体（人手/机器人）的视觉和本体状态

包含：
- VisionAdaptor: 视觉特征适配器（提取所有patch tokens）
- ActorCondition: 完整的执行主体条件编码
"""

from .vision_adaptor import VisionAdaptor
from .actor_condition import ActorCondition

__all__ = [
    'VisionAdaptor',
    'ActorCondition',
]
