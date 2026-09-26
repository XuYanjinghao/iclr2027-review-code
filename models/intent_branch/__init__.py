"""
意图支路模块 (Intent Branch)

功能：从人手演示片段中抽取任务级意图特征 z_intent

包含：
- ActionMAE: MAE动作编码器（Encoder+Decoder）
- FiLMFusion: FiLM视觉-动作融合
- CrossAttentionFusion: 交叉注意力视觉-动作融合
- QueryPooling: DiT侧意图条件适配器可复用的压缩模块
- IntentBranch: 输出未压缩时序意图特征的意图支路
"""

from .action_mae import ActionTokenizer, ActionEncoder, ActionMAEDecoder, TubeMeta
from .film_fusion import FiLMFusion
from .cross_attention_fusion import CrossAttentionFusion
from .query_pooling import QueryPooling
from .intent_branch import IntentBranch

__all__ = [
    'ActionTokenizer',
    'ActionEncoder', 
    'ActionMAEDecoder',
    'TubeMeta',
    'FiLMFusion',
    'CrossAttentionFusion',
    'QueryPooling',
    'IntentBranch',
]
