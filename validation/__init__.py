"""Validation - Stage-2 AR可视化验证模块

功能:
- 将模型生成的 MANO-D162 数据转换并渲染为高质量 3D 网格
- 叠加在原始视频上进行 AR 风格的可视化验证

子模块:
- adapter: D162 格式数据适配器
- mano_vis: MANO 渲染可视化工具
- mano_utils: MANO 坐标系和旋转转换工具
- render_utils: 渲染工具函数
"""

__all__ = []

# 核心模块 - adapter（仅需 torch 和 numpy）
try:
    from .adapter import (
        D162Adapter,
        d162_to_mano_params,
        d324_to_mano_params,
        prepare_hands_data_for_render,
        get_hands_data_from_d324,
        validate_d162_format,
        validate_d324_format,
        get_d162_component_indices,
        extract_d162_components,
    )
    __all__.extend([
        'D162Adapter',
        'd162_to_mano_params',
        'd324_to_mano_params',
        'prepare_hands_data_for_render',
        'get_hands_data_from_d324',
        'validate_d162_format',
        'validate_d324_format',
        'get_d162_component_indices',
        'extract_d162_components',
    ])
except ImportError as e:
    import warnings
    warnings.warn(f"无法导入 adapter 模块: {e}")

# mano_utils - 旋转转换工具
try:
    from .mano_utils import (
        rot6d_to_rotmat,
        rot6d_to_aa,
        matrix_to_axis_angle,
        batch_rodrigues,
        world_to_camera,
    )
    __all__.extend([
        'rot6d_to_rotmat',
        'rot6d_to_aa',
        'matrix_to_axis_angle',
        'batch_rodrigues',
        'world_to_camera',
    ])
except ImportError as e:
    import warnings
    warnings.warn(f"无法导入 mano_utils 模块: {e}")

# mano_vis - 渲染工具（可选，需要额外依赖）
try:
    from .mano_vis import (
        mano_forward,
        hand_2d_render,
        hand_plot,
        hand_render,
        create_raymond_lights,
    )
    __all__.extend([
        'mano_forward',
        'hand_2d_render',
        'hand_plot',
        'hand_render',
        'create_raymond_lights',
    ])
except ImportError as e:
    # 渲染模块是可选的，不显示警告
    pass
