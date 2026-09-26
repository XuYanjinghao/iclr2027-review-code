"""Dataset converters.

Converter dependencies are intentionally imported lazily.  This keeps pure
geometry/schema utilities usable in lightweight preprocessing and test
environments that do not install OpenCV, torch, smplx, or every raw-dataset
SDK.
"""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "BaseDatasetConverter": (".base_converter", "BaseDatasetConverter"),
    "WeakPerspectiveAligner": (".camera_alignment", "WeakPerspectiveAligner"),
    "DataAugmentation": (".augmentation", "DataAugmentation"),
    "TACOConverter": (".taco_converter", "TACOConverter"),
    "ARCTICConverter": (".arctic_converter", "ARCTICConverter"),
    "HOI4DConverter": (".hoi4d_converter", "HOI4DConverter"),
    "DexYCBConverter": (".dexybc_converter", "DexYCBConverter"),
    "H2OConverter": (".h2o_converter", "H2OConverter"),
    "HOT3DConverter": (".hot3d_converter", "HOT3DConverter"),
    "DexJoCoConverter": (".dexjoco_converter", "DexJoCoConverter"),
    "EgoDexConverter": (".egodex_converter", "EgoDexConverter"),
    "EgoVerseConverter": (".egoverse_converter", "EgoVerseConverter"),
    "MANOWithTips": (".mano_utils", "MANOWithTips"),
    "create_mano_layer": (".mano_utils", "create_mano_layer"),
    "compute_joints_from_mano_params": (".mano_utils", "compute_joints_from_mano_params"),
    "axis_angle_to_6d": (".mano_utils", "axis_angle_to_6d"),
    "JOINT_NAMES_21": (".mano_utils", "JOINT_NAMES_21"),
    "verify_joint_order": (".mano_utils", "verify_joint_order"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
