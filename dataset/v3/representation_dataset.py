"""Strict V3 batch collators layered on the mature LeRobot dataset."""

from __future__ import annotations

import torch

from dataset.lerobot_dataset import DataCollatorForHumanDemo


def _validate_v3_action_sample(sample: dict) -> None:
    action = sample.get("demo_action")
    if not isinstance(action, torch.Tensor) or action.shape != (30, 324):
        raise ValueError(f"V3 sample action must be [30,324], got {getattr(action, 'shape', None)}")
    valid = sample.get("valid_mask")
    if not isinstance(valid, torch.Tensor) or valid.shape != action.shape:
        raise ValueError("V3 sample valid_mask must match [30,324] action")
    if sample.get("action_source") != "action":
        raise ValueError("V3 sample must declare action_source='action'; state fallback is forbidden")


class V3RepresentationCollator:
    def __init__(self):
        self.base = DataCollatorForHumanDemo(padding_side="right")

    def __call__(self, instances: list[dict]) -> dict:
        quantized = ["demo_vision_features_q" in sample for sample in instances]
        if any(quantized) and not all(quantized):
            raise ValueError("V3 cannot mix FP16 and INT8 visual shards in one batch")
        for sample in instances:
            _validate_v3_action_sample(sample)
            camera_names = list(sample.get("camera_names", []))
            if camera_names != ["first_person"]:
                raise ValueError(f"V3 requires only first_person, got {camera_names}")
            camera_valid = torch.as_tensor(sample.get("camera_valid_mask", [False])).bool().reshape(-1)
            if camera_valid.shape != (1,) or not bool(camera_valid[0]):
                raise ValueError("V3 requires a valid first_person camera stream")
            vision = (
                sample.get("demo_vision_features_q")
                if all(quantized)
                else sample.get("demo_vision_features")
            )
            if not isinstance(vision, torch.Tensor):
                raise ValueError("V3 representation sample is missing visual features")
            if sample.get("visual_feature_kind") == "vjepa_precomputed":
                if vision.shape != (1, 2, 576, 1024):
                    raise ValueError(f"V3 dense cache must be [1,2,576,1024], got {tuple(vision.shape)}")
                if all(quantized):
                    scale = sample.get("demo_vision_features_scale")
                    if not isinstance(scale, torch.Tensor) or scale.shape != (1, 2, 576, 1):
                        raise ValueError(
                            "V3 INT8 scale must be [1,2,576,1], "
                            f"got {getattr(scale, 'shape', None)}"
                        )
            elif vision.ndim != 5 or vision.shape[:2] != (4, 1):
                raise ValueError(f"V3 raw video must be [4,1,3,H,W], got {tuple(vision.shape)}")
        base_instances = instances
        if all(quantized):
            base_instances = [
                {**sample, "demo_vision_features": sample["demo_vision_features_q"]}
                for sample in instances
            ]
        batch = self.base(base_instances)
        if all(quantized):
            batch["demo_vision_features_q"] = batch.pop("demo_vision_features")
            batch["demo_vision_features_scale"] = torch.stack([
                sample["demo_vision_features_scale"] for sample in instances
            ])
        batch["action_sources"] = [sample["action_source"] for sample in instances]
        batch["data_schemas"] = [sample.get("data_schema") for sample in instances]
        return batch


class V3ActionOnlyCollator:
    def __call__(self, instances: list[dict]) -> dict:
        for sample in instances:
            _validate_v3_action_sample(sample)
        return {
            "demo_action": torch.stack([sample["demo_action"] for sample in instances]),
            "valid_mask": torch.stack([sample["valid_mask"] for sample in instances]),
            "attention_mask": torch.ones(len(instances), 30, dtype=torch.bool),
            "action_sources": [sample["action_source"] for sample in instances],
            "data_schemas": [sample.get("data_schema") for sample in instances],
            "equivalence_ids": [sample.get("equivalence_id") for sample in instances],
            "task_ids": [sample.get("task_id") for sample in instances],
            "sample_count": torch.tensor(len(instances), dtype=torch.long),
        }


class V3Stage2Collator:
    """Collate the minimal causal actor/current-state/future-action contract."""

    def __init__(
        self,
        camera_names: list[str] | tuple[str, ...] | None = None,
        task_ids: list[str] | tuple[str, ...] | None = None,
    ):
        self.camera_names = tuple(
            camera_names or ("first_person", "wrist_left", "wrist_right")
        )
        if not self.camera_names:
            raise ValueError("V3 Stage-2 requires at least one configured camera")
        normalized_tasks = tuple(str(value).strip() for value in (task_ids or ()))
        if any(not value for value in normalized_tasks) or len(set(normalized_tasks)) != len(normalized_tasks):
            raise ValueError("V3 Stage-2 task_ids must be non-empty and unique")
        self.task_id_to_index = {
            task_id: index for index, task_id in enumerate(normalized_tasks)
        }

    def __call__(self, instances: list[dict]) -> dict:
        actor_images: list[torch.Tensor] = []
        actor_image_scales: list[torch.Tensor] = []
        actor_states: list[torch.Tensor] = []
        actor_state_validities: list[torch.Tensor] = []
        camera_validities: list[torch.Tensor] = []
        feature_kind: str | None = None
        for sample in instances:
            _validate_v3_action_sample(sample)
            expected_cameras = list(self.camera_names)
            if list(sample.get("camera_names", [])) != expected_cameras:
                raise ValueError(f"V3 Stage-2 requires camera order {expected_cameras}")
            camera_valid = torch.as_tensor(
                sample.get("camera_valid_mask", [False] * len(expected_cameras))
            ).bool().reshape(-1)
            if camera_valid.shape != (len(expected_cameras),) or not bool(camera_valid.any()):
                raise ValueError(
                    "V3 Stage-2 camera_valid_mask must match configured cameras "
                    "and contain at least one valid view"
                )
            state = sample.get("demo_state")
            if not isinstance(state, torch.Tensor) or state.shape != (30, 324):
                raise ValueError(f"V3 Stage-2 state window must be [30,324], got {getattr(state, 'shape', None)}")
            state_valid = sample.get("state_valid_mask")
            if not isinstance(state_valid, torch.Tensor) or state_valid.shape != state.shape:
                raise ValueError("V3 Stage-2 state_valid_mask must match [30,324] state")
            quantized = "demo_vision_features_q" in sample
            vision = (
                sample.get("demo_vision_features_q")
                if quantized
                else sample.get("demo_vision_features")
            )
            if not isinstance(vision, torch.Tensor):
                raise ValueError("V3 Stage-2 sample is missing actor visual context")
            current_kind = (
                "dense_cache"
                if sample.get("visual_feature_kind") == "vjepa_precomputed"
                else "raw_video"
            )
            if feature_kind is not None and current_kind != feature_kind:
                raise ValueError("V3 Stage-2 cannot mix raw video and dense visual cache in one batch")
            feature_kind = current_kind
            if current_kind == "dense_cache":
                expected_shape = (len(expected_cameras), 1, 576, 1024)
                if tuple(vision.shape) != expected_shape:
                    raise ValueError(
                        f"V3 Stage-2 dense cache must be {expected_shape}, "
                        f"got {tuple(vision.shape)}"
                    )
                actor_images.append(vision[:, 0])
                if quantized:
                    scale = sample.get("demo_vision_features_scale")
                    expected_scale_shape = (len(expected_cameras), 1, 576, 1)
                    if not isinstance(scale, torch.Tensor) or tuple(scale.shape) != expected_scale_shape:
                        raise ValueError(
                            f"V3 Stage-2 INT8 scale must be {expected_scale_shape}, "
                            f"got {getattr(scale, 'shape', None)}"
                        )
                    actor_image_scales.append(scale[:, 0])
            else:
                expected_prefix = (2, len(expected_cameras), 3)
                if vision.ndim != 5 or tuple(vision.shape[:3]) != expected_prefix:
                    raise ValueError(
                        f"V3 Stage-2 raw context must begin with {expected_prefix}, "
                        f"got {tuple(vision.shape)}"
                    )
                actor_images.append(vision)
            # The sampled action/state window starts at t. Only state_t is a
            # condition; no future state or previous commanded action is used.
            actor_states.append(state[0])
            actor_state_validities.append(state_valid[0].bool())
            camera_validities.append(camera_valid)
        batch = {
            "actor_state": torch.stack(actor_states),
            "actor_state_valid_mask": torch.stack(actor_state_validities),
            "future_action": torch.stack([sample["demo_action"] for sample in instances]),
            "future_valid": torch.stack([sample["valid_mask"] for sample in instances]),
            "actor_frame_validity": torch.stack([
                self._frame_validity(sample) for sample in instances
            ]),
            "actor_camera_valid_mask": torch.stack(camera_validities),
            "visual_feature_kind": feature_kind,
            "action_sources": [sample["action_source"] for sample in instances],
            "data_schemas": [sample.get("data_schema") for sample in instances],
            "task_ids": [sample.get("task_id") for sample in instances],
            "sample_count": torch.tensor(len(instances), dtype=torch.long),
        }
        if self.task_id_to_index:
            normalized = [str(sample.get("task_id", "")).strip() for sample in instances]
            unknown = sorted({value for value in normalized if value not in self.task_id_to_index})
            if unknown:
                raise ValueError(
                    "Unknown V3 Stage-2 task ID(s): "
                    f"{unknown}; configured={list(self.task_id_to_index)}"
                )
            batch["task_indices"] = torch.tensor(
                [self.task_id_to_index[value] for value in normalized], dtype=torch.long
            )
        if actor_image_scales:
            if len(actor_image_scales) != len(instances):
                raise ValueError("V3 Stage-2 cannot mix FP16 and INT8 visual cache records")
            batch["actor_images_q"] = torch.stack(actor_images)
            batch["actor_images_scale"] = torch.stack(actor_image_scales)
        else:
            batch["actor_images"] = torch.stack(actor_images)
        return batch

    @staticmethod
    def _frame_validity(sample: dict) -> torch.Tensor:
        validity = sample.get("vision_attention_mask")
        if validity is None:
            return torch.ones(2, dtype=torch.bool)
        validity = torch.as_tensor(validity).bool().reshape(-1)
        if validity.numel() == 2:
            return validity
        if validity.numel() == 1:
            return validity.expand(2).clone()
        raise ValueError(
            f"V3 Stage-2 vision_attention_mask must have 1 or 2 entries, got {validity.numel()}"
        )
