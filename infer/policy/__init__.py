"""Unified policy inference backends."""

from infer.policy.base import (
    PolicyBackend,
    PolicyBackendConfig,
    PolicyObservation,
    PolicyPrediction,
    PolicyStatus,
)


def create_policy_backend(config: PolicyBackendConfig) -> PolicyBackend:
    if config.mode == "stage2":
        from infer.policy.stage2 import Stage2PolicyBackend

        return Stage2PolicyBackend(config)
    if config.mode == "v2_stage2":
        from infer.policy.v2_stage2 import V2Stage2PolicyBackend

        return V2Stage2PolicyBackend(config)
    if config.mode == "v3_stage2":
        from infer.policy.v3_stage2 import V3Stage2PolicyBackend

        return V3Stage2PolicyBackend(config)
    if config.mode == "dexjoco_dp_t":
        from infer.policy.dexjoco_dp import DexJoCoDPPolicyBackend

        return DexJoCoDPPolicyBackend(config)
    if config.mode == "dexjoco_dp_t_native44":
        from infer.policy.dexjoco_native_dp import DexJoCoNativeDPPolicyBackend

        return DexJoCoNativeDPPolicyBackend(config)
    raise ValueError(f"unsupported policy backend mode={config.mode!r}")


__all__ = [
    "PolicyBackend",
    "PolicyBackendConfig",
    "PolicyObservation",
    "PolicyPrediction",
    "PolicyStatus",
    "create_policy_backend",
]
