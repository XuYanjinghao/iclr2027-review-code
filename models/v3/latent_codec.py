"""Frozen V3 action codec and post-hoc Stage-2 latent normalization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .release_paths import resolve_metadata, find_release_root


def file_sha256(path: str | Path, *, chunk_size: int = 8 << 20) -> str:
    """Return a content identity that changes even when a path is overwritten."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(int(chunk_size)):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor names, dtypes, shapes and bytes independent of checkpoint packaging."""
    if not state:
        raise ValueError("Cannot hash an empty state_dict")
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state_dict[{key!r}] is not a tensor")
        tensor = value.detach().to(device="cpu").contiguous()
        metadata = f"{key}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "little"))
        digest.update(metadata)
        raw = tensor.view(torch.uint8).numpy().tobytes()
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


@dataclass(frozen=True)
class V3LatentContract:
    representation_version: str
    encoder_depth: int
    extraction_mode: str
    last_k: int
    token_count: int
    latent_dim: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "V3LatentContract":
        extraction = dict(value.get("extraction", {}))
        contract = cls(
            representation_version=str(value.get("representation_version", "v3")),
            encoder_depth=int(value.get("encoder_depth", value.get("depth", 8))),
            extraction_mode=str(
                value.get("extraction_mode", extraction.get("mode", "last_k_mean"))
            ).lower(),
            last_k=int(value.get("last_k", extraction.get("last_k", 2))),
            token_count=int(value.get("token_count", 30)),
            latent_dim=int(value.get("latent_dim", 512)),
        )
        if contract.extraction_mode != "last_k_mean":
            raise ValueError("V3 latent extraction only supports mode='last_k_mean'")
        if not 1 <= contract.last_k <= contract.encoder_depth:
            raise ValueError("latent contract last_k must be in [1, encoder_depth]")
        if contract.token_count <= 0 or contract.latent_dim <= 0:
            raise ValueError("latent contract token_count and latent_dim must be positive")
        return contract

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mean_last_k_hidden_layers(
    hidden_layers: Sequence[torch.Tensor],
    last_k: int,
) -> torch.Tensor:
    """Extract a configurable mean from the final encoder hidden layers."""
    last_k = int(last_k)
    if last_k <= 0 or last_k > len(hidden_layers):
        raise ValueError(f"last_k must be in [1,{len(hidden_layers)}], got {last_k}")
    selected = list(hidden_layers[-last_k:])
    if not selected or any(layer.shape != selected[0].shape for layer in selected):
        raise ValueError("all selected hidden layers must have the same shape")
    return torch.stack(selected, dim=0).mean(dim=0)


def _metadata_contract(metadata: Mapping[str, Any]) -> Mapping[str, Any] | None:
    value = metadata.get("latent_contract")
    if isinstance(value, Mapping):
        return value
    # Decoder exports produced before the explicit Stage-2 contract store the
    # equivalent information under latent_definition/shape_contract.
    definition = metadata.get("latent_definition")
    shape = metadata.get("shape_contract")
    if isinstance(definition, Mapping) and isinstance(shape, Mapping):
        latent_shape = shape.get("latent", [30, 512])
        if definition.get("source") == "last_k_layers":
            return {
                "representation_version": metadata.get("representation_version", "v3"),
                "encoder_depth": max(definition.get("layer_indices", [8])),
                "extraction_mode": "last_k_mean"
                if definition.get("scale") == "mean"
                else "unsupported",
                "last_k": definition.get("last_k", 1),
                "token_count": latent_shape[0],
                "latent_dim": latent_shape[1],
            }
    return None


def validate_latent_contract(
    expected: V3LatentContract,
    metadata: Mapping[str, Any],
    *,
    source: str,
) -> None:
    raw = _metadata_contract(metadata)
    if raw is None:
        raise ValueError(f"{source} has no V3 latent_contract metadata")
    actual = V3LatentContract.from_mapping(raw)
    mismatches = {
        key: (expected.to_dict()[key], actual.to_dict()[key])
        for key in expected.to_dict()
        if expected.to_dict()[key] != actual.to_dict()[key]
    }
    if mismatches:
        raise ValueError(f"V3 latent contract mismatch in {source}: {mismatches}")


def load_latent_statistics(
    path: str | Path,
    contract: V3LatentContract,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    stats_path = Path(path).expanduser()
    if not stats_path.is_file():
        raise FileNotFoundError(f"V3 latent statistics do not exist: {stats_path}")
    payload = torch.load(stats_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Invalid V3 latent statistics payload: {stats_path}")
    validate_latent_contract(contract, payload, source=str(stats_path))
    mean = torch.as_tensor(payload.get("mean"), dtype=torch.float32).reshape(-1)
    std = torch.as_tensor(payload.get("std"), dtype=torch.float32).reshape(-1)
    if mean.shape != (contract.latent_dim,) or std.shape != mean.shape:
        raise ValueError(
            f"V3 latent stats must be [{contract.latent_dim}], got mean={tuple(mean.shape)}, std={tuple(std.shape)}"
        )
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("V3 latent statistics must contain finite mean and positive finite std")
    return mean, std, resolve_metadata(dict(payload), find_release_root(stats_path))


class V3ActionLatentCodec(nn.Module):
    """Frozen encoder/decoder with normalization used only around Stage-2."""

    def __init__(
        self,
        action_encoder: nn.Module,
        action_decoder: nn.Module,
        *,
        contract: V3LatentContract | Mapping[str, Any],
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        eps: float = 1e-6,
        normalization_enabled: bool = True,
    ):
        super().__init__()
        self.contract = (
            contract if isinstance(contract, V3LatentContract) else V3LatentContract.from_mapping(contract)
        )
        self.action_encoder = action_encoder
        self.action_decoder = action_decoder
        self.eps = float(eps)
        self.normalization_enabled = bool(normalization_enabled)
        self.geometry_warp: nn.Module | None = None
        mean = torch.as_tensor(latent_mean, dtype=torch.float32).reshape(-1)
        std = torch.as_tensor(latent_std, dtype=torch.float32).reshape(-1)
        if mean.shape != (self.contract.latent_dim,) or std.shape != mean.shape:
            raise ValueError(f"latent mean/std must be [{self.contract.latent_dim}]")
        if (std <= 0).any():
            raise ValueError("latent std must be positive")
        self.register_buffer("latent_mean", mean)
        self.register_buffer("latent_std", std)
        self._validate_encoder_contract()
        self.freeze()

    def _validate_encoder_contract(self) -> None:
        depth = getattr(self.action_encoder, "depth", None)
        latent_dim = getattr(self.action_encoder, "embed_dim", None)
        horizon = getattr(self.action_encoder, "horizon", None)
        for name, actual, expected in (
            ("encoder_depth", depth, self.contract.encoder_depth),
            ("latent_dim", latent_dim, self.contract.latent_dim),
            ("token_count", horizon, self.contract.token_count),
        ):
            if actual is not None and int(actual) != expected:
                raise ValueError(f"V3 codec {name} mismatch: encoder={actual}, contract={expected}")
        definition = getattr(self.action_encoder, "latent_definition", None)
        if isinstance(definition, Mapping):
            if (
                definition.get("source") != "last_k_layers"
                or int(definition.get("last_k", 0)) != self.contract.last_k
                or definition.get("scale") != "mean"
            ):
                raise ValueError(
                    "V3 action encoder extraction does not match codec contract: "
                    f"encoder={dict(definition)}, contract={self.contract.to_dict()}"
                )

    def freeze(self) -> None:
        for module in (self.action_encoder, self.action_decoder):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.action_encoder.eval()
        self.action_decoder.eval()
        return self

    @torch.no_grad()
    def encode_raw(
        self,
        action: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        latent = self.action_encoder(action, valid_mask)
        expected = (action.shape[0], self.contract.token_count, self.contract.latent_dim)
        if tuple(latent.shape) != expected:
            raise ValueError(f"action encoder must return {expected}, got {tuple(latent.shape)}")
        return latent

    def normalize(self, raw_latent: torch.Tensor) -> torch.Tensor:
        if not self.normalization_enabled:
            return raw_latent
        if self.geometry_warp is not None:
            with torch.autocast(device_type=raw_latent.device.type, enabled=False):
                normalized = (raw_latent.float() - self.latent_mean) / (self.latent_std + self.eps)
                return self.geometry_warp(normalized)
        return (raw_latent - self.latent_mean.to(dtype=raw_latent.dtype)) / (
            self.latent_std.to(dtype=raw_latent.dtype) + self.eps
        )

    def denormalize(self, normalized_latent: torch.Tensor) -> torch.Tensor:
        if self.geometry_warp is not None:
            normalized_latent = self.geometry_warp.inverse(normalized_latent)
        if not self.normalization_enabled:
            return normalized_latent
        return normalized_latent * (
            self.latent_std.to(dtype=normalized_latent.dtype) + self.eps
        ) + self.latent_mean.to(dtype=normalized_latent.dtype)

    @torch.no_grad()
    def decode_raw(
        self,
        raw_latent: torch.Tensor,
        validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.action_decoder(
            raw_latent,
            horizon=self.contract.token_count,
            context_validity=validity,
            query_validity=validity,
        )

    @torch.no_grad()
    def decode_normalized(
        self,
        normalized_latent: torch.Tensor,
        validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # This ordering is the central Stage-2/decoder scale contract.
        return self.decode_raw(self.denormalize(normalized_latent), validity)

    def decode_normalized_with_input_grad(
        self,
        normalized_latent: torch.Tensor,
        validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode while retaining gradients only with respect to the latent.

        Stage-2 keeps every decoder parameter frozen, but an auxiliary decoded
        action loss still needs to propagate through the decoder into the DiT.
        The inference helpers above intentionally remain under ``no_grad``.
        """
        raw_latent = self.denormalize(normalized_latent)
        return self.action_decoder(
            raw_latent,
            horizon=self.contract.token_count,
            context_validity=validity,
            query_validity=validity,
        )
