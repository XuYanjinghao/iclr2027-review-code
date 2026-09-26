"""Action-latent-only DiT used by DexterousMapping V3 Stage-2."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn

from models.rdt.blocks import DexRmsNorm

from .stage2_blocks import GlobalConditionFusion, StateConditionAdapter, V3LatentDiTBlock


class V3LatentDiT(nn.Module):
    """Conditional velocity field whose main sequence is only action latents."""

    def __init__(self, cfg: Mapping | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        self.latent_dim = int(cfg.get("latent_dim", 512))
        self.hidden_dim = int(cfg.get("hidden_dim", 768))
        self.token_count = int(cfg.get("token_count", 30))
        self.state_dim = int(cfg.get("state_dim", 324))
        self.visual_dim = int(cfg.get("visual_dim", self.hidden_dim))
        self.depth = int(cfg.get("depth", 10))
        self.num_heads = int(cfg.get("heads", cfg.get("num_heads", 12)))
        self.repa_enabled = bool(dict(cfg.get("repa", {})).get("enabled", True))
        self.repa_layer_depth = int(dict(cfg.get("repa", {})).get("layer_depth", 4))
        task_cfg = dict(cfg.get("task_id_conditioning", {}))
        self.task_id_conditioning_enabled = bool(task_cfg.get("enabled", False))
        if self.token_count <= 0 or self.depth <= 0:
            raise ValueError("token_count and depth must be positive")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.repa_enabled and not 1 <= self.repa_layer_depth <= self.depth:
            raise ValueError("repa.layer_depth must be in [1, depth]")

        self.input_projection = nn.Linear(self.latent_dim, self.hidden_dim)
        # Keep the cache/data contract at native V-JEPA width and project only
        # once before the DiT blocks when the policy width is smaller.
        self.visual_projection = (
            nn.Identity()
            if self.visual_dim == self.hidden_dim
            else nn.Linear(self.visual_dim, self.hidden_dim)
        )
        self.state_adapter = StateConditionAdapter(self.state_dim, self.hidden_dim)
        self.condition_fusion = GlobalConditionFusion(self.hidden_dim)
        self.task_embedding: nn.Embedding | None = None
        if self.task_id_conditioning_enabled:
            task_count = int(task_cfg.get("num_tasks", 0))
            if task_count <= 0:
                raise ValueError("task-ID conditioning requires num_tasks > 0")
            self.task_embedding = nn.Embedding(task_count, self.hidden_dim)
            # Preserve the exact unconditioned function at initialization. Each
            # task row subsequently receives its own gradient through the shared
            # block modulation path.
            nn.init.zeros_(self.task_embedding.weight)
        self.blocks = nn.ModuleList([
            V3LatentDiTBlock(
                self.hidden_dim,
                self.num_heads,
                mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
                dropout=float(cfg.get("dropout", 0.0)),
            )
            for _ in range(self.depth)
        ])
        self.output_norm = DexRmsNorm(self.hidden_dim, eps=1e-6)
        self.output_projection = nn.Linear(self.hidden_dim, self.latent_dim)
        self.repa_head = (
            nn.Sequential(
                DexRmsNorm(self.hidden_dim, eps=1e-6),
                nn.Linear(self.hidden_dim, self.latent_dim),
            )
            if self.repa_enabled
            else None
        )

    def prepare_visual_condition(
        self, visual_tokens: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        projected = self.visual_projection(visual_tokens)
        return tuple(block.prepare_visual_condition(projected) for block in self.blocks)

    def forward(
        self,
        noisy_latent: torch.Tensor,
        flow_time: torch.Tensor,
        visual_tokens: torch.Tensor,
        state: torch.Tensor,
        state_validity: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        latent_validity: torch.Tensor | None = None,
        task_indices: torch.Tensor | None = None,
        return_repa: bool = False,
        prepared_visual_condition: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        expected = (noisy_latent.shape[0], self.token_count, self.latent_dim)
        if tuple(noisy_latent.shape) != expected:
            raise ValueError(
                f"V3 DiT main sequence must be action latent [B,{self.token_count},{self.latent_dim}], "
                f"got {tuple(noisy_latent.shape)}"
            )
        if visual_tokens.ndim != 3 or visual_tokens.shape[0] != noisy_latent.shape[0]:
            raise ValueError(f"visual_tokens must be [B,N,{self.visual_dim}], got {tuple(visual_tokens.shape)}")
        if visual_tokens.shape[-1] != self.visual_dim:
            raise ValueError(f"visual_tokens channel must remain {self.visual_dim}")
        if latent_validity is not None and latent_validity.shape != noisy_latent.shape[:2]:
            raise ValueError(f"latent_validity must be {tuple(noisy_latent.shape[:2])}")

        # State and time stay in the modulation branch; neither can change the
        # main sequence length asserted above.
        global_condition = self.condition_fusion(
            self.state_adapter(state, state_validity), flow_time
        )
        if self.task_embedding is not None:
            if task_indices is None or task_indices.shape != (noisy_latent.shape[0],):
                raise ValueError(
                    "task_indices must be [B] when task-ID conditioning is enabled; "
                    f"got {getattr(task_indices, 'shape', None)}"
                )
            global_condition = global_condition + self.task_embedding(
                task_indices.to(device=noisy_latent.device, dtype=torch.long)
            ).to(dtype=global_condition.dtype)
        elif task_indices is not None:
            raise ValueError("task_indices were provided but task-ID conditioning is disabled")
        if prepared_visual_condition is None:
            visual_tokens = self.visual_projection(visual_tokens)
        elif len(prepared_visual_condition) != len(self.blocks):
            raise ValueError("prepared visual condition must match DiT depth")
        x = self.input_projection(noisy_latent)
        positions = torch.arange(self.token_count, device=x.device).unsqueeze(0).expand(x.shape[0], -1)
        repa_hidden: torch.Tensor | None = None
        for layer_index, block in enumerate(self.blocks, start=1):
            x = block(
                x,
                visual_tokens,
                global_condition,
                token_positions=positions,
                latent_validity=latent_validity,
                visual_mask=visual_mask,
                prepared_visual_condition=(
                    None if prepared_visual_condition is None
                    else prepared_visual_condition[layer_index - 1]
                ),
            )
            if self.repa_enabled and layer_index == self.repa_layer_depth:
                repa_hidden = x
        velocity = self.output_projection(self.output_norm(x))
        if latent_validity is not None:
            velocity = velocity * latent_validity.unsqueeze(-1).to(dtype=velocity.dtype)
        result = {"prediction": velocity, "velocity": velocity}
        if return_repa:
            if self.repa_head is None or repa_hidden is None:
                raise RuntimeError("REPA output requested but model.repa is disabled")
            repa_prediction = self.repa_head(repa_hidden)
            if latent_validity is not None:
                repa_prediction = repa_prediction * latent_validity.unsqueeze(-1).to(repa_prediction.dtype)
            result["repa_prediction"] = repa_prediction
        return result
