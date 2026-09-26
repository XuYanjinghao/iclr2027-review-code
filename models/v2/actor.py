"""Actor-condition encoder for the v2 latent policy."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .visual import VisualTokenProjector


def _as_config(value: Optional[Mapping]) -> dict:
    return dict(value or {})


class ActorConditionEncoder(nn.Module):
    def __init__(self, cfg: Mapping, *, visual_dim: int, dim: int):
        super().__init__()
        cfg = _as_config(cfg)
        self.dim = int(cfg.get("dim", dim))
        self.visual_projector = VisualTokenProjector(visual_dim, self.dim, dropout=float(cfg.get("dropout", 0.1)))
        self.proprio_dim = int(cfg.get("proprio_dim", 324))
        self.proprio_proj = nn.Sequential(
            nn.Linear(self.proprio_dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )
        self.robot_ids = list(cfg.get("robot_ids", []))
        self.robot_id_to_index = {robot_id: i + 1 for i, robot_id in enumerate(self.robot_ids)}
        self.robot_embed = nn.Embedding(len(self.robot_ids) + 1, self.dim)

    def _robot_indices(
        self,
        robot_id: Optional[Sequence[str] | torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if robot_id is None:
            return torch.zeros(batch_size, device=device, dtype=torch.long)
        if isinstance(robot_id, torch.Tensor):
            return robot_id.to(device=device, dtype=torch.long).clamp(0, len(self.robot_ids))
        return torch.as_tensor(
            [self.robot_id_to_index.get(str(item), 0) for item in robot_id],
            device=device,
            dtype=torch.long,
        )

    def forward(
        self,
        visual_features: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        robot_id: Optional[Sequence[str] | torch.Tensor] = None,
    ) -> torch.Tensor:
        visual_tokens = self.visual_projector(visual_features)
        bsz = visual_tokens.shape[0]
        tokens = [visual_tokens]
        robot_token = self.robot_embed(self._robot_indices(robot_id, bsz, visual_tokens.device)).unsqueeze(1)
        tokens.append(robot_token)
        if proprio is not None:
            prop = proprio[:, -1] if proprio.dim() == 3 else proprio
            if prop.shape[-1] != self.proprio_dim:
                if prop.shape[-1] < self.proprio_dim:
                    prop = F.pad(prop, (0, self.proprio_dim - prop.shape[-1]))
                else:
                    prop = prop[..., : self.proprio_dim]
            tokens.append(self.proprio_proj(prop).unsqueeze(1))
        return torch.cat(tokens, dim=1)
