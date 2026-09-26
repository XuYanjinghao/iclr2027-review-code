"""Action-iBOT objective and EMA teacher for V3."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .action import V3ActionEncoder


class ActionIBOTHead(nn.Module):
    def __init__(self, input_dim: int, cfg: Mapping | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        hidden = int(cfg.get("head_hidden_dim", 2048))
        bottleneck = int(cfg.get("bottleneck_dim", 256))
        self.prototypes = int(cfg.get("prototype_count", 8192))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        self.prototype_weight = nn.Parameter(torch.empty(self.prototypes, bottleneck))
        nn.init.trunc_normal_(self.prototype_weight, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        features = F.normalize(self.mlp(tokens), dim=-1, eps=1e-6)
        weight = F.normalize(self.prototype_weight, dim=-1, eps=1e-6)
        return F.linear(features, weight)


class ActionIBOT(nn.Module):
    def __init__(self, student: V3ActionEncoder, cfg: Mapping | None = None):
        super().__init__()
        self.cfg = dict(cfg or {})
        self.student_head = ActionIBOTHead(student.embed_dim, self.cfg)
        self.teacher_encoder = copy.deepcopy(student)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.student_temperature = float(self.cfg.get("student_temperature", 0.1))
        self.teacher_temperature_start = float(self.cfg.get("teacher_temperature_start", 0.04))
        self.teacher_temperature = float(self.cfg.get("teacher_temperature", 0.07))
        self.teacher_temperature_warmup_steps = int(self.cfg.get("teacher_temperature_warmup_steps", 30_000))
        self.center_momentum = float(self.cfg.get("teacher_center_momentum", 0.9))
        self.ema_momentum_start = float(self.cfg.get("ema_momentum", 0.996))
        self.ema_momentum_end = float(self.cfg.get("ema_momentum_end", 1.0))
        self.register_buffer("center", torch.zeros(1, 1, self.student_head.prototypes))
        self._pending_center_sum: torch.Tensor | None = None
        self._pending_center_count: torch.Tensor | None = None
        self._freeze_teacher()

    def _freeze_teacher(self) -> None:
        self.teacher_encoder.eval()
        self.teacher_head.eval()
        for parameter in (*self.teacher_encoder.parameters(), *self.teacher_head.parameters()):
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher_encoder.eval()
        self.teacher_head.eval()
        return self

    def teacher_temp(self, step: int) -> float:
        if self.teacher_temperature_warmup_steps <= 0:
            return self.teacher_temperature
        progress = min(max(int(step), 0) / self.teacher_temperature_warmup_steps, 1.0)
        return self.teacher_temperature_start + progress * (self.teacher_temperature - self.teacher_temperature_start)

    def ema_momentum(self, step: int, total_steps: int) -> float:
        progress = min(max(int(step), 0) / max(int(total_steps), 1), 1.0)
        cosine = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.ema_momentum_start + cosine * (self.ema_momentum_end - self.ema_momentum_start)

    @torch.no_grad()
    def update_teacher(self, student: V3ActionEncoder, *, step: int, total_steps: int) -> float:
        self.update_center()
        momentum = self.ema_momentum(step, total_steps)
        for teacher_param, student_param in zip(self.teacher_encoder.parameters(), student.parameters()):
            teacher_param.mul_(momentum).add_(student_param.detach(), alpha=1.0 - momentum)
        for teacher_param, student_param in zip(self.teacher_head.parameters(), self.student_head.parameters()):
            teacher_param.mul_(momentum).add_(student_param.detach(), alpha=1.0 - momentum)
        return momentum

    @torch.no_grad()
    def update_center(self) -> None:
        """Apply one center EMA update from all microbatches in this optimizer step."""
        if self._pending_center_sum is None or self._pending_center_count is None:
            return
        count = self._pending_center_count
        batch_center = self._pending_center_sum / count.clamp_min(1.0)
        updated = self.center * self.center_momentum + batch_center.view(1, 1, -1) * (
            1.0 - self.center_momentum
        )
        self.center.copy_(torch.where(count > 0, updated, self.center))
        self._pending_center_sum = None
        self._pending_center_count = None

    def forward(
        self,
        student_encoder: V3ActionEncoder,
        action: torch.Tensor,
        valid_mask: torch.Tensor | None,
        group_mask: torch.Tensor,
        *,
        step: int = 0,
    ) -> dict[str, torch.Tensor]:
        student = student_encoder(action, valid_mask, group_mask, return_encoding=True)
        student_logits = self.student_head(student.tokens)
        with torch.no_grad():
            teacher = self.teacher_encoder(action, valid_mask, None, return_encoding=True)
            teacher_logits = self.teacher_head(teacher.tokens)
            if self.training:
                teacher_validity = teacher.timestep_validity.to(dtype=torch.float32)
                current_sum = (
                    teacher_logits.float() * teacher_validity.unsqueeze(-1)
                ).sum(dim=(0, 1))
                current_count = teacher_validity.sum()
                self._pending_center_sum = (
                    current_sum if self._pending_center_sum is None else self._pending_center_sum + current_sum
                )
                self._pending_center_count = (
                    current_count
                    if self._pending_center_count is None
                    else self._pending_center_count + current_count
                )
            teacher_prob = F.softmax(
                (teacher_logits.float() - self.center) / self.teacher_temp(step), dim=-1
            )
        student_log_prob = F.log_softmax(student_logits.float() / self.student_temperature, dim=-1)
        loss_mask = group_mask.any(dim=-1) & student.timestep_validity & teacher.timestep_validity
        token_loss = -(teacher_prob * student_log_prob).sum(dim=-1)
        loss = (token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1)
        with torch.no_grad():
            metric_mask = loss_mask.to(dtype=torch.float32)
            metric_count = metric_mask.sum().clamp_min(1.0)
            teacher_entropy = (
                -(teacher_prob * teacher_prob.clamp_min(1e-8).log()).sum(dim=-1)
                * metric_mask
            ).sum() / metric_count
            student_prob = student_log_prob.detach().exp()
            student_entropy = (
                -(student_prob * student_prob.clamp_min(1e-8).log()).sum(dim=-1)
                * metric_mask
            ).sum() / metric_count
            agreement = (
                (teacher_prob.argmax(dim=-1) == student_prob.argmax(dim=-1)).to(torch.float32)
                * metric_mask
            ).sum() / metric_count
        return {
            "loss": loss,
            "student_tokens": student.tokens,
            "teacher_tokens": teacher.tokens,
            "loss_mask": loss_mask,
            "masked_timestep_ratio": loss_mask.float().sum() / student.timestep_validity.float().sum().clamp_min(1),
            "teacher_entropy": teacher_entropy.detach(),
            "student_entropy": student_entropy.detach(),
            "teacher_student_agreement": agreement.detach(),
            "teacher_temperature": loss.new_tensor(self.teacher_temp(step)),
        }
