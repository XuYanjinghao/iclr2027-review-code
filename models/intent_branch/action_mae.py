"""
动作编码器模块：MAE动作编码器（Encoder+Decoder）

包含：
1. ActionTokenizer: 动作令牌化器（归一化、空间分解、时空分块、嵌入、位置编码）
2. ActionEncoder: MAE Encoder（Transformer）
3. ActionMAEDecoder: MAE Decoder（仅Stage-1使用）
4. 辅助工具：TubeMeta元数据、聚合对齐函数

时空分块策略（PRD规范）：
- 空间分组: 6个解剖学组（手腕+拇指+食指+中指+无名指+小指），双手12组
- 时间切分: 使用t_patch参数（如T=16, t_patch=4 → 4个时间段）
- Token数: N = 空间组数 × 时间段数（如12×4=48）
"""

from typing import Tuple, NamedTuple, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rotary import RotaryTransformerEncoderLayer

# ============================================================
# MANO-D162 解剖学分组配置
# ============================================================
# 单手162维，双手324维 (162 × 2)

# === 左手6个解剖学分组 (0-161) ===
LEFT_HAND_ANATOMICAL_GROUPS = {
    "left_wrist": list(range(90, 102)),  # 12维
    "left_thumb": list(range(72, 90)) + list(range(150, 162)),  # 30维
    "left_index": list(range(0, 18)) + list(range(102, 114)),  # 30维
    "left_middle": list(range(18, 36)) + list(range(114, 126)),  # 30维
    "left_ring": list(range(54, 72)) + list(range(138, 150)),  # 30维
    "left_pinky": list(range(36, 54)) + list(range(126, 138)),  # 30维
}

# === 右手6个解剖学分组 (偏移162) ===
RIGHT_HAND_ANATOMICAL_GROUPS = {
    "right_wrist": [i + 162 for i in range(90, 102)],
    "right_thumb": [i + 162 for i in range(72, 90)] + [i + 162 for i in range(150, 162)],
    "right_index": [i + 162 for i in range(0, 18)] + [i + 162 for i in range(102, 114)],
    "right_middle": [i + 162 for i in range(18, 36)] + [i + 162 for i in range(114, 126)],
    "right_ring": [i + 162 for i in range(54, 72)] + [i + 162 for i in range(138, 150)],
    "right_pinky": [i + 162 for i in range(36, 54)] + [i + 162 for i in range(126, 138)],
}

# === 单手分组（6个组）===
SINGLE_HAND_ANATOMICAL_GROUPS = {
    "wrist": list(range(90, 102)),
    "thumb": list(range(72, 90)) + list(range(150, 162)),
    "index": list(range(0, 18)) + list(range(102, 114)),
    "middle": list(range(18, 36)) + list(range(114, 126)),
    "ring": list(range(54, 72)) + list(range(138, 150)),
    "pinky": list(range(36, 54)) + list(range(126, 138)),
}

# 双手合并分组（12个组）
BIMANUAL_ANATOMICAL_GROUPS = {**LEFT_HAND_ANATOMICAL_GROUPS, **RIGHT_HAND_ANATOMICAL_GROUPS}


class TubeMeta(NamedTuple):
    """时空管元数据：记录每个动作令牌的分组、时间范围等信息"""
    group_idx: torch.Tensor   # [B, N_tokens] 部件组索引
    tube_idx: torch.Tensor    # [B, N_tokens] 管索引
    t_start: torch.Tensor     # [B, N_tokens] 起始时间步
    t_end: torch.Tensor       # [B, N_tokens] 结束时间步
    part_idx: torch.Tensor    # [B, N_tokens] 解剖部件索引（wrist/thumb/...）
    hand_idx: torch.Tensor    # [B, N_tokens] 左右手索引（left/right）


class ActionTokenBatch(NamedTuple):
    """Tokenized action sequence with token-level validity for masked attention."""
    tokens: torch.Tensor
    meta: TubeMeta
    pad_frames: int
    token_validity: Optional[torch.Tensor]
    attention_mask: Optional[torch.Tensor]
    action_valid_mask: Optional[torch.Tensor]


class ActionTokenizer(nn.Module):
    """动作令牌化器：将原始关节角序列转换为动作令牌
    
    处理流程：
    1. normalize: Z-score归一化
    2. patchify: 空间分解 + 时空分块
    3. embed: MLP嵌入到目标维度
    4. positional encoding: 添加可学习的位置编码
    
    Args:
        d_h: 输入关节维度（162单手，324双手）
        t_patch: 时间窗口大小（默认4帧）
        embed_dim: 输出嵌入维度（默认256）
        support_bimanual: 是否支持双手
    """
    
    def __init__(self, d_h: int = 324, t_patch: int = 4, embed_dim: int = 256, 
                 support_bimanual: bool = True, max_time_steps: int = 2048):
        super().__init__()
        self.d_h = d_h
        self.t_patch = t_patch
        self.embed_dim = embed_dim
        self.support_bimanual = support_bimanual
        self.max_time_steps = max_time_steps
        
        # 根据输入维度选择分组配置
        if self.support_bimanual:
            self.group_to_indices = BIMANUAL_ANATOMICAL_GROUPS
        else:
            self.group_to_indices = SINGLE_HAND_ANATOMICAL_GROUPS

        self.part_names = ["wrist", "thumb", "index", "middle", "ring", "pinky"]
        self.part_name_to_idx = {name: idx for idx, name in enumerate(self.part_names)}
        self.hand_names = ["left", "right"] if self.support_bimanual else ["single"]
        self.hand_name_to_idx = {name: idx for idx, name in enumerate(self.hand_names)}
        self.group_part_indices = []
        self.group_hand_indices = []
        for group_name in self.group_to_indices.keys():
            if self.support_bimanual:
                hand_name, part_name = group_name.split("_", 1)
            else:
                hand_name, part_name = "single", group_name
            self.group_part_indices.append(self.part_name_to_idx[part_name])
            self.group_hand_indices.append(self.hand_name_to_idx[hand_name])
        
        self.n_groups = len(self.group_to_indices)
        flat_dim_max = max(len(idxs) for idxs in self.group_to_indices.values()) * t_patch
        self.flat_dim_max = flat_dim_max
        
        # MLP嵌入层
        self.embed = nn.Sequential(
            nn.Linear(flat_dim_max, embed_dim), 
            nn.GELU(), 
            nn.Linear(embed_dim, embed_dim)
        )

        self.part_embed = nn.Embedding(len(self.part_names), embed_dim)
        self.hand_embed = nn.Embedding(len(self.hand_names), embed_dim)
        
        # 归一化统计量buffer
        self.register_buffer('joint_mean', torch.zeros(d_h))
        self.register_buffer('joint_std', torch.ones(d_h))
        
        nn.init.normal_(self.part_embed.weight, std=0.02)
        nn.init.normal_(self.hand_embed.weight, std=0.02)
    
    def normalize(self, q_h: torch.Tensor) -> torch.Tensor:
        """Z-score归一化"""
        q_norm = (q_h - self.joint_mean.view(1, 1, -1)) / self.joint_std.view(1, 1, -1).clamp_min(1e-6)
        return q_norm

    def patchify(self, q_norm: torch.Tensor) -> Tuple[torch.Tensor, TubeMeta, int]:
        """时空分块

        当 T 不是 t_patch 的整数倍时，在末尾复制最后一帧（Replication Padding）
        使总长度对齐到 t_patch 的最小倍数，并返回填充帧数 pad_frames。

        Returns:
            patches: [B, N_tokens, flat_dim_max]
            meta: TubeMeta
            pad_frames: int  填充的帧数（0 表示无需填充）
        """
        B, T, D = q_norm.shape

        # 右填充：复制最后一帧直到对齐
        pad_frames = (self.t_patch - T % self.t_patch) % self.t_patch
        if pad_frames > 0:
            last_frame = q_norm[:, -1:, :]  # [B, 1, D]
            q_norm = torch.cat([q_norm, last_frame.expand(B, pad_frames, D)], dim=1)
        T_aligned = T + pad_frames

        flat_dim_max = self.flat_dim_max
        tokens = []
        g_idx_all, t_idx_all, t_s_all, t_e_all = [], [], [], []
        p_idx_all, h_idx_all = [], []
        tube_counter = 0

        for g_idx, (group_name, idxs) in enumerate(self.group_to_indices.items()):
            group_feats = q_norm[..., idxs]
            part_idx = self.group_part_indices[g_idx]
            hand_idx = self.group_hand_indices[g_idx]

            for t_start in range(0, T_aligned, self.t_patch):
                t_end = t_start + self.t_patch
                tube = group_feats[:, t_start:t_end, :]
                flat = tube.reshape(B, -1)

                if flat.size(-1) < flat_dim_max:
                    pad_size = flat_dim_max - flat.size(-1)
                    flat = F.pad(flat, (0, pad_size), value=0.0)

                tokens.append(flat)
                g_idx_all.append(torch.full((B, 1), g_idx, device=q_norm.device))
                t_idx_all.append(torch.full((B, 1), tube_counter, device=q_norm.device))
                t_s_all.append(torch.full((B, 1), t_start, device=q_norm.device))
                t_e_all.append(torch.full((B, 1), t_end - 1, device=q_norm.device))
                p_idx_all.append(torch.full((B, 1), part_idx, device=q_norm.device))
                h_idx_all.append(torch.full((B, 1), hand_idx, device=q_norm.device))
                tube_counter += 1

        patches = torch.stack(tokens, dim=1) if tokens else torch.zeros(B, 0, flat_dim_max, device=q_norm.device)
        group_idx = torch.cat(g_idx_all, dim=1).squeeze(-1) if g_idx_all else torch.zeros(B, 0, device=q_norm.device)
        tube_idx = torch.cat(t_idx_all, dim=1).squeeze(-1) if t_idx_all else torch.zeros(B, 0, device=q_norm.device)
        t_start_tensor = torch.cat(t_s_all, dim=1).squeeze(-1) if t_s_all else torch.zeros(B, 0, device=q_norm.device)
        t_end_tensor = torch.cat(t_e_all, dim=1).squeeze(-1) if t_e_all else torch.zeros(B, 0, device=q_norm.device)
        part_idx_tensor = torch.cat(p_idx_all, dim=1).squeeze(-1) if p_idx_all else torch.zeros(B, 0, device=q_norm.device)
        hand_idx_tensor = torch.cat(h_idx_all, dim=1).squeeze(-1) if h_idx_all else torch.zeros(B, 0, device=q_norm.device)

        meta = TubeMeta(group_idx, tube_idx, t_start_tensor, t_end_tensor, part_idx_tensor, hand_idx_tensor)
        return patches, meta, pad_frames

    def forward(self, q_h: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, TubeMeta, int]:
        """完整的令牌化流程

        Args:
            q_h: [B, T, D_h] 原始关节角序列
            valid_mask: [B, T, D_h] 有效性标记（可选，未使用，保留接口兼容性）
        Returns:
            tokens: [B, N_tokens, embed_dim] 动作令牌
            meta: TubeMeta 元数据
            pad_frames: int 末尾填充的帧数（0 表示无填充）
        """
        q_norm = self.normalize(q_h)
        patches, meta, pad_frames = self.patchify(q_norm)

        if patches.numel() > 0 and patches.size(-1) != self.embed[0].in_features:
            pad_dim = self.embed[0].in_features - patches.size(-1)
            patches = F.pad(patches, (0, pad_dim))

        tokens = self.embed(patches)
        tokens = tokens + self.part_embed(meta.part_idx.long()) + self.hand_embed(meta.hand_idx.long())

        return tokens, meta, pad_frames


def expand_action_valid_mask(
    valid_mask: Optional[torch.Tensor],
    target_dim: int,
    *,
    support_bimanual: bool = True,
) -> Optional[torch.Tensor]:
    """Expand frame/hand validity to per-DoF validity."""
    if valid_mask is None:
        return None
    mask = valid_mask.float()
    if mask.dim() == 2:
        return mask.unsqueeze(-1).expand(*mask.shape, target_dim)
    if mask.dim() != 3:
        raise ValueError(f"valid_mask must be [B,T], [B,T,1/2], or [B,T,D], got {tuple(mask.shape)}")
    if mask.shape[-1] == target_dim:
        return mask
    if mask.shape[-1] == 2 and support_bimanual and target_dim % 2 == 0:
        half_dim = target_dim // 2
        return torch.cat(
            [
                mask[..., 0:1].expand(*mask.shape[:-1], half_dim),
                mask[..., 1:2].expand(*mask.shape[:-1], half_dim),
            ],
            dim=-1,
        )
    if mask.shape[-1] == 1:
        return mask.expand(*mask.shape[:-1], target_dim)
    raise ValueError(f"Cannot expand valid_mask.shape={tuple(mask.shape)} to {target_dim}")


def compute_token_validity(
    tokenizer: ActionTokenizer,
    meta: TubeMeta,
    valid_mask: Optional[torch.Tensor],
    t_aligned: int,
) -> Optional[torch.Tensor]:
    """Aggregate per-DoF validity into token-level validity.

    A token is valid at a frame when at least one DoF in its anatomical group is
    valid. Token validity is the fraction of valid frames inside its t_patch.
    """
    if valid_mask is None:
        return None

    valid_mask = expand_action_valid_mask(
        valid_mask,
        tokenizer.d_h,
        support_bimanual=tokenizer.support_bimanual,
    )
    if valid_mask.shape[1] < t_aligned:
        pad_len = t_aligned - valid_mask.shape[1]
        pad = torch.zeros(
            valid_mask.shape[0],
            pad_len,
            valid_mask.shape[2],
            device=valid_mask.device,
            dtype=valid_mask.dtype,
        )
        valid_mask = torch.cat([valid_mask, pad], dim=1)
    elif valid_mask.shape[1] > t_aligned:
        valid_mask = valid_mask[:, :t_aligned]

    group_validity = []
    for _, idxs in tokenizer.group_to_indices.items():
        idxs_t = torch.as_tensor(idxs, device=valid_mask.device, dtype=torch.long)
        group_valid = valid_mask[:, :, idxs_t]
        group_validity.append((group_valid.sum(dim=-1) > 0).float())

    group_validity = torch.stack(group_validity, dim=1)  # [B, n_groups, T_aligned]
    batch_size, n_tokens = meta.group_idx.shape
    if n_tokens == 0:
        return torch.zeros(batch_size, 0, device=valid_mask.device, dtype=valid_mask.dtype)

    t_start = meta.t_start.long().clamp(0, t_aligned - 1)
    t_end = meta.t_end.long().clamp(0, t_aligned - 1)
    span_len = (t_end - t_start + 1).clamp_min(1).to(valid_mask.dtype)

    prefix = torch.cat(
        [
            torch.zeros(
                batch_size,
                group_validity.shape[1],
                1,
                device=valid_mask.device,
                dtype=valid_mask.dtype,
            ),
            group_validity.cumsum(dim=-1),
        ],
        dim=-1,
    )
    n_groups = group_validity.shape[1]
    flat_prefix = prefix.reshape(batch_size * n_groups, prefix.shape[-1])
    batch_offsets = torch.arange(batch_size, device=valid_mask.device, dtype=torch.long).unsqueeze(1) * n_groups
    row_idx = (meta.group_idx.long() + batch_offsets).reshape(-1)
    start_sum = flat_prefix[row_idx, t_start.reshape(-1)].reshape(batch_size, n_tokens)
    end_sum = flat_prefix[row_idx, (t_end.reshape(-1) + 1)].reshape(batch_size, n_tokens)
    return (end_sum - start_sum) / span_len


def token_key_attention_mask(token_validity: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Build a safe self-attention mask where invalid tokens cannot be K/V.

    The mask keeps query rows permissive to avoid all-padding NaNs. Invalid
    query outputs should still be zeroed after every encoder/fusion boundary.
    """
    if token_validity is None:
        return None
    key_valid = token_validity > 0
    batch_size, n_tokens = key_valid.shape
    if n_tokens == 0:
        return key_valid[:, None, :]
    # If a sample has no valid keys, allow all keys for attention stability.
    safe_key_valid = torch.where(
        key_valid.any(dim=1, keepdim=True),
        key_valid,
        torch.ones_like(key_valid),
    )
    return safe_key_valid.unsqueeze(1).expand(batch_size, n_tokens, n_tokens)


def tokenize_action_with_validity(
    tokenizer: ActionTokenizer,
    action: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> ActionTokenBatch:
    """Tokenize actions after applying validity masking.

    Data loaders may already normalize actions. This helper does not change
    normalization; it only zeroes invalid normalized DoFs before tokenization,
    masks invalid tokens before attention, and exposes masks for callers to zero
    encoder outputs after attention.
    """
    action_valid_mask = expand_action_valid_mask(
        valid_mask,
        tokenizer.d_h,
        support_bimanual=tokenizer.support_bimanual,
    )
    action_for_tokens = action
    if action_valid_mask is not None:
        action_for_tokens = action_for_tokens * action_valid_mask.to(action_for_tokens.dtype)

    tokens, meta, pad_frames = tokenizer(action_for_tokens, valid_mask=action_valid_mask)
    token_validity = compute_token_validity(
        tokenizer,
        meta,
        action_valid_mask,
        action.shape[1] + pad_frames,
    )
    attention_mask = token_key_attention_mask(token_validity)
    if token_validity is not None:
        tokens = tokens * token_validity.unsqueeze(-1).to(tokens.dtype)
    return ActionTokenBatch(
        tokens=tokens,
        meta=meta,
        pad_frames=pad_frames,
        token_validity=token_validity,
        attention_mask=attention_mask,
        action_valid_mask=action_valid_mask,
    )


class ActionEncoder(nn.Module):
    """MAE Encoder: Transformer编码器
    
    Args:
        embed_dim: 输入令牌维度（默认256）
        depth: Transformer层数（默认12）
        num_heads: 注意力头数（默认8）
        mlp_ratio: MLP隐藏层扩展比例（默认4.0）
        dropout: Dropout比例（默认0.1）
    """
    
    def __init__(self, embed_dim: int = 256, depth: int = 12, num_heads: int = 8,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.layers = nn.ModuleList(
            [
                RotaryTransformerEncoderLayer(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    norm_layer=nn.LayerNorm,
                    qkv_bias=True,
                    qk_norm=False,
                )
                for _ in range(depth)
            ]
        )
        
    def forward(self, tokens: torch.Tensor, 
                token_positions: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """编码动作令牌
        
        Args:
            tokens: [B, N_tokens, embed_dim] 动作令牌
            attention_mask: [B, N_tokens, N_tokens] 注意力掩码（可选）
        Returns:
            encoded: [B, N_tokens, embed_dim] 编码后的特征
        """
        x = tokens
        for layer in self.layers:
            x = layer(
                x,
                token_positions=token_positions,
                rotary_mask=None,
                attention_mask=attention_mask,
            )
        return x


class ActionMAEDecoder(nn.Module):
    """MAE Decoder: 仅在Stage-1自监督训练时使用
    
    Args:
        embed_dim: 编码器输出维度（默认256）
        decoder_embed_dim: 解码器嵌入维度（默认512）
        decoder_depth: 解码器层数（默认4）
        decoder_num_heads: 解码器注意力头数（默认8）
        output_dim: 输出维度（默认324，双手MANO-D162）
    """
    
    def __init__(self, embed_dim: int = 256, decoder_embed_dim: int = 512,
                 decoder_depth: int = 4, decoder_num_heads: int = 8,
                 output_dim: int = 324, t_patch: int = 4, max_tokens: int = 2048,
                 support_bimanual: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.output_dim = output_dim
        self.t_patch = t_patch
        self.max_tokens = max_tokens
        self.support_bimanual = support_bimanual
        
        # 编码器到解码器的投影
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        
        # 可学习的掩码令牌
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_part_embed = nn.Embedding(6, decoder_embed_dim)
        self.decoder_hand_embed = nn.Embedding(2 if support_bimanual else 1, decoder_embed_dim)

        self.decoder = nn.ModuleList(
            [
                RotaryTransformerEncoderLayer(
                    embed_dim=decoder_embed_dim,
                    num_heads=decoder_num_heads,
                    mlp_ratio=4.0,
                    dropout=0.1,
                    norm_layer=nn.LayerNorm,
                    qkv_bias=True,
                    qk_norm=False,
                )
                for _ in range(decoder_depth)
            ]
        )
        
        # 输出投影（预测动作令牌嵌入）
        self.decoder_pred = nn.Linear(decoder_embed_dim, embed_dim)
        
        # 初始化
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.decoder_part_embed.weight, std=0.02)
        nn.init.normal_(self.decoder_hand_embed.weight, std=0.02)
    
    def forward(self, visible_tokens: torch.Tensor, 
                mask: torch.Tensor,
                ids_restore: torch.Tensor,
                meta: TubeMeta) -> torch.Tensor:
        """解码重建被掩蔽的动作
        
        Args:
            visible_tokens: [B, N_vis, embed_dim] 可见令牌（经FiLM调制后）
            mask: [B, N] 掩码（1表示被掩蔽）
            ids_restore: [B, N] 恢复原始顺序的索引
        Returns:
            pred: [B, N, output_dim * t_patch] 预测的原始动作块
        """
        B, N_vis, _ = visible_tokens.shape
        N = mask.shape[1]
        
        # 投影到解码器维度
        x = self.decoder_embed(visible_tokens)
        
        # 添加掩码令牌（确保数据类型一致）
        mask_tokens = self.mask_token.expand(B, N - N_vis, -1).to(x.dtype)
        
        # 标准MAE恢复顺序：将[可见令牌 | 掩码令牌]按shuffle顺序拼接，再用ids_restore gather回原始顺序
        # ids_restore[j] = token j在shuffled序列中的位置，gather后x_[j] = shuffled[ids_restore[j]]
        # 即：位置j的token来自shuffled序列的ids_restore[j]位置：
        #   - ids_restore[j] < N_vis → j是可见token，取对应编码
        #   - ids_restore[j] >= N_vis → j是masked token，取mask_token
        x_shuffled = torch.cat([x, mask_tokens], dim=1)  # [B, N, decoder_embed_dim] 按shuffle顺序
        x_ = torch.gather(
            x_shuffled, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_embed_dim)
        )  # [B, N, decoder_embed_dim] 恢复到原始顺序
        
        x_ = x_ + self.decoder_part_embed(meta.part_idx.long()).to(x_.dtype)
        x_ = x_ + self.decoder_hand_embed(meta.hand_idx.long()).to(x_.dtype)

        token_positions = (meta.t_start.long() // max(self.t_patch, 1)).clamp_min(0)
        for layer in self.decoder:
            x_ = layer(x_, token_positions=token_positions)
        
        # 输出投影
        pred = self.decoder_pred(x_)
        
        return pred


def aggregate_and_align(enc_tokens: torch.Tensor, meta: TubeMeta, T: int) -> torch.Tensor:
    """将token级输出聚合并按时间步对齐
    
    Args:
        enc_tokens: [B, N_tokens, D] 编码器输出
        meta: TubeMeta 元数据
        T: 目标时间步数
    Returns:
        aligned: [B, T, D] 对齐到时间步的特征
    """
    B, N, D = enc_tokens.shape
    device = enc_tokens.device

    if N == 0 or T <= 0:
        return torch.zeros(B, T, D, device=device, dtype=enc_tokens.dtype)
    
    z = torch.zeros(B, T, D, device=device, dtype=enc_tokens.dtype)
    counts = torch.zeros(B, T, 1, device=device, dtype=enc_tokens.dtype)
    
    max_span = (meta.t_end - meta.t_start).max().item() + 1
    t_start = meta.t_start.long()
    t_end = meta.t_end.long()
    
    offsets = torch.arange(max_span, device=device).unsqueeze(0).unsqueeze(0)
    time_indices = t_start.unsqueeze(-1) + offsets
    span_lengths = (t_end - t_start + 1).unsqueeze(-1)
    valid_mask = offsets < span_lengths
    time_indices = time_indices.clamp(0, T - 1)
    
    time_indices_flat = time_indices.reshape(B, N * max_span)
    valid_mask_flat = valid_mask.reshape(B, N * max_span)
    
    enc_tokens_expanded = enc_tokens.unsqueeze(2).expand(B, N, max_span, D)
    enc_tokens_flat = enc_tokens_expanded.reshape(B, N * max_span, D)

    batch_offsets = (
        torch.arange(B, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(B, N * max_span)
        * T
    )
    flat_indices = (time_indices_flat + batch_offsets).reshape(-1)
    flat_valid = valid_mask_flat.reshape(-1)
    valid_flat_indices = flat_indices[flat_valid]

    flat_features = enc_tokens_flat.reshape(B * N * max_span, D)[flat_valid]
    flat_z = z.reshape(B * T, D)
    flat_counts = counts.reshape(B * T, 1)

    flat_z.index_add_(0, valid_flat_indices, flat_features)
    flat_counts.index_add_(
        0,
        valid_flat_indices,
        torch.ones(valid_flat_indices.numel(), 1, device=device, dtype=enc_tokens.dtype),
    )

    z = flat_z.reshape(B, T, D)
    counts = flat_counts.reshape(B, T, 1)
    return z / counts.clamp_min(1.0)
