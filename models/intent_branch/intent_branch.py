"""
意图支路完整实现 (Intent Branch)

功能：从人手演示片段中抽取任务级意图特征 z_intent

结构：
1. DINOv3视觉编码（稀疏采样）
2. MAE动作编码器
3. 可配置视觉-动作融合（FiLM / Cross-Attention）
4. 输出未压缩的时序意图特征

PRD规范：
- 视觉稀疏采样：每30帧采1帧，节省计算
- Batch Folding：批量提取视觉特征
- 时序对齐/插值：FiLM 使用最近邻插值对齐到动作时间轴
- 局部交叉注意力：按动作 token 的时间跨度对齐到最近稀疏视觉帧
- 双手支持：支持MANO-D162格式，带valid_mask标记
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from .action_mae import ActionTokenizer, ActionEncoder, ActionMAEDecoder, aggregate_and_align
from .film_fusion import FiLMFusion
from .cross_attention_fusion import CrossAttentionFusion


class IntentBranch(nn.Module):
    """意图支路：Intent Branch
    
    功能：编码人手演示片段的意图特征，输出未压缩时序意图特征 z_intent_raw
    
    结构：
    - DINOv3视觉编码（冻结）+ 视觉MLP投影
    - MAE动作编码器（Encoder+Decoder）
    - 可配置视觉-动作融合（FiLM / Cross-Attention）
    - 输出未压缩的时序意图特征
    
    Args:
        vision_dim: 视觉特征维度（DINOv3 ViT-B输出768）
        action_dim: 动作输入维度（双手324）
        embed_dim: 嵌入维度（默认256）
        encoder_depth: MAE Encoder层数（默认12）
        decoder_depth: MAE Decoder层数（默认4）
        t_patch: 时间分块大小（默认4）
        sparse_sample_rate: 视觉稀疏采样率（默认30）
    """
    
    def __init__(
        self,
        vision_dim: int = 768,
        action_dim: int = 324,
        embed_dim: int = 512,  # 意图支路内部维度（保持512）
        encoder_depth: int = 12,
        decoder_depth: int = 4,
        t_patch: int = 4,
        sparse_sample_rate: int = 30,
        num_heads: int = 8,
        dropout: float = 0.1,
        support_bimanual: bool = True,
        vision_fusion: Optional[Dict] = None,
    ):
        super().__init__()
        self.vision_dim = vision_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.sparse_sample_rate = sparse_sample_rate
        self.support_bimanual = support_bimanual
        self.max_visual_frames = 256

        vision_fusion = vision_fusion or {}
        film_cfg = vision_fusion.get('film', {})
        cross_attn_cfg = vision_fusion.get('cross_attention', {})
        self.fusion_type = vision_fusion.get('fusion_type', 'film')
        self.vision_token_mode = vision_fusion.get('vision_token_mode', 'cls')
        self.film_patch_pooling = film_cfg.get('patch_pooling', 'mean')
        self.fusion_param_prefixes = []

        if self.fusion_type not in {'film', 'cross_attention'}:
            raise ValueError(f"不支持的 fusion_type: {self.fusion_type}")
        if self.vision_token_mode not in {'cls', 'all_patches'}:
            raise ValueError(f"不支持的 vision_token_mode: {self.vision_token_mode}")
        if self.fusion_type == 'film' and self.film_patch_pooling != 'mean':
            raise ValueError(f"当前仅支持 patch_pooling='mean'，收到: {self.film_patch_pooling}")
        
        # 1. 视觉MLP投影：将DINOv3特征投影到embed_dim（意图支路内部维度）
        self.vision_mlp = nn.Sequential(
            nn.Linear(vision_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )
        self.vision_frame_pos_embed = nn.Parameter(torch.zeros(self.max_visual_frames, embed_dim))
        nn.init.normal_(self.vision_frame_pos_embed, std=0.02)
        
        # 2. 动作令牌化器
        self.action_tokenizer = ActionTokenizer(
            d_h=action_dim,
            t_patch=t_patch,
            embed_dim=embed_dim,
            support_bimanual=support_bimanual
        )
        
        # 3. MAE Encoder
        self.action_encoder = ActionEncoder(
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 4. MAE Decoder（仅Stage-1使用）
        self.mae_decoder = ActionMAEDecoder(
            embed_dim=embed_dim,
            decoder_embed_dim=embed_dim * 2,
            decoder_depth=decoder_depth,
            decoder_num_heads=num_heads,
            output_dim=action_dim,
            t_patch=t_patch,
            support_bimanual=support_bimanual,
        )
        
        # 5. 可配置视觉-动作融合
        if self.fusion_type == 'film':
            self.film_fusion = FiLMFusion(
                input_dim=embed_dim,
                hidden_dim=embed_dim * 2,
                output_dim=embed_dim,
                dropout=dropout
            )
            self.fusion_param_prefixes = ['film_fusion']
        else:
            self.cross_attention_fusion = CrossAttentionFusion(
                embed_dim=embed_dim,
                num_layers=cross_attn_cfg.get('num_layers', 1),
                num_heads=cross_attn_cfg.get('num_heads', num_heads),
                dropout=cross_attn_cfg.get('dropout', dropout),
                attn_dropout=cross_attn_cfg.get('attn_dropout', 0.0),
                mlp_ratio=cross_attn_cfg.get('mlp_ratio', 4.0),
                qkv_bias=cross_attn_cfg.get('qkv_bias', True),
                attn_batch_chunk_size=cross_attn_cfg.get('attn_batch_chunk_size', 1024),
            )
            self.fusion_param_prefixes = ['cross_attention_fusion']
        
        # 可学习的掩码令牌（用于MAE训练）
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        
        print(f"IntentBranch 初始化:")
        print(f"  - 视觉维度: {vision_dim} -> {embed_dim}")
        print(f"  - 动作维度: {action_dim}")
        print(f"  - 意图支路内部维度: {embed_dim}")
        print(f"  - Encoder深度: {encoder_depth}")
        print(f"  - Decoder深度: {decoder_depth}")
        print(f"  - 稀疏采样率: {sparse_sample_rate}")
        print(f"  - 融合方式: {self.fusion_type}")
        print(f"  - 视觉token模式: {self.vision_token_mode}")
        if self.fusion_type == 'film' and self.vision_token_mode == 'all_patches':
            print(f"  - FiLM patch池化: {self.film_patch_pooling}")

    def _expand_valid_mask(self, valid_mask: Optional[torch.Tensor], target_dim: int) -> Optional[torch.Tensor]:
        """将手级/逐DoF valid_mask 统一扩展为逐DoF格式。"""
        if valid_mask is None:
            return None
        if valid_mask.shape[-1] == target_dim:
            return valid_mask.float()
        if valid_mask.shape[-1] == 2 and self.support_bimanual and target_dim % 2 == 0:
            half_dim = target_dim // 2
            return torch.cat([
                valid_mask[..., 0:1].expand(*valid_mask.shape[:-1], half_dim),
                valid_mask[..., 1:2].expand(*valid_mask.shape[:-1], half_dim),
            ], dim=-1).float()
        if valid_mask.shape[-1] == 1:
            return valid_mask.expand(*valid_mask.shape[:-1], target_dim).float()
        raise ValueError(
            f"无法将 valid_mask.shape={tuple(valid_mask.shape)} 扩展到目标维度 {target_dim}"
        )

    def _compute_token_validity(
        self,
        meta,
        valid_mask: Optional[torch.Tensor],
        t_aligned: int,
    ) -> Optional[torch.Tensor]:
        """将逐DoF有效性聚合成 token 级别有效性。"""
        if valid_mask is None:
            return None

        valid_mask = self._expand_valid_mask(valid_mask, self.action_dim)
        if valid_mask.shape[1] < t_aligned:
            pad_len = t_aligned - valid_mask.shape[1]
            pad = torch.zeros(
                valid_mask.shape[0], pad_len, valid_mask.shape[2],
                device=valid_mask.device, dtype=valid_mask.dtype
            )
            valid_mask = torch.cat([valid_mask, pad], dim=1)
        elif valid_mask.shape[1] > t_aligned:
            valid_mask = valid_mask[:, :t_aligned]

        group_items = list(self.action_tokenizer.group_to_indices.items())
        token_validity_by_group = []
        for _, idxs in group_items:
            idxs_t = torch.as_tensor(idxs, device=valid_mask.device, dtype=torch.long)
            group_valid = valid_mask[:, :, idxs_t]
            token_validity_by_group.append((group_valid.sum(dim=-1) > 0).float())

        token_validity_by_group = torch.stack(token_validity_by_group, dim=1)  # [B, n_groups, T_aligned]

        B, N_tokens = meta.group_idx.shape
        if N_tokens == 0:
            return torch.zeros(B, 0, device=valid_mask.device, dtype=valid_mask.dtype)

        t_start = meta.t_start.long().clamp(0, t_aligned - 1)
        t_end = meta.t_end.long().clamp(0, t_aligned - 1)
        span_len = (t_end - t_start + 1).clamp_min(1).to(valid_mask.dtype)

        prefix = torch.cat([
            torch.zeros(
                B,
                token_validity_by_group.shape[1],
                1,
                device=valid_mask.device,
                dtype=valid_mask.dtype,
            ),
            token_validity_by_group.cumsum(dim=-1),
        ], dim=-1)  # [B, n_groups, T_aligned + 1]

        n_groups = token_validity_by_group.shape[1]
        flat_prefix = prefix.reshape(B * n_groups, prefix.shape[-1])
        batch_offsets = torch.arange(B, device=valid_mask.device, dtype=torch.long).unsqueeze(1) * n_groups
        row_idx = (meta.group_idx.long() + batch_offsets).reshape(-1)

        start_sum = flat_prefix[row_idx, t_start.reshape(-1)].reshape(B, N_tokens)
        end_sum = flat_prefix[row_idx, (t_end.reshape(-1) + 1)].reshape(B, N_tokens)
        return (end_sum - start_sum) / span_len

    def _interpolate_nearest(self, x_sparse: torch.Tensor, T_target: int) -> torch.Tensor:
        """最近邻插值：将稀疏特征扩展到目标长度
        
        Args:
            x_sparse: [B, T_sparse, D] 稀疏特征
            T_target: int 目标时间步数
        Returns:
            x_interp: [B, T_target, D] 插值后的特征
        """
        if x_sparse.size(1) == T_target:
            return x_sparse
        
        x_t = x_sparse.permute(0, 2, 1)  # [B, D, T_sparse]
        x_interp_t = F.interpolate(x_t, size=T_target, mode='nearest')
        x_interp = x_interp_t.permute(0, 2, 1)  # [B, T_target, D]
        return x_interp
    
    def random_masking(self, tokens: torch.Tensor, mask_ratio: float = 0.75):
        """随机掩码策略（MAE训练用）
        
        Args:
            tokens: [B, N, D] 动作令牌
            mask_ratio: 掩码比例（默认0.75）
        Returns:
            visible_tokens: [B, N_vis, D] 可见令牌
            mask: [B, N] 掩码（1表示被掩蔽）
            ids_restore: [B, N] 恢复顺序的索引
            ids_keep: [B, N_vis] 保留的索引
        """
        B, N, D = tokens.shape
        len_keep = int(N * (1 - mask_ratio))
        
        # 生成随机噪声并排序
        noise = torch.rand(B, N, device=tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # 保留前len_keep个
        ids_keep = ids_shuffle[:, :len_keep]
        visible_tokens = torch.gather(
            tokens, dim=1, 
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )
        
        # 生成掩码
        mask = torch.ones(B, N, device=tokens.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return visible_tokens, mask, ids_restore, ids_keep

    def _project_vision_features(self, vision_features: torch.Tensor) -> torch.Tensor:
        """将 CLS 或 patch token 投影到意图支路内部维度。"""
        if self.vision_token_mode == 'cls' and vision_features.dim() != 3:
            raise ValueError(
                f"vision_token_mode='cls' 期望 vision_features 为 [B, T_sparse, D]，实际 {vision_features.shape}"
            )
        if self.vision_token_mode == 'all_patches' and vision_features.dim() != 4:
            raise ValueError(
                f"vision_token_mode='all_patches' 期望 vision_features 为 [B, T_sparse, N_patches, D]，"
                f"实际 {vision_features.shape}"
            )
        projected = self.vision_mlp(vision_features.to(next(self.vision_mlp.parameters()).dtype))
        t_sparse = projected.shape[1]
        if t_sparse <= self.max_visual_frames:
            frame_pos = self.vision_frame_pos_embed[:t_sparse]
        else:
            frame_pos = F.interpolate(
                self.vision_frame_pos_embed.unsqueeze(0).permute(0, 2, 1),
                size=t_sparse,
                mode='linear',
                align_corners=False,
            ).permute(0, 2, 1).squeeze(0)

        if projected.dim() == 3:
            return projected + frame_pos.unsqueeze(0).to(projected.dtype)
        return projected + frame_pos.unsqueeze(0).unsqueeze(2).to(projected.dtype)

    def _pool_patch_features(self, patch_features: torch.Tensor) -> torch.Tensor:
        """将每个稀疏帧的 patch token 聚合为帧级特征。"""
        if self.film_patch_pooling != 'mean':
            raise ValueError(f"当前仅支持 patch_pooling='mean'，收到: {self.film_patch_pooling}")
        return patch_features.mean(dim=2)

    def _average_time_features_over_tokens(
        self,
        time_features: torch.Tensor,
        meta,
        T_action: int,
    ) -> torch.Tensor:
        """将时间维特征按 token 对应时间跨度做平均。"""
        batch_size, num_tokens = meta.t_start.shape
        feature_dim = time_features.shape[-1]
        token_features = torch.zeros(
            batch_size,
            num_tokens,
            feature_dim,
            device=time_features.device,
            dtype=time_features.dtype,
        )
        if num_tokens == 0:
            return token_features

        t_start = meta.t_start.long().clamp(0, T_action - 1)
        t_end = meta.t_end.long().clamp(0, T_action - 1)
        span_len = (t_end - t_start + 1).clamp_min(1).to(time_features.dtype).unsqueeze(-1)

        prefix = torch.cat([
            torch.zeros(
                batch_size,
                1,
                feature_dim,
                device=time_features.device,
                dtype=time_features.dtype,
            ),
            time_features.cumsum(dim=1),
        ], dim=1)  # [B, T_action + 1, D]

        batch_idx = torch.arange(batch_size, device=time_features.device, dtype=torch.long).unsqueeze(1)
        start_sum = prefix[batch_idx, t_start]
        end_sum = prefix[batch_idx, t_end + 1]
        return (end_sum - start_sum) / span_len

    def _compute_aligned_sparse_indices(
        self,
        meta,
        T_action: int,
        T_sparse: int,
        sparse_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """根据 token 时间跨度，将其对齐到最近的稀疏视觉帧索引。"""
        if T_sparse <= 1 or T_action <= 1:
            return torch.zeros_like(meta.t_start, dtype=torch.long)

        token_centers = ((meta.t_start.float() + meta.t_end.float()) * 0.5).clamp(0, T_action - 1)
        frame_indices = torch.round(token_centers / max(T_action - 1, 1) * (T_sparse - 1)).long()
        frame_indices = frame_indices.clamp(0, T_sparse - 1)

        if sparse_attention_mask is not None and sparse_attention_mask.dim() == 2:
            aligned_indices = frame_indices.clone()
            for batch_idx in range(frame_indices.shape[0]):
                valid_indices = torch.nonzero(
                    sparse_attention_mask[batch_idx],
                    as_tuple=False,
                ).flatten()
                if valid_indices.numel() == 0:
                    aligned_indices[batch_idx].zero_()
                    continue

                nearest_valid = torch.argmin(
                    (valid_indices.unsqueeze(0) - frame_indices[batch_idx].unsqueeze(1)).abs(),
                    dim=1,
                )
                aligned_indices[batch_idx] = valid_indices[nearest_valid]
            frame_indices = aligned_indices

        return frame_indices

    def _select_local_vision_context(
        self,
        projected_vision: torch.Tensor,
        frame_indices: torch.Tensor,
    ) -> torch.Tensor:
        """根据对齐后的稀疏帧索引，为每个动作 token 取局部视觉上下文。"""
        if projected_vision.dim() == 3:
            gather_index = frame_indices.unsqueeze(-1).expand(-1, -1, projected_vision.shape[-1])
            selected = torch.gather(projected_vision, dim=1, index=gather_index)
            return selected.unsqueeze(2)

        if projected_vision.dim() == 4:
            num_patches = projected_vision.shape[2]
            feature_dim = projected_vision.shape[-1]
            gather_index = frame_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, num_patches, feature_dim)
            return torch.gather(projected_vision, dim=1, index=gather_index)

        raise ValueError(f"不支持的视觉特征维度: {projected_vision.shape}")

    def _apply_film_fusion(
        self,
        action_tokens: torch.Tensor,
        projected_vision: torch.Tensor,
        meta,
        T_action: int,
    ) -> torch.Tensor:
        """对动作 token 施加 FiLM 调制。"""
        framewise_vision = projected_vision if projected_vision.dim() == 3 else self._pool_patch_features(projected_vision)
        aligned_vision = self._interpolate_nearest(framewise_vision, T_action)
        gamma_t, beta_t = self.film_fusion(aligned_vision)
        gamma_tokens = self._average_time_features_over_tokens(gamma_t, meta, T_action)
        beta_tokens = self._average_time_features_over_tokens(beta_t, meta, T_action)
        return self.film_fusion.apply_film(action_tokens, gamma_tokens, beta_tokens)

    def _apply_cross_attention_fusion(
        self,
        action_tokens: torch.Tensor,
        projected_vision: torch.Tensor,
        meta,
        T_action: int,
        sparse_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """对动作 token 施加局部交叉注意力融合。"""
        frame_indices = self._compute_aligned_sparse_indices(
            meta=meta,
            T_action=T_action,
            T_sparse=projected_vision.shape[1],
            sparse_attention_mask=sparse_attention_mask,
        )
        local_context = self._select_local_vision_context(projected_vision, frame_indices)
        return self.cross_attention_fusion(action_tokens, local_context)

    def _fuse_action_tokens(
        self,
        action_tokens: torch.Tensor,
        vision_features: torch.Tensor,
        meta,
        T_action: int,
        sparse_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """根据配置的融合方式将视觉条件注入动作 token。"""
        projected_vision = self._project_vision_features(vision_features)
        if self.fusion_type == 'film':
            return self._apply_film_fusion(action_tokens, projected_vision, meta, T_action)
        return self._apply_cross_attention_fusion(
            action_tokens,
            projected_vision,
            meta,
            T_action,
            sparse_attention_mask=sparse_attention_mask,
        )
    
    def forward_mae_train(self, vision_features: torch.Tensor, 
                          action_sequence: torch.Tensor,
                          valid_mask: Optional[torch.Tensor] = None,
                          mask_ratio: float = 0.75,
                          sparse_attention_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Stage-1 MAE训练前向传播（视觉条件化、自监督）
        
        Args:
            vision_features: [B, T_sparse, vision_dim] 或 [B, T_sparse, N_patches, vision_dim]
            action_sequence: [B, T_action, action_dim] 完整动作序列
            valid_mask: [B, T_action, D_action] 有效性标记（可选，用于降低缺失段的权重）
            mask_ratio: 掩码比例
            sparse_attention_mask: [B, T_sparse] 稀疏视觉帧有效性标记（可选）
        Returns:
            dict: 包含loss等
        """
        B, T_action, D_action = action_sequence.shape
        valid_mask_dof = self._expand_valid_mask(valid_mask, D_action)
        if valid_mask_dof is not None:
            action_sequence = action_sequence * valid_mask_dof.to(action_sequence.dtype)

        # 1. 动作令牌化（内部自动对齐到 t_patch 整数倍，返回填充帧数）
        tokens, meta, pad_frames = self.action_tokenizer(action_sequence, valid_mask_dof)  # [B, N_tokens, embed_dim]
        B, N_tokens, D = tokens.shape
        T_aligned = T_action + pad_frames
        token_validity = self._compute_token_validity(meta, valid_mask_dof, T_aligned)
        if token_validity is not None:
            tokens = tokens * token_validity.unsqueeze(-1).to(tokens.dtype)

        # 2. 随机掩码
        visible_tokens, mask, ids_restore, ids_keep = self.random_masking(tokens, mask_ratio)
        B, N_vis, _ = visible_tokens.shape

        # 3. MAE Encoder（仅编码可见令牌）
        visible_positions = torch.gather(meta.t_start.long() // max(self.action_tokenizer.t_patch, 1), 1, ids_keep)
        encoded_visible = self.action_encoder(visible_tokens, token_positions=visible_positions)

        # 4. 为可见令牌构造元数据
        from models.intent_branch.action_mae import TubeMeta
        visible_meta = TubeMeta(
            group_idx=torch.gather(meta.group_idx, 1, ids_keep),
            tube_idx=torch.gather(meta.tube_idx, 1, ids_keep),
            t_start=torch.gather(meta.t_start, 1, ids_keep),
            t_end=torch.gather(meta.t_end, 1, ids_keep),
            part_idx=torch.gather(meta.part_idx, 1, ids_keep),
            hand_idx=torch.gather(meta.hand_idx, 1, ids_keep),
        )

        # 5. 可配置视觉-动作融合
        fused_visible = self._fuse_action_tokens(
            action_tokens=encoded_visible,
            vision_features=vision_features,
            meta=visible_meta,
            T_action=T_action,
            sparse_attention_mask=sparse_attention_mask,
        )

        # 6. MAE Decoder重建完整令牌序列（可见+掩蔽）
        pred_tokens = self.mae_decoder(fused_visible, mask, ids_restore, meta)  # [B, N_tokens, D]

        # 7. 目标：原始令牌（包含位置信息的嵌入）
        target_tokens = tokens.detach()  # [B, N_tokens, D]

        # 8. 仅在被掩蔽位置计算MSE
        token_loss = (pred_tokens - target_tokens) ** 2  # [B, N_tokens, D]
        token_loss = token_loss.mean(dim=-1)  # [B, N_tokens]

        # 9. 根据逐 token 的 valid_mask 对缺失手 / 填充帧降权
        if token_validity is not None:
            effective_mask = mask * token_validity
        else:
            effective_mask = mask

        # 防止除0
        denom = effective_mask.sum().clamp_min(1.0)
        loss = (token_loss * effective_mask).sum() / denom
        
        return {
            'loss': loss,
            'pred_tokens': pred_tokens,
            'mask': mask,
            'visible_tokens': visible_tokens,
            'encoded_visible': encoded_visible,
            'fused_visible': fused_visible,
        }
    
    def forward(self, vision_features: torch.Tensor, 
                action_sequence: torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                sparse_attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """推理前向传播：提取未压缩时序意图特征
        
        Args:
            vision_features: [B, T_sparse, vision_dim] 或 [B, T_sparse, N_patches, vision_dim]
            action_sequence: [B, T_action, action_dim] 完整动作序列
            valid_mask: [B, T_action, action_dim] 双手有效性标记（可选）
            attention_mask: [B, T_action] 时间步有效性标记（可选，True表示有效）
                           或 [B, T_sparse] 稀疏帧有效性标记（会自动插值到T_action）
            sparse_attention_mask: [B, T_sparse] 稀疏视觉帧有效性标记（可选）。
                                 当 attention_mask 代表动作时间轴时，可额外传入该参数
                                 以便局部视觉对齐时避开 padding 帧。
        Returns:
            z_intent_raw: [B, T_action, embed_dim] 未压缩的时序意图特征
        """
        B, T_action, _ = action_sequence.shape
        valid_mask_dof = self._expand_valid_mask(valid_mask, self.action_dim)
        if valid_mask_dof is not None:
            action_sequence = action_sequence * valid_mask_dof.to(action_sequence.dtype)
        
        # 1. 动作令牌化（pad_frames 在推理时不影响 loss，仅保证分块完整性）
        tokens, meta, pad_frames = self.action_tokenizer(action_sequence, valid_mask_dof)
        token_validity = self._compute_token_validity(meta, valid_mask_dof, T_action + pad_frames)
        if token_validity is not None:
            tokens = tokens * token_validity.unsqueeze(-1).to(tokens.dtype)

        # 2. MAE Encoder（完整编码，不掩码）
        token_positions = (meta.t_start.long() // max(self.action_tokenizer.t_patch, 1)).clamp_min(0)
        encoded = self.action_encoder(tokens, token_positions=token_positions)

        if (
            sparse_attention_mask is None
            and attention_mask is not None
            and attention_mask.dim() == 2
            and attention_mask.shape[1] == vision_features.shape[1]
        ):
            sparse_attention_mask = attention_mask

        # 3. 配置化视觉-动作融合，再聚合对齐到时间步
        fused_tokens = self._fuse_action_tokens(
            action_tokens=encoded,
            vision_features=vision_features,
            meta=meta,
            T_action=T_action,
            sparse_attention_mask=sparse_attention_mask,
        )
        if token_validity is not None:
            fused_tokens = fused_tokens * token_validity.unsqueeze(-1).to(fused_tokens.dtype)
        z_intent_raw = aggregate_and_align(fused_tokens, meta, T_action)  # [B, T_action, embed_dim]
        
        # 4. 应用 attention_mask：padding位置置零
        if attention_mask is not None:
            # 处理维度不匹配：如果是稀疏帧mask，插值到T_action
            if attention_mask.shape[1] != T_action:
                # attention_mask: [B, T_sparse] -> [B, T_action]
                # 使用最近邻插值
                mask_expanded = attention_mask.unsqueeze(-1).float()  # [B, T_sparse, 1]
                mask_aligned = self._interpolate_nearest(mask_expanded, T_action)  # [B, T_action, 1]
            else:
                # attention_mask: [B, T_action] -> [B, T_action, 1]
                mask_aligned = attention_mask.unsqueeze(-1).float()
            
            z_intent_raw = z_intent_raw * mask_aligned
        
        return z_intent_raw
    
    def forward_without_vision(self, action_sequence: torch.Tensor,
                               valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """缺失视觉模态时的降级前向传播
        
        Args:
            action_sequence: [B, T_action, action_dim] 完整动作序列
            valid_mask: [B, T_action, 2] 双手有效性标记（可选）
        Returns:
            z_intent_raw: [B, T_action, embed_dim] 未压缩的时序意图特征
        """
        B, T_action, _ = action_sequence.shape
        valid_mask_dof = self._expand_valid_mask(valid_mask, self.action_dim)
        if valid_mask_dof is not None:
            action_sequence = action_sequence * valid_mask_dof.to(action_sequence.dtype)
        
        # 1. 动作令牌化
        tokens, meta, pad_frames = self.action_tokenizer(action_sequence, valid_mask_dof)
        token_validity = self._compute_token_validity(meta, valid_mask_dof, T_action + pad_frames)
        if token_validity is not None:
            tokens = tokens * token_validity.unsqueeze(-1).to(tokens.dtype)

        # 2. MAE Encoder
        token_positions = (meta.t_start.long() // max(self.action_tokenizer.t_patch, 1)).clamp_min(0)
        encoded = self.action_encoder(tokens, token_positions=token_positions)
        if token_validity is not None:
            encoded = encoded * token_validity.unsqueeze(-1).to(encoded.dtype)

        # 3. 聚合对齐
        A_h = aggregate_and_align(encoded, meta, T_action)
        
        # 4. 跳过视觉融合（恒等变换）
        z_intent_raw = A_h

        return z_intent_raw
