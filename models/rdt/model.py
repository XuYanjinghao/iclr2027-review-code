# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DiT: https://github.com/facebookresearch/DiT
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------
# Modified for DexterousMapping:
# - 添加DexDiT支持Intent/Vision交替注意力
# - 移除语言条件依赖
# --------------------------------------------------------
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rdt.blocks import (FinalLayer, RDTBlock, DexBlock, TimestepEmbedder,
                               MultiHeadOutput,
                               get_1d_sincos_pos_embed_from_grid,
                               get_multimodal_cond_pos_embed)


class RDT(nn.Module):
    """
    Class for Robotics Diffusion Transformers.
    """
    def __init__(
        self,
        output_dim=128,
        horizon=32,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        max_lang_cond_len=1024,
        img_cond_len=4096,
        lang_pos_embed_config=None,
        img_pos_embed_config=None,
        dtype=torch.bfloat16
    ):
        super().__init__()
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.max_lang_cond_len = max_lang_cond_len
        self.img_cond_len = img_cond_len
        self.dtype = dtype
        self.lang_pos_embed_config = lang_pos_embed_config
        self.img_pos_embed_config = img_pos_embed_config

        self.t_embedder = TimestepEmbedder(hidden_size, dtype=dtype)
        self.freq_embedder = TimestepEmbedder(hidden_size, dtype=dtype)
        
        # We will use trainable sin-cos embeddings
        # [timestep; state; action]
        self.x_pos_embed = nn.Parameter(
            torch.zeros(1, horizon+3, hidden_size))
        # Language conditions
        self.lang_cond_pos_embed = nn.Parameter(
            torch.zeros(1, max_lang_cond_len, hidden_size))
        # Image conditions
        self.img_cond_pos_embed = nn.Parameter(
            torch.zeros(1, img_cond_len, hidden_size))

        self.blocks = nn.ModuleList([
            RDTBlock(hidden_size, num_heads) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, output_dim)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize pos_embed by sin-cos embedding
        x_pos_embed = get_multimodal_cond_pos_embed(
            embed_dim=self.hidden_size,
            mm_cond_lens=OrderedDict([
                ('timestep', 1),
                ('ctrl_freq', 1),
                ('state', 1),
                ('action', self.horizon),
            ])
        )
        self.x_pos_embed.data.copy_(torch.from_numpy(x_pos_embed).float().unsqueeze(0))

        if self.lang_pos_embed_config is None:
            lang_cond_pos_embed = get_1d_sincos_pos_embed_from_grid(
                self.hidden_size, torch.arange(self.max_lang_cond_len))
        else:
            lang_cond_pos_embed = get_multimodal_cond_pos_embed(
                embed_dim=self.hidden_size,
                mm_cond_lens=OrderedDict(self.lang_pos_embed_config),
                embed_modality=False
            )
        self.lang_cond_pos_embed.data.copy_(
            torch.from_numpy(lang_cond_pos_embed).float().unsqueeze(0))
        
        if self.img_pos_embed_config is None:
            img_cond_pos_embed = get_1d_sincos_pos_embed_from_grid(
                self.hidden_size, torch.arange(self.img_cond_len))
        else:
            img_cond_pos_embed = get_multimodal_cond_pos_embed(
                embed_dim=self.hidden_size,
                mm_cond_lens=OrderedDict(self.img_pos_embed_config),
                embed_modality=False
            )
        self.img_cond_pos_embed.data.copy_(
            torch.from_numpy(img_cond_pos_embed).float().unsqueeze(0))

        # Initialize timestep and control freq embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.freq_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.freq_embedder.mlp[2].weight, std=0.02)
            
        # Initialize the final layer: 改为小方差初始化，避免零初始化截断梯度
        nn.init.normal_(self.final_layer.ffn_final.fc2.weight, std=0.02)
        nn.init.constant_(self.final_layer.ffn_final.fc2.bias, 0)
        
        # Move all the params to given data type:
        self.to(self.dtype)

    def forward(self, x, freq, t, lang_c, img_c, lang_mask=None, img_mask=None):
        """
        Forward pass of RDT.
        
        x: (B, T, D), state + action token sequence, T = horizon + 1,
            dimension D is assumed to be the same as the hidden size.
        freq: (B,), a scalar indicating control frequency.
        t: (B,) or (1,), diffusion timesteps.
        lang_c: (B, L_lang, D) or None, language condition tokens (variable length),
            dimension D is assumed to be the same as the hidden size.
        img_c: (B, L_img, D) or None, image condition tokens (fixed length),
            dimension D is assumed to be the same as the hidden size.
        lang_mask: (B, L_lang) or None, language condition mask (True for valid).
        img_mask: (B, L_img) or None, image condition mask (True for valid).
        """
        t = self.t_embedder(t).unsqueeze(1)             # (B, 1, D) or (1, 1, D)
        freq = self.freq_embedder(freq).unsqueeze(1)    # (B, 1, D)
        # Append timestep to the input tokens
        if t.shape[0] == 1:
            t = t.expand(x.shape[0], -1, -1)
        x = torch.cat([t, freq, x], dim=1)               # (B, T+1, D)
        
        # Add multimodal position embeddings
        x = x + self.x_pos_embed
        # Note the lang is of variable length
        lang_c = lang_c + self.lang_cond_pos_embed[:, :lang_c.shape[1]]
        img_c = img_c + self.img_cond_pos_embed

        # Forward pass
        conds = [lang_c, img_c]
        masks = [lang_mask, img_mask]
        for i, block in enumerate(self.blocks):
            c, mask = conds[i%2], masks[i%2]
            x = block(x, c, mask)                       # (B, T+1, D)
        # Inject the language condition at the final layer
        x = self.final_layer(x)                         # (B, T+1, out_channels)

        # Only preserve the action tokens
        x = x[:, -self.horizon:]
        return x


class DexDiT(nn.Module):
    """
    DexterousMapping的DiT模型
    
    PRD规范（更新）：
    - 条件注入：采用交叉注意力机制，交替注入意图特征和视觉特征
    - Intent Blocks (奇数块): Self-Attention → Cross-Attention(Key/Value=Intent) → FFN
    - Vision Blocks (偶数块): Self-Attention → Cross-Attention(Key/Value=Vision) → FFN
    - 输入处理：多模态token拼接方案
        * 本体状态投影：[B, 1, proprio_dim] → [B, 1, embed_dim] （共享MLP）
        * 噪声动作投影：[B, pred_horizon, action_dim] → [B, pred_horizon, embed_dim] （共享MLP）
        * 时间步投影：[B, 1] → [B, embed_dim] → [B, 1, embed_dim] （独立MLP）
        * Token拼接：[proprio_token, action_tokens, time_token] → [B, 2+pred_horizon, embed_dim]
    - 输出：预测干净动作（clean action prediction）
    
    Args:
        output_dim: 输出动作维度（默认324，双手MANO-D162）
        horizon: 预测时间步数（默认50）
        hidden_size: 隐藏层维度（默认512）
        depth: Transformer层数（默认12）
        num_heads: 注意力头数（默认8）
        intent_cond_len: 意图条件长度（默认32）
        vision_cond_len: 视觉条件长度（默认196）
        proprio_dim: 本体状态维度（默认348）
        dtype: 数据类型
    """
    def __init__(
        self,
        output_dim=324,
        horizon=50,
        hidden_size=512,
        depth=12,
        num_heads=8,
        intent_cond_len=32,
        vision_cond_len=196,
        proprio_dim=348,
        intent_dim=1024,  # Intent条件维度（应与hidden_size一致，IntentBranch直接输出此维度）
        vision_dim=512,  # Vision条件维度（默认256，应与ActorCondition的embed_dim一致）
        dtype=torch.bfloat16,
        use_proprio_token=True,
        enable_repa=False,
        repa_layer_depth=4,
        action_position_encoding="legacy_linear_rope",
        action_num_groups=0,
        action_num_time_tokens=0,
    ):
        super().__init__()
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.output_dim = output_dim
        self.intent_cond_len = intent_cond_len
        self.vision_cond_len = vision_cond_len
        self.proprio_dim = proprio_dim
        self.dtype = dtype
        self.use_proprio_token = bool(use_proprio_token)
        self.enable_repa = bool(enable_repa)
        self.repa_layer_depth = int(repa_layer_depth)
        self.action_position_encoding = str(action_position_encoding).lower()
        valid_action_position_encodings = {
            "legacy_linear_rope",
            "factorized_temporal_rope_group_embedding",
        }
        if self.action_position_encoding not in valid_action_position_encodings:
            raise ValueError(
                "action_position_encoding must be one of "
                f"{sorted(valid_action_position_encodings)}, got "
                f"{self.action_position_encoding!r}"
            )
        self.action_num_groups = int(action_num_groups)
        self.action_num_time_tokens = int(action_num_time_tokens)
        if self.action_position_encoding == "factorized_temporal_rope_group_embedding":
            if self.action_num_groups <= 0 or self.action_num_time_tokens <= 0:
                raise ValueError(
                    "factorized action position encoding requires positive "
                    "action_num_groups and action_num_time_tokens"
                )
            expected_horizon = self.action_num_groups * self.action_num_time_tokens
            if expected_horizon != int(horizon):
                raise ValueError(
                    "factorized action topology does not match horizon: "
                    f"groups={self.action_num_groups}, time_tokens={self.action_num_time_tokens}, "
                    f"product={expected_horizon}, horizon={int(horizon)}"
                )
            # ActionTokenizer emits group-major tokens: each anatomical group owns
            # all temporal patches before the next group starts.
            action_time_ids = torch.arange(self.action_num_time_tokens).repeat(self.action_num_groups)
            action_group_ids = torch.arange(self.action_num_groups).repeat_interleave(
                self.action_num_time_tokens
            )
            self.action_group_embed = nn.Embedding(self.action_num_groups, hidden_size)
        else:
            action_time_ids = torch.arange(int(horizon))
            action_group_ids = torch.zeros(int(horizon), dtype=torch.long)
            self.action_group_embed = None
        self.register_buffer("action_time_ids", action_time_ids.long(), persistent=False)
        self.register_buffer("action_group_ids", action_group_ids.long(), persistent=False)
        if self.enable_repa and not 1 <= self.repa_layer_depth <= int(depth):
            raise ValueError(
                f"repa_layer_depth must be in [1, {int(depth)}], got {self.repa_layer_depth}"
            )
        
        # 检查intent_dim是否与hidden_size匹配
        if intent_dim != hidden_size:
            print(f"⚠️  警告: intent_dim({intent_dim}) != hidden_size({hidden_size})")
            print(f"   将使用投影层进行维度转换")
            self.use_intent_adaptor = True
        else:
            print(f"✅ intent_dim({intent_dim}) = hidden_size({hidden_size})，无需投影层")
            self.use_intent_adaptor = False

        # 时间步嵌入器（用于生成时间步特征）
        self.t_embedder = TimestepEmbedder(hidden_size, dtype=dtype)
        
        # 时间步MLP投影层：[B, hidden_size] → [B, hidden_size]
        self.time_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size)
        )
        
        # 可选本体状态投影层。B 消融路线会完全移除 DiT 主输入侧 proprio token。
        if self.use_proprio_token:
            self.proprio_proj = nn.Sequential(
                nn.Linear(proprio_dim, hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size, hidden_size)
            )
        
        self.action_proj = nn.Sequential(
            nn.Linear(output_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size)
        )
        
        # 旧版统一序列位置编码保留为兼容参数；当前DiT主干改为
        # action token 使用时间RoPE，special token 仅使用模态嵌入。
        special_tokens = 2 if self.use_proprio_token else 1
        self.x_pos_embed = nn.Parameter(torch.zeros(1, horizon + special_tokens, hidden_size))
        
        # 模态类型嵌入：A=[proprio, action, time]；B=[action, time]。
        self.modality_embed = nn.Parameter(torch.zeros(special_tokens + 1, hidden_size))
        
        # 旧版条件位置编码保留为兼容参数；当前不再对 intent/vision condition
        # 额外叠加新的位置编码，避免覆盖上游已编码的时空语义。
        self.intent_cond_pos_embed = nn.Parameter(torch.zeros(1, intent_cond_len, hidden_size))
        self.vision_cond_pos_embed = nn.Parameter(torch.zeros(1, vision_cond_len, hidden_size))
        
        # 条件适配器（仅在维度不匹配时使用）
        if self.use_intent_adaptor:
            self.intent_adaptor = nn.Linear(intent_dim, hidden_size)
        self.vision_adaptor = nn.Linear(vision_dim, hidden_size)

        # DiT块（交替Intent/Vision）
        self.blocks = nn.ModuleList([
            DexBlock(hidden_size, num_heads, block_type='intent' if i % 2 == 0 else 'vision')
            for i in range(depth)
        ])
        
        # 最终输出层
        self.final_layer = FinalLayer(hidden_size, output_dim)
        if self.enable_repa:
            self.repa_head = FinalLayer(hidden_size, output_dim)
        
        self.initialize_weights()

    def _align_condition_pos_embed(self, pos_embed: torch.Tensor, target_len: int) -> torch.Tensor:
        """将条件位置编码对齐到当前 token 长度。"""
        if pos_embed.shape[1] == target_len:
            return pos_embed
        return F.interpolate(
            pos_embed.transpose(1, 2),
            size=target_len,
            mode='linear',
            align_corners=False,
        ).transpose(1, 2)

    def initialize_weights(self):
        # 基础初始化
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # 位置编码初始化（A: horizon+2；B: horizon+1）。当前仅保留为兼容参数。
        seq_len = self.horizon + (2 if self.use_proprio_token else 1)
        x_pos_embed = get_1d_sincos_pos_embed_from_grid(
            self.hidden_size, torch.arange(seq_len))
        self.x_pos_embed.data.copy_(torch.from_numpy(x_pos_embed).float().unsqueeze(0))
        
        intent_pos_embed = get_1d_sincos_pos_embed_from_grid(
            self.hidden_size, torch.arange(self.intent_cond_len))
        self.intent_cond_pos_embed.data.copy_(torch.from_numpy(intent_pos_embed).float().unsqueeze(0))
        
        vision_pos_embed = get_1d_sincos_pos_embed_from_grid(
            self.hidden_size, torch.arange(self.vision_cond_len))
        self.vision_cond_pos_embed.data.copy_(torch.from_numpy(vision_pos_embed).float().unsqueeze(0))
        nn.init.normal_(self.modality_embed, std=0.02)
        if self.action_group_embed is not None:
            nn.init.normal_(self.action_group_embed.weight, std=0.02)

        # 时间步嵌入初始化
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
            
        # 最终层初始化：使用Xavier初始化避免梯度截断
        # 注意：过小的std（如0.02）在纯MLP FinalLayer中配合GELU会导致梯度截断
        torch.nn.init.xavier_uniform_(self.final_layer.ffn_final.fc2.weight)
        nn.init.constant_(self.final_layer.ffn_final.fc2.bias, 0)
        if self.enable_repa:
            torch.nn.init.xavier_uniform_(self.repa_head.ffn_final.fc2.weight)
            nn.init.constant_(self.repa_head.ffn_final.fc2.bias, 0)
        
        self.to(self.dtype)

    def forward(self, noisy_action, proprio, t, intent_cond, vision_cond,
                intent_mask=None, vision_mask=None, proprio_mask=None):
        """
        前向传播 - 多模态token拼接方案
        
        Args:
            noisy_action: [B, H, output_dim] 带噪声的动作
            proprio: [B, 1, proprio_dim] 本体状态（单帧）
            t: [B] 扩散时间步
            intent_cond: [B, intent_cond_len, D_intent] 意图条件
            vision_cond: [B, vision_cond_len, D_vision] 视觉条件
            intent_mask: [B, intent_cond_len] 意图掩码（可选）
            vision_mask: [B, vision_cond_len] 视觉掩码（可选）
            proprio_mask: [B, K] 本体历史 token 掩码（True 为有效）
        Returns:
            pred_action: [B, H, output_dim] 预测的干净动作
        """
        B, H, _ = noisy_action.shape
        
        # 1. 时间步嵌入与投影
        # Flow Matching: t ∈ [0,1]，乘以 1000 后传入正弦嵌入。
        t_tensor = torch.as_tensor(t, device=noisy_action.device, dtype=noisy_action.dtype)
        if t_tensor.ndim == 1:
            t_emb = self.t_embedder(t_tensor * 1000.0)
            action_t_emb = None
            global_t_emb = t_emb
        elif t_tensor.ndim == 2:
            if t_tensor.shape != (B, H):
                raise ValueError(f"per-token t must be {(B, H)}, got {tuple(t_tensor.shape)}")
            action_t_emb = self.t_embedder(t_tensor * 1000.0)
            global_t_emb = action_t_emb.mean(dim=1)
        else:
            raise ValueError(f"t must be [B] or [B,H], got {tuple(t_tensor.shape)}")
        t_token = self.time_proj(global_t_emb).unsqueeze(1)  # [B, 1, hidden_size]
        
        # 2. 噪声动作投影 [B, H, output_dim] → [B, H, hidden_size]
        action_tokens = self.action_proj(noisy_action)  # [B, H, hidden_size]
        if action_t_emb is not None:
            action_tokens = action_tokens + action_t_emb.to(dtype=action_tokens.dtype)
        if H != int(self.action_time_ids.numel()):
            raise ValueError(
                f"DexDiT received {H} action tokens, but configured topology has "
                f"{int(self.action_time_ids.numel())} tokens"
            )
        if self.action_group_embed is not None:
            group_ids = self.action_group_ids.to(device=noisy_action.device)
            action_tokens = action_tokens + self.action_group_embed(group_ids).unsqueeze(0).to(
                action_tokens.dtype
            )

        # 3. Token拼接。A=[proprio, action, time]；B=[action, time]。
        if self.use_proprio_token:
            if proprio is None:
                raise ValueError("DexDiT configured with use_proprio_token=True requires proprio input")
            proprio_token = self.proprio_proj(proprio)  # [B, K, hidden_size]
            history_len = int(proprio_token.shape[1])
            if history_len > self.x_pos_embed.shape[1]:
                raise ValueError(
                    f"proprio history length {history_len} exceeds supported "
                    f"position embeddings {self.x_pos_embed.shape[1]}"
                )
            proprio_token = proprio_token + self.x_pos_embed[:, :history_len]
            x = torch.cat([proprio_token, action_tokens, t_token], dim=1)
            action_start = history_len
            action_modality_idx = 1
            time_modality_idx = 2
            x[:, :history_len, :] = x[:, :history_len, :] + self.modality_embed[0]
        else:
            x = torch.cat([action_tokens, t_token], dim=1)
            action_start = 0
            action_modality_idx = 0
            time_modality_idx = 1

        seq_len = x.shape[1]
        action_end = action_start + H
        x[:, action_start:action_end, :] = (
            x[:, action_start:action_end, :] + self.modality_embed[action_modality_idx]
        )
        x[:, action_end:action_end + 1, :] = (
            x[:, action_end:action_end + 1, :] + self.modality_embed[time_modality_idx]
        )

        token_positions = torch.zeros(B, seq_len, device=noisy_action.device, dtype=torch.long)
        token_positions[:, action_start:action_end] = self.action_time_ids.to(
            device=noisy_action.device
        ).unsqueeze(0)
        rotary_mask = torch.zeros(B, seq_len, device=noisy_action.device, dtype=torch.bool)
        rotary_mask[:, action_start:action_end] = True

        self_attention_mask = None
        if self.use_proprio_token and proprio_mask is not None:
            proprio_mask = proprio_mask.to(device=noisy_action.device).bool()
            if proprio_mask.shape != (B, action_start):
                raise ValueError(
                    f"proprio_mask must be {(B, action_start)}, got {tuple(proprio_mask.shape)}"
                )
            always_valid = torch.ones(
                B,
                H + 1,
                device=noisy_action.device,
                dtype=torch.bool,
            )
            self_attention_mask = torch.cat([proprio_mask, always_valid], dim=1)
        
        # 7. 条件适配（intent仅在维度不匹配时投影）
        if self.use_intent_adaptor:
            intent_c = self.intent_adaptor(intent_cond)  # [B, intent_cond_len, hidden_size]
        else:
            intent_c = intent_cond  # [B, intent_cond_len, hidden_size] 直接使用，无需投影
        vision_c = self.vision_adaptor(vision_cond)  # [B, vision_cond_len, hidden_size]
        
        # 8. 通过DiT块（交替Intent/Vision）。
        # 条件序列不再额外叠加 cross-attn 位置偏置或新的 absolute PE。
        repa_hidden = None
        for i, block in enumerate(self.blocks):
            if block.block_type == 'intent':
                x = block(
                    x, intent_c, intent_mask,
                    token_positions=token_positions,
                    rotary_mask=rotary_mask,
                    self_attention_mask=self_attention_mask,
                )
            else:
                x = block(
                    x, vision_c, vision_mask,
                    token_positions=token_positions,
                    rotary_mask=rotary_mask,
                    self_attention_mask=self_attention_mask,
                )
            if self.enable_repa and (i + 1) == self.repa_layer_depth:
                repa_hidden = x[:, action_start:action_end, :]
        
        # 9. 最终输出
        x = self.final_layer(x)
        
        # 10. 只保留动作部分
        pred_action = x[:, action_start:action_end, :]  # [B, H, output_dim]

        if self.enable_repa:
            if repa_hidden is None:
                raise RuntimeError("REPA hidden state was not captured at repa_layer_depth")
            pred_repa = self.repa_head(repa_hidden)
            return pred_action, pred_repa
        return pred_action
