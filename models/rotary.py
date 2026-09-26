import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.vision_transformer import Mlp, use_fused_attn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of features for RoPE."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1)
    return rotated.flatten(start_dim=-2)


def apply_rotary_embedding(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rotary_mask: torch.Tensor | None = None,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q/k using per-token integer positions."""
    head_dim = q.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")

    positions = positions.long()
    device = q.device
    rope_dtype = torch.float32

    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=rope_dtype) / head_dim)
    )
    freqs = positions.to(device=device, dtype=rope_dtype).unsqueeze(-1) * inv_freq
    cos = torch.repeat_interleave(freqs.cos(), 2, dim=-1)
    sin = torch.repeat_interleave(freqs.sin(), 2, dim=-1)

    cos = cos.unsqueeze(1).to(dtype=q.dtype)
    sin = sin.unsqueeze(1).to(dtype=q.dtype)

    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin

    if rotary_mask is not None:
        mask = rotary_mask.unsqueeze(1).unsqueeze(-1).to(dtype=q.dtype)
        q_rot = q_rot * mask + q * (1.0 - mask)
        k_rot = k_rot * mask + k * (1.0 - mask)

    return q_rot, k_rot


class RotarySelfAttention(nn.Module):
    """Self-attention with optional temporal RoPE on Q/K."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()
        self.rope_base = rope_base

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _prepare_attn_mask(
        self,
        attention_mask: torch.Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None

        mask = attention_mask.to(device=device)
        if mask.dim() == 2:
            if mask.shape == (batch_size, seq_len):
                return mask[:, None, None, :].bool()
            if mask.shape == (seq_len, seq_len):
                return mask[None, None, :, :].bool()
        if mask.dim() == 3 and mask.shape[0] == batch_size:
            return mask[:, None, :, :].bool()
        if mask.dim() == 4:
            return mask.bool()
        raise ValueError(f"Unsupported attention mask shape: {tuple(attention_mask.shape)}")

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        rotary_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if token_positions is not None:
            q, k = apply_rotary_embedding(
                q=q,
                k=k,
                positions=token_positions,
                rotary_mask=rotary_mask,
                base=self.rope_base,
            )

        attn_mask = self._prepare_attn_mask(attention_mask, batch_size, seq_len, x.device)
        if self.fused_attn:
            out = F.scaled_dot_product_attention(
                query=q,
                key=k,
                value=v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if attn_mask is not None:
                attn = attn.masked_fill_(attn_mask.logical_not(), float("-inf"))
            attn = attn.softmax(dim=-1)
            if self.attn_drop.p > 0:
                attn = self.attn_drop(attn)
            out = attn @ v

        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, dim)
        out = self.proj(out)
        if self.proj_drop.p > 0:
            out = self.proj_drop(out)
        return out


class RotaryTransformerEncoderLayer(nn.Module):
    """Transformer encoder layer with RoPE-enabled self-attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        rope_base: float = 10000.0,
        qkv_bias: bool = True,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(embed_dim)
        self.attn = RotarySelfAttention(
            dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=dropout,
            proj_drop=dropout,
            norm_layer=norm_layer,
            rope_base=rope_base,
        )
        self.norm2 = norm_layer(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = Mlp(
            in_features=embed_dim,
            hidden_features=hidden_dim,
            act_layer=nn.GELU,
            drop=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        rotary_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            token_positions=token_positions,
            rotary_mask=rotary_mask,
            attention_mask=attention_mask,
        )
        x = x + self.ffn(self.norm2(x))
        return x
