"""Fixed norm- and Gaussian-preserving conditional rotations for latent targets."""
import math
import torch
from torch import nn


class NonlinearTwist(nn.Module):
    """Conjugate each coupling by a permutation, so alpha=0 is identity.

    For each layer P: P^-1 twist(P x). This distributes affected coordinates
    without introducing an extra fixed rotation/permutation in the control.
    All timesteps and samples use the same frozen buffers. Inverse traverses
    the layers in reverse order and negates the conditional angles.
    """
    def __init__(self, dim=512, depth=4, seed=20261115, alpha=math.pi/2, validity_mode="unrestricted"):
        super().__init__()
        if dim % 4 or dim <= 0 or depth < 1:
            raise ValueError('dim must be divisible by four; depth must be positive')
        if not math.isfinite(float(alpha)):
            raise ValueError('Twist angle scale must be finite')
        self.dim, self.depth, self.seed = dim, depth, int(seed)
        if validity_mode not in ('unrestricted','source_mask_preserving'):
            raise ValueError('Invalid Twist validity mode')
        self.validity_mode = validity_mode
        self.preserves_source_validity = validity_mode == 'source_mask_preserving'
        self.metadata = {}
        self.register_buffer('angle_scale', torch.tensor(float(alpha), dtype=torch.float64))
        generator = torch.Generator(device='cpu').manual_seed(seed)
        weights, permutations = [], []
        for layer in range(depth):
            weights.append(torch.randn(dim//2, dim//4, generator=generator)/math.sqrt(dim//2))
            permutations.append(torch.arange(dim) if layer == 0 else torch.randperm(dim, generator=generator))
        self.register_buffer('weights', torch.stack(weights))
        self.register_buffer('permutations', torch.stack(permutations))
        self.register_buffer('inverse_permutations', self.permutations.argsort(dim=-1))
        self.requires_grad_(False)

    @property
    def alpha(self):
        return float(self.angle_scale.item())

    @alpha.setter
    def alpha(self, value):
        if not math.isfinite(float(value)):
            raise ValueError('Twist angle scale must be finite')
        self.angle_scale.fill_(float(value))

    def artifact_payload(self, metadata=None):
        return dict(format='dex_v3_nonlinear_twist_v1', dim=self.dim, depth=self.depth,
                    seed=self.seed, alpha=self.alpha, validity_mode=self.validity_mode,
                    state_dict={key:value.detach().cpu().clone() for key,value in self.state_dict().items()},
                    metadata=dict(metadata or self.metadata))

    @classmethod
    def from_payload(cls, payload):
        if payload.get('format') != 'dex_v3_nonlinear_twist_v1':
            raise ValueError('Unsupported nonlinear twist artifact')
        transform = cls(dim=int(payload['dim']), depth=int(payload['depth']),
                        seed=int(payload['seed']), alpha=float(payload['alpha']),
                        validity_mode=payload.get('validity_mode','unrestricted'))
        transform.load_state_dict(payload['state_dict'], strict=True)
        if transform.alpha != float(payload['alpha']):
            raise ValueError('Twist alpha/state mismatch')
        if not torch.isfinite(transform.weights).all():
            raise ValueError('Non-finite twist weights')
        expected = torch.arange(transform.dim).expand(transform.depth, -1)
        if not torch.equal(transform.permutations.sort(dim=-1).values, expected):
            raise ValueError('Invalid twist permutations')
        if not torch.equal(transform.inverse_permutations, transform.permutations.argsort(dim=-1)):
            raise ValueError('Invalid inverse twist permutations')
        transform.metadata = dict(payload.get('metadata', {}))
        return transform

    def transform(self, value, *, inverse=False, feature_validity=None):
        if value.shape[-1] != self.dim:
            raise ValueError('Latent dimension mismatch')
        with torch.autocast(device_type=value.device.type, enabled=False):
            work_dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
            result = value.to(dtype=work_dtype)
            mask = None
            if feature_validity is None and self.preserves_source_validity:
                raise ValueError('Raw Twist requires source feature validity for forward and inverse')
            if feature_validity is not None:
                mask = feature_validity.to(device=value.device,dtype=torch.bool)
                if mask.ndim == result.ndim-1:
                    mask = mask.unsqueeze(-2)
                mask = torch.broadcast_to(mask,result.shape)
            layers = range(self.depth-1, -1, -1) if inverse else range(self.depth)
            for layer in layers:
                permuted = result[..., self.permutations[layer]]
                a, b = permuted.chunk(2, dim=-1)
                a_mask = b_mask = None
                if mask is not None:
                    a_mask,b_mask = mask[...,self.permutations[layer]].chunk(2,dim=-1)
                conditioning = a if a_mask is None else a.masked_fill(~a_mask,0.)
                theta = self.angle_scale.to(dtype=work_dtype) * torch.tanh(conditioning @ self.weights[layer].to(dtype=work_dtype))
                if inverse:
                    theta = -theta
                x, y = b.reshape(*b.shape[:-1], -1, 2).unbind(-1)
                cosine, sine = theta.cos(), theta.sin()
                pairs = torch.stack((cosine*x-sine*y, sine*x+cosine*y), dim=-1)
                if b_mask is not None:
                    enabled = b_mask.reshape(*b_mask.shape[:-1],-1,2).all(-1)
                    pairs = torch.where(enabled[...,None],pairs,b.reshape(*b.shape[:-1],-1,2))
                rotated = pairs.flatten(-2)
                result = torch.cat((a, rotated), dim=-1)[..., self.inverse_permutations[layer]]
            return result

    def forward(self, value, feature_validity=None):
        return self.transform(value,feature_validity=feature_validity)

    def inverse(self, value, feature_validity=None):
        return self.transform(value,inverse=True,feature_validity=feature_validity)
