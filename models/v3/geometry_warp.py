"""Fixed, information-preserving nonlinear coordinates for normalized latents.

Rows are tokens: r=xQ, r'=[u,v+alpha*tanh(u W^T)], y=r'Q^T.
The shear has determinant one. The subsequent moment-matching affine map
is invertible but is NOT in general volume preserving.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import torch
from torch import nn


class NonlinearGeometryWarp(nn.Module):
    def __init__(self, payload: Mapping):
        super().__init__()
        if payload.get('format') != 'dex_v3_nonlinear_geometry_warp_v1':
            raise ValueError('Unsupported nonlinear geometry warp artifact')
        for name in ('q', 'w', 'alpha', 'source_mean', 'shear_mean', 'affine', 'affine_inverse'):
            value = torch.as_tensor(payload[name], dtype=torch.float32)
            if not torch.isfinite(value).all():
                raise ValueError(f'Non-finite warp buffer: {name}')
            self.register_buffer(name, value.clone())
        d = self.q.shape[0]
        if d % 2 or self.q.shape != (d, d) or self.w.shape != (d // 2, d // 2):
            raise ValueError('Warp requires even latent dimension and square Q/W')
        if any(getattr(self, name).shape != (d, d) for name in ('affine', 'affine_inverse')):
            raise ValueError('Invalid warp affine shape')
        if any(getattr(self, name).shape != (d,) for name in ('source_mean', 'shear_mean')):
            raise ValueError('Invalid warp mean shape')
        eye = torch.eye(d)
        if not torch.allclose(self.q.T @ self.q, eye, atol=2e-5, rtol=2e-5):
            raise ValueError('Warp Q is not orthogonal')
        if not torch.allclose(self.affine @ self.affine_inverse, eye, atol=2e-4, rtol=2e-4):
            raise ValueError('Warp affine inverse is inconsistent')
        self.metadata = dict(payload.get('metadata', {}))
        self.requires_grad_(False)

    @classmethod
    def from_file(cls, path: str | Path, *, expected_sha256: str):
        from .latent_codec import file_sha256
        if not expected_sha256 or file_sha256(path) != expected_sha256:
            raise ValueError('Geometry warp artifact SHA256 mismatch')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload.get('format') == 'dex_v3_nonlinear_twist_v1':
            from .nonlinear_twist import NonlinearTwist
            return NonlinearTwist.from_payload(payload)
        if payload.get('format') == 'dex_v3_linear_geometry_v1':
            from .linear_geometry import LinearGeometryTransform
            return LinearGeometryTransform(payload)
        return cls(payload)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Explicit FP32 under AMP is essential: BF16 rotations can make a
        # mathematically invertible coupling numerically lose information.
        with torch.autocast(device_type=x.device.type, enabled=False):
            r = x.float() @ self.q
            u, v = r.chunk(2, dim=-1)
            y = torch.cat((u, v + self.alpha * torch.tanh(u @ self.w.T)), dim=-1) @ self.q.T
            return (y - self.shear_mean) @ self.affine + self.source_mean

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=y.device.type, enabled=False):
            r = ((y.float() - self.source_mean) @ self.affine_inverse + self.shear_mean) @ self.q
            u, v = r.chunk(2, dim=-1)
            return torch.cat((u, v - self.alpha * torch.tanh(u @ self.w.T)), dim=-1) @ self.q.T


def random_coordinates(dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Use an isolated CPU generator; never perturb generator initialization RNG."""
    if dim <= 0 or dim % 2:
        raise ValueError('Warp requires a positive even dimension')
    rng = torch.Generator(device='cpu').manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=rng, dtype=torch.float64))
    q = q * torch.where(r.diag() >= 0, 1.0, -1.0)
    w = torch.randn(dim // 2, dim // 2, generator=rng, dtype=torch.float64)
    w /= torch.linalg.svdvals(w)[0]
    return q, w


def shear(x: torch.Tensor, q: torch.Tensor, w: torch.Tensor, alpha: float) -> torch.Tensor:
    u, v = (x @ q).chunk(2, dim=-1)
    return torch.cat((u, v + alpha * torch.tanh(u @ w.T)), dim=-1) @ q.T


def moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = x.mean(0)
    z = x - mean
    return mean, z.T @ z / len(x)


def covariance_root(c: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    eig, vec = torch.linalg.eigh(c)
    eig = eig.clamp_min(eps * eig.mean().clamp_min(torch.finfo(eig.dtype).eps))
    return (vec * eig.sqrt()) @ vec.T, (vec * eig.rsqrt()) @ vec.T


def fit_payload(x: torch.Tensor, q: torch.Tensor, w: torch.Tensor, alpha: float,
                *, eps: float = 1e-6, metadata: dict | None = None) -> dict:
    x = x.double()
    q, w = q.to(x), w.to(x)
    mu0, c0 = moments(x)
    y = shear(x, q, w, alpha)
    mua, ca = moments(y)
    s0, i0 = covariance_root(c0, eps)
    sa, ia = covariance_root(ca, eps)
    # Row-vector order matters: Ca^-1/2 C0^1/2.
    affine = ia @ s0
    inverse = i0 @ sa
    if alpha == 0:
        affine = inverse = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
        mua = mu0
    return dict(format='dex_v3_nonlinear_geometry_warp_v1', q=q.cpu(), w=w.cpu(),
                alpha=torch.tensor(alpha), source_mean=mu0.cpu(), shear_mean=mua.cpu(),
                affine=affine.cpu(), affine_inverse=inverse.cpu(), metadata=metadata or {})


def nearest_neighbors(x: torch.Tensor, k: int, chunk: int = 256) -> torch.Tensor:
    # Exact search; exclude self explicitly. Float64 distances avoid cancellation
    # on neighboring windows. No FAISS approximation or CUDA TF32.
    x = x.double()
    norms = x.square().sum(-1)
    result = []
    for start in range(0, len(x), chunk):
        z = x[start:start + chunk]
        dist = (z.square().sum(-1, keepdim=True) + norms[None] - 2 * z @ x.T).clamp_min(0)
        ids = torch.arange(len(z), device=x.device)
        dist[ids, start + ids] = torch.inf
        result.append(dist.topk(k, largest=False, sorted=False).indices)
    return torch.cat(result)


def neighbor_retention(reference: torch.Tensor, other: torch.Tensor) -> float:
    return float((reference[:, :, None] == other[:, None, :]).any(-1).double().mean())
