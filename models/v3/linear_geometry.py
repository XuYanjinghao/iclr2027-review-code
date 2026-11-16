"""Fixed orthogonal or energy-matched SPD coordinates for Stage-2 latents."""
from collections.abc import Mapping
import torch
from torch import nn


class LinearGeometryTransform(nn.Module):
    def __init__(self, payload: Mapping):
        super().__init__()
        if payload.get('format') != 'dex_v3_linear_geometry_v1':
            raise ValueError('Unsupported linear geometry artifact')
        for name in ('q', 'matrix', 'matrix_inverse'):
            value = torch.as_tensor(payload[name], dtype=torch.float32)
            if value.ndim != 2 or value.shape[0] != value.shape[1] or not torch.isfinite(value).all():
                raise ValueError(f'Invalid linear geometry buffer {name}')
            self.register_buffer(name, value.clone())
        d = self.q.shape[0]
        if self.matrix.shape != (d,d) or self.matrix_inverse.shape != (d,d):
            raise ValueError('Linear geometry dimension mismatch')
        eye = torch.eye(d)
        if not torch.allclose(self.q.T @ self.q, eye, atol=2e-5, rtol=2e-5):
            raise ValueError('Linear geometry Q is not orthogonal')
        if not torch.allclose(self.matrix @ self.matrix_inverse, eye, atol=2e-5, rtol=2e-5):
            raise ValueError('Linear geometry inverse mismatch')
        self.metadata = dict(payload.get('metadata', {}))
        self.requires_grad_(False)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return x.float() @ self.matrix

    def inverse(self, y):
        with torch.autocast(device_type=y.device.type, enabled=False):
            return y.float() @ self.matrix_inverse


def make_linear_payload(dim, seed, kind, fit_tokens=None, kappa=8., metadata=None):
    if kind not in ('orthogonal', 'anisotropic') or dim < 2 or kappa < 1:
        raise ValueError('Invalid linear geometry specification')
    rng = torch.Generator(device='cpu').manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=rng, dtype=torch.float64))
    q *= torch.where(r.diag() >= 0, 1., -1.)
    c = 1.
    if kind == 'orthogonal':
        matrix, inverse = q, q.T
        condition = 1.
    else:
        if fit_tokens is None or fit_tokens.shape[-1] != dim:
            raise ValueError('Energy matching requires training fit tokens')
        scale = kappa ** torch.linspace(-.5, .5, dim, dtype=torch.float64)
        unscaled = (q * scale) @ q.T
        x = fit_tokens.detach().cpu().double().reshape(-1, dim)
        c = float((x.square().sum() / (x @ unscaled).square().sum()).sqrt())
        if not 0 < c < float('inf'):
            raise ValueError('Invalid fitted energy scale')
        matrix = c * unscaled
        inverse = ((q * scale.reciprocal()) @ q.T) / c
        condition = float(kappa)
    bound = dict(metadata or {})
    bound.update(kind=kind, matrix_seed=seed, kappa=condition, energy_scale=c,
                 formula='rows: y=xM; anisotropic M=c Q diag(kappa**linspace(-.5,.5,d)) Q.T',
                 full_covariance_matching=False, coordinate_precision='float32')
    return dict(format='dex_v3_linear_geometry_v1', q=q, matrix=matrix,
                matrix_inverse=inverse, metadata=bound)


def projected_valid_residual(error, validity, transform):
    """Project errors onto source-valid action channels in the new coordinates.

    Dense rotations invalidate channel-wise masks in target coordinates. Apply
    M diag(valid) M^-1 as a subspace projection instead (row-vector convention
    implemented by inverse -> source mask -> forward). This preserves the
    original valid-channel loss normalization. For orthogonal M the squared
    norm equals the original source-masked error norm.
    """
    source_error = transform.inverse(error)
    return transform(source_error * validity.to(source_error.dtype))
