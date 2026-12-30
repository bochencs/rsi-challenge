"""Conventional eager PyTorch baseline; no compilation or work at import."""

import torch


def rmsnorm_residual(x, residual, weight, eps):
    s = x.float() + residual.float()
    r = torch.rsqrt((s * s).mean(dim=-1, keepdim=True) + eps)
    y = (s * r * weight.float()).to(x.dtype)
    sum_out = s.to(x.dtype)
    return y, sum_out


def swiglu_backward(a, b, dy):
    af = a.float()
    bf = b.float()
    gf = dy.float()
    sig = torch.sigmoid(af)
    silu = af * sig
    y = (silu * bf).to(a.dtype)
    da = (gf * bf * sig * (1.0 + af * (1.0 - sig))).to(a.dtype)
    db = (gf * silu).to(a.dtype)
    return y, da, db


def cross_entropy_backward(logits, targets):
    z = logits.float()
    rows = torch.arange(z.shape[0], device=z.device)
    logp = z - torch.logsumexp(z, dim=-1, keepdim=True)
    losses = -logp[rows, targets]
    grad = torch.softmax(z, dim=-1)
    grad[rows, targets] -= 1.0
    return losses, grad.to(logits.dtype)
