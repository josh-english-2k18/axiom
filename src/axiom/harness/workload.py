"""Miniature frontier training workload: GPT-style Transformer + optional custom Triton kernel.

Supports L0 (single op), L1 (custom kernel), L2 (single block), L3 (training step),
and L4 (2-GPU DDP segment) over identical model code and deterministic synthetic batches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    mlp_mult: int = 4
    max_seq_len: int = 512


MICRO_CONFIG = ModelConfig(vocab_size=512, n_layers=4, d_model=256, n_heads=4)
SMALL_CONFIG = ModelConfig(vocab_size=2048, n_layers=12, d_model=512, n_heads=8)


class FaultHookProtocol(Protocol):
    """Minimal structural hook protocol decoupled from axiom.faults."""

    @property
    def force_fp16_accum(self) -> bool: ...

    @property
    def triton_tile_bug(self) -> bool: ...

    @property
    def softmax_scale_exponent(self) -> float: ...

    @property
    def causal_mask_offset(self) -> int: ...

    @property
    def backward_only_bug(self) -> bool: ...

    @property
    def silent_grad_corrupt_rate(self) -> float: ...

    @property
    def inductor_only_bug(self) -> bool: ...

    @property
    def async_race_prob(self) -> float: ...

    @property
    def benign_precision_mode(self) -> bool: ...


@dataclass(frozen=True)
class CleanHooks:
    """Default zero-fault hook implementation."""

    force_fp16_accum: bool = False
    triton_tile_bug: bool = False
    softmax_scale_exponent: float = 0.5
    causal_mask_offset: int = 0
    backward_only_bug: bool = False
    silent_grad_corrupt_rate: float = 0.0
    inductor_only_bug: bool = False
    async_race_prob: float = 0.0
    benign_precision_mode: bool = False


CLEAN_HOOKS = CleanHooks()


# ---------------------------------------------------------------------------
# Custom Triton RMSNorm kernel (L1 target on CUDA, faithful PyTorch fallback)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _triton_rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_row,
        N_COLS,
        SEQ_LEN,
        EPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        DROP_TAIL_MASK: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS
        row_start = row_idx * stride_row
        x = tl.load(X_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N_COLS
        rstd = tl.rsqrt(mean_sq + EPS)
        y = x * rstd * w
        if DROP_TAIL_MASK:
            # Simulates an unaligned tile boundary defect on tail rows when seq_len % 16 != 0
            # or tail columns when N_COLS % 16 != 0.
            seq_pos = row_idx % SEQ_LEN
            seq_rem = SEQ_LEN % 16
            col_rem = N_COLS % 16
            bad_row = (seq_rem > 0) & (seq_pos >= (SEQ_LEN - seq_rem))
            bad_col = (col_rem > 0) & (cols >= (N_COLS - col_rem))
            bad = (bad_row | bad_col) & mask
            y = tl.where(bad, y * 1.35 + 0.15, y)
        tl.store(Y_ptr + row_start + cols, y.to(X_ptr.dtype.element_ty), mask=mask)


class _FaultableLinearFn(torch.autograd.Function):
    """Linear projection supporting an exact-forward, corrupted-backward defect (F08)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, bad_bwd: bool):
        ctx.save_for_backward(x, weight, bias)
        ctx.bad_bwd = bad_bwd
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        grad_x = grad_out @ weight
        grad_w = grad_out.reshape(-1, grad_out.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        if ctx.bad_bwd:
            # Forward is 100% bitwise exact; backward silently scales & drops a channel slice
            grad_w = grad_w.clone()
            grad_w[: max(1, grad_w.shape[0] // 8)] *= -0.5
        grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0) if bias is not None else None
        return grad_x, grad_w, grad_b, None


def rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Reference RMSNorm preserving FP64 when inputs are FP64, else FP32 accumulation."""
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_acc = x.to(acc_dtype)
    var = x_acc.pow(2).mean(dim=-1, keepdim=True)
    y = x_acc * torch.rsqrt(var + eps)
    return (y * weight.to(acc_dtype)).to(x.dtype)


def custom_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    hooks: FaultHookProtocol = CLEAN_HOOKS,
) -> torch.Tensor:
    """L1 custom kernel: real Triton kernel on CUDA when available, matching fallback otherwise."""
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x_2d = x.reshape(-1, n_cols).contiguous()

    # Use real Triton kernel on CUDA tensors when not requiring autograd or for forward check
    if HAS_TRITON and x.is_cuda and not x.requires_grad and not weight.requires_grad:
        y = torch.empty_like(x_2d)
        block_size = triton.next_power_of_2(n_cols)
        drop_tail = bool(hooks.triton_tile_bug and (n_cols % 16 != 0 or orig_shape[-2] % 16 != 0))
        _triton_rmsnorm_fwd_kernel[(x_2d.shape[0],)](
            x_2d,
            weight.contiguous(),
            y,
            x_2d.stride(0),
            n_cols,
            orig_shape[-2],
            EPS=eps,
            BLOCK_SIZE=block_size,
            DROP_TAIL_MASK=drop_tail,
        )
        return y.reshape(orig_shape)

    # Differentiable or non-CUDA path
    if hooks.force_fp16_accum and x.device.type != "cpu":
        x_acc = x.to(torch.float16)
        var = x_acc.pow(2).mean(dim=-1, keepdim=True)
        y = (x_acc * torch.rsqrt(var + eps)).to(x.dtype) * weight
    else:
        y = rmsnorm_reference(x, weight, eps=eps)

    if hooks.triton_tile_bug and (orig_shape[-2] % 16 != 0 or n_cols % 16 != 0):
        # Unaligned sequence or feature dimension triggers tail-tile corruption
        y = y.clone()
        tail = max(1, orig_shape[-2] % 16)
        y[..., -tail:, :] = y[..., -tail:, :] * 1.35 + 0.15
    return y


class AxiomRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor, hooks: FaultHookProtocol = CLEAN_HOOKS) -> torch.Tensor:
        return custom_rmsnorm(x, self.weight, eps=self.eps, hooks=hooks)


class AxiomAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        hooks: FaultHookProtocol = CLEAN_HOOKS,
        *,
        is_compiled: bool = False,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / (self.head_dim ** hooks.softmax_scale_exponent)
        if hooks.force_fp16_accum:
            # Forced FP16 accumulation inside logit matmul + softmax
            scores = torch.matmul(q.to(torch.float16), k.transpose(-2, -1).to(torch.float16)) * scale
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Causal mask: diagonal=1 is strictly causal; offset > 0 leaks future tokens (F07)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1 + hooks.causal_mask_offset,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        if hooks.force_fp16_accum:
            attn = F.softmax(scores, dim=-1).to(x.dtype)
            out = torch.matmul(attn.to(torch.float16), v.to(torch.float16)).to(x.dtype)
        else:
            attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
            out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        if hooks.backward_only_bug:
            out = _FaultableLinearFn.apply(out, self.proj.weight, self.proj.bias, True)
        else:
            out = self.proj(out)

        if hooks.inductor_only_bug and is_compiled:
            out = out + 0.08 * torch.sin(out)
        return out


class AxiomBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = AxiomRMSNorm(cfg.d_model)
        self.attn = AxiomAttention(cfg)
        self.norm2 = AxiomRMSNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_model * cfg.mlp_mult, bias=False)
        self.fc2 = nn.Linear(cfg.d_model * cfg.mlp_mult, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        hooks: FaultHookProtocol = CLEAN_HOOKS,
        *,
        is_compiled: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x, hooks=hooks), hooks=hooks, is_compiled=is_compiled)
        h = self.norm2(x, hooks=hooks)
        mlp = self.fc2(F.gelu(self.fc1(h)))
        return x + mlp


class AxiomGPT(nn.Module):
    """Miniature decoder-only Transformer subject for L2-L4 validation."""

    def __init__(self, cfg: ModelConfig = MICRO_CONFIG) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([AxiomBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = AxiomRMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        hooks: FaultHookProtocol = CLEAN_HOOKS,
        *,
        is_compiled: bool = False,
    ) -> torch.Tensor:
        _B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x, hooks=hooks, is_compiled=is_compiled)
        x = self.norm_f(x, hooks=hooks)
        return self.lm_head(x)


def make_synthetic_batch(
    *,
    seed: int,
    batch_size: int = 4,
    seq_len: int = 128,
    vocab_size: int = 512,
    device: torch.device | str = "cpu",
    structured: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic synthetic token batch (inputs, next-token targets).

    When `structured=True`, generates a learnable modular-progression sequence so
    short 15-step training segments (e.g. A23) exhibit clear healthy loss reduction.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if structured:
        # Learnable periodic/offset motif mixed with small vocab subset (32 active tokens)
        active_v = min(32, vocab_size)
        starts = torch.randint(0, active_v, (batch_size, 1), generator=gen, dtype=torch.long)
        steps = torch.arange(0, seq_len + 1, dtype=torch.long).unsqueeze(0)
        tokens = (starts + steps * 3) % active_v
    else:
        tokens = torch.randint(
            0, vocab_size, (batch_size, seq_len + 1), generator=gen, dtype=torch.long
        )
    x = tokens[:, :-1].to(device)
    y = tokens[:, 1:].to(device)
    return x, y


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def theoretical_softmax_scale(head_dim: int) -> float:
    return 1.0 / math.sqrt(head_dim)
