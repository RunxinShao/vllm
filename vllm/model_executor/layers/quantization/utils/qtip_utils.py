# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels for QTIP HYB weights (L=16, V=2, 9-bit codebook, 16x16 tiles).

A tile's 256 weights are stored as a cyclic bitstream of 256*K bits. Weight pair
``t`` is decoded from the 16-bit window starting at bit ``2*K*t``: the window is
hashed, 9 hash bits index the 512x2 codebook and one bit flips the sign of the
first value. Pair ``t`` sits in tile row ``8*(t%2) + t//16`` and columns
``c, c+1`` with ``c = 8*(t//2%2) + 2*(t//4%4)`` (an m16n8k16 MMA A-fragment).
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

# Above this many tokens, decoding the weight once and using cuBLAS is faster.
FUSED_MAX_TOKENS = 4


def repack_trellis(trellis: torch.Tensor, m: int, k: int, bits: int) -> torch.Tensor:
    """Convert the published layout (pairs of tiles interleaved byte-wise for the
    reference CUDA kernel) to one contiguous MSB-first bitstream per tile."""
    b = trellis.view(torch.uint8).view(m // 32, k // 32, 32, 2, 2, bits)
    b = b.permute(0, 4, 1, 3, 2, 5).flip(-1).reshape(m // 16, k // 16, 16 * bits, 2)
    return b.flip(-1).contiguous().view(torch.uint16).view(-1, 16 * bits)


@triton.jit
def _windows(BITS: tl.constexpr):
    """For each state [d, r, p] = ``16r + 2p + d`` of a tile (tile row ``8d + r``):
    its first 16-bit word, the next word (cyclic), and the right shift that
    extracts its 16-bit window from ``first << 16 | next``."""
    d = tl.arange(0, 2)[:, None, None]
    r = tl.arange(0, 8)[None, :, None]
    p = tl.arange(0, 8)[None, None, :]
    pos = (r * 16 + p * 2) * (2 * BITS)
    if BITS == 3:
        # The window of state t + 1 can reach a third word: read it separately.
        pos = pos + 2 * BITS * d
        shift = 16 - pos % 16
    else:
        # Both windows lie in the 32 bits read for state t.
        shift = 16 - pos % 16 - 2 * BITS * d
    return pos // 16, (pos // 16 + 1) % (16 * BITS), shift.to(tl.uint32)


@triton.jit
def _decode(tile_ptr, first, nxt, shift, codebook):
    """Decodes the tiles starting at ``tile_ptr`` ([..., 1, 1, 1]) into fp16
    ``v0, v1`` of shape [..., 2, 8, 8] (see ``_windows``). ``codebook`` holds the
    512 entries as int32 (two fp16)."""
    hi = tl.load(tile_ptr + first).to(tl.uint32)
    lo = tl.load(tile_ptr + nxt).to(tl.uint32)
    state = ((hi << 16) | lo) >> shift & 0xFFFF
    h = state * (state + 1)
    idx = ((h >> 6) & 511).to(tl.int32)
    entry = tl.gather(codebook, tl.reshape(idx, [idx.numel]), 0)
    entry = tl.reshape(entry, idx.shape).to(tl.uint32, bitcast=True)
    v0 = ((entry ^ ((h >> 15) & 1) << 15) & 0xFFFF).to(tl.uint16)
    v1 = (entry >> 16).to(tl.uint16)
    return v0.to(tl.float16, bitcast=True), v1.to(tl.float16, bitcast=True)


@triton.jit
def _pair_column(p):
    return (p % 2) * 8 + p // 2 * 2


@triton.jit
def _dequantize_kernel(
    words_ptr, codebook_ptr, out_ptr, k, BITS: tl.constexpr, TJ: tl.constexpr
):
    ti = tl.program_id(0)
    tj = tl.program_id(1) * TJ + tl.arange(0, TJ)[:, None, None, None]
    first, nxt, shift = _windows(BITS)
    tile_ptr = words_ptr + ((ti * (k // 16) + tj) * (16 * BITS)).to(tl.int64)
    codebook = tl.load(codebook_ptr + tl.arange(0, 512))
    v0, v1 = _decode(tile_ptr, first, nxt, shift, codebook)
    d = tl.arange(0, 2)[:, None, None]
    r = tl.arange(0, 8)[None, :, None]
    p = tl.arange(0, 8)[None, None, :]
    row = (ti * 16 + 8 * d + r).to(tl.int64)
    out = out_ptr + row * k + tj * 16 + _pair_column(p)
    tl.store(out, v0)
    tl.store(out + 1, v1)


@triton.jit
def _gemv_kernel(
    x_ptr,
    words_ptr,
    codebook_ptr,
    y_ptr,
    m,
    k,
    tiles_per_split,
    BITS: tl.constexpr,
    RT: tl.constexpr,
    TJ: tl.constexpr,
):
    """``y[t] += x[t] @ Ŵᵀ`` over a block of RT tile rows and a range of tiles of
    the input dimension, for token ``t = program_id(2)``. Products stay in
    per-thread partial sums until the end; the decoded weights are not shared
    across tokens (a token dimension makes Triton pick a much slower layout)."""
    token = tl.program_id(2).to(tl.int64)
    row_tile = tl.program_id(0) * RT + tl.arange(0, RT)[:, None, None, None, None]
    j_start = tl.program_id(1) * tiles_per_split
    tj = tl.arange(0, TJ)[None, :, None, None, None]
    p = tl.arange(0, 8)[None, None, None, None, :]
    x_ptrs = x_ptr + token * k + tj * 16 + _pair_column(p)
    first, nxt, shift = _windows(BITS)
    codebook = tl.load(codebook_ptr + tl.arange(0, 512))
    acc = tl.zeros([RT, TJ, 2, 8, 8], dtype=tl.float32)
    for j0 in range(j_start, j_start + tiles_per_split, TJ):
        tile = (row_tile * (k // 16) + j0 + tj) * (16 * BITS)
        v0, v1 = _decode(words_ptr + tile.to(tl.int64), first, nxt, shift, codebook)
        xa = tl.load(x_ptrs + j0 * 16).to(tl.float32)
        xb = tl.load(x_ptrs + j0 * 16 + 1).to(tl.float32)
        acc += v0.to(tl.float32) * xa + v1.to(tl.float32) * xb
    out = tl.reshape(tl.sum(tl.sum(acc, axis=4), axis=1), [RT * 16])
    rows = tl.program_id(0) * RT * 16 + tl.arange(0, RT * 16)
    tl.atomic_add(y_ptr + token * m + rows, out, sem="relaxed")


def dequantize(words: torch.Tensor, codebook: torch.Tensor, m: int, k: int):
    """Decoded fp16 weight [m, k]. ``codebook`` is the fp16 [512, 2] table."""
    out = torch.empty(m, k, dtype=torch.float16, device=words.device)
    _dequantize_kernel[(m // 16, k // 64)](
        words, codebook.view(torch.int32), out, k, BITS=words.shape[1] // 16, TJ=4
    )
    return out


def gemm(x: torch.Tensor, words: torch.Tensor, codebook: torch.Tensor, m: int):
    """fp32 ``x @ Ŵᵀ`` for up to FUSED_MAX_TOKENS fp16 rows, decoding on the fly."""
    M, k = x.shape
    rt = 2 if m >= 8192 or m % 64 else 4
    tj = 8
    steps = k // 16 // tj
    row_blocks = m // 16 // rt
    splits = max(1, min(steps, 4 * num_compute_units(x.device.index) // row_blocks))
    while steps % splits:
        splits -= 1
    y = torch.zeros(M, m, dtype=torch.float32, device=x.device)
    _gemv_kernel[(row_blocks, splits, M)](
        x,
        words,
        codebook.view(torch.int32),
        y,
        m,
        k,
        steps // splits * tj,
        BITS=words.shape[1] // 16,
        RT=rt,
        TJ=tj,
    )
    return y
