# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QTIP decode kernels against a plain PyTorch decoder of the same bitstreams."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils import qtip_utils
from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("QTIP kernels require CUDA.", allow_module_level=True)


def _reference_dequantize(words, codebook, m, k):
    bits = words.shape[1] // 16
    w = words.view(torch.int16).long() & 0xFFFF
    window = (w << 16) | w.roll(-1, dims=1)
    pos = torch.arange(128, device=words.device) * 2 * bits
    state = (window[:, pos // 16] >> (16 - pos % 16)) & 0xFFFF
    h = state * (state + 1)
    vals = codebook[(h >> 6) & 511].float()
    vals[..., 0] *= 1 - 2 * ((h >> 15) & 1)
    t = torch.arange(128, device=words.device)
    row = (t % 2) * 8 + t // 16
    col = (t // 2 % 2) * 8 + (t // 4 % 4) * 2
    tiles = torch.empty(words.shape[0], 16, 16, device=words.device)
    tiles[:, row, col] = vals[..., 0]
    tiles[:, row, col + 1] = vals[..., 1]
    return tiles.view(m // 16, k // 16, 16, 16).transpose(1, 2).reshape(m, k)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("m,k", [(1024, 4096), (4096, 14336)])
def test_qtip_kernels(bits, m, k):
    torch.manual_seed(0)
    words = (
        torch.randint(
            -(2**15), 2**15, (m // 16 * (k // 16), 16 * bits), dtype=torch.int16
        )
        .cuda()
        .view(torch.uint16)
    )
    codebook = torch.randn(512, 2, dtype=torch.float16, device="cuda")
    ref = _reference_dequantize(words, codebook, m, k)

    w = qtip_utils.dequantize(words, codebook, m, k)
    torch.testing.assert_close(w.float(), ref, rtol=0, atol=0)

    for tokens in (1, 3):
        x = torch.randn(tokens, k, dtype=torch.float16, device="cuda")
        y = qtip_utils.gemm(x, words, codebook, m)
        torch.testing.assert_close(y, x.float() @ ref.T, rtol=1e-3, atol=1e-2)
