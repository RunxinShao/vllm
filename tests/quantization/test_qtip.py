# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of QTIP config parsing and a published QTIP checkpoint.

Run `pytest tests/quantization/test_qtip.py`.
"""

import pytest

from tests.quantization.utils import is_quant_method_supported
from vllm.model_executor.layers.quantization.qtip import QTIPConfig

MODEL = "relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit"


@pytest.mark.parametrize(
    "override",
    [{"K": 5}, {"td_x": 8}, {"split_for_tp": True}, {"skip_list": ["0_v"]}],
)
def test_qtip_config_rejects_unsupported(override):
    """Checkpoints the kernels cannot run must fail at config parsing, not with
    a weight-loading error."""
    config = {"K": 2, "L": 16, "V": 2, "tlut_bits": 9, **override}
    with pytest.raises(ValueError):
        QTIPConfig.from_config(config)


@pytest.mark.skipif(
    not is_quant_method_supported("qtip"),
    reason="QTIP is not supported on this GPU type.",
)
def test_qtip_generation(vllm_runner):
    """A single request uses the fused GEMV path, a batch of 16 the dequantize
    path."""
    prompt = "The capital of France is"
    with vllm_runner(MODEL, max_model_len=1024) as llm:
        outputs = llm.generate_greedy([prompt], max_tokens=16)
        outputs += llm.generate_greedy([prompt] * 16, max_tokens=16)
    assert all("Paris" in text for _, text in outputs)
