# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QTIP checkpoints (https://arxiv.org/abs/2406.11235) using the HYB code.

Each quantized linear layer computes ``y = H(H(x * SU) @ Ŵᵀ) * SV`` where ``H``
is an orthonormal Hadamard transform and ``Ŵ`` is decoded from trellis
bitstreams (see ``qtip_utils``).
"""

from functools import partial
from typing import Any

import torch
from compressed_tensors.transform.utils.hadamard import (
    _fetch_hadamard_divisor,
    is_pow2,
)

from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils import qtip_utils
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

_HYB_PARAMS = {
    "L": 16,
    "V": 2,
    "tlut_bits": 9,
    "decode_mode": "quantlut_sym",
    "td_x": 16,
    "td_y": 16,
    "split_for_tp": False,
}
# Non-power-of-2 Hadamard sizes of QTIP whose matrices compressed-tensors ships
# identically (its 20x20 and 124x124 differ).
_HADAMARD_SIZES = (12, 28, 36, 52, 60, 108, 116, 140, 156, 172)


class QTIPConfig(QuantizationConfig):
    def __init__(self, bits: int) -> None:
        super().__init__()
        self.bits = bits

    def __repr__(self) -> str:
        return f"QTIPConfig(bits={self.bits})"

    def get_name(self) -> QuantizationMethods:
        return "qtip"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "QTIPConfig":
        if config.get("K") not in (2, 3, 4) or any(
            config.get(key, value) != value for key, value in _HYB_PARAMS.items()
        ):
            raise ValueError(
                f"Unsupported QTIP config {config}: only the HYB code "
                f"({_HYB_PARAMS}) with K in (2, 3, 4) is supported."
            )
        if config.get("skip_list"):
            raise ValueError(
                "QTIP checkpoints with unquantized layers "
                f"(skip_list={config['skip_list']}) are not supported."
            )
        return cls(config["K"])

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        return QTIPLinearMethod(self) if isinstance(layer, LinearBase) else None


def _load_shard(param, loaded_weight, loaded_shard_id=None, *, sizes=None):
    shard = loaded_shard_id
    if shard is None:
        shard = getattr(loaded_weight, "shard_id", 0)
    shard = {"q": 0, "k": 1, "v": 2}.get(shard, shard)
    if sizes is None:
        dst = param.data[shard]
    else:
        dst = param.data.narrow(0, sum(sizes[:shard]), sizes[shard])
    assert dst.shape == loaded_weight.shape, (dst.shape, loaded_weight.shape)
    dst.copy_(loaded_weight)


def _hadamard_factor(n: int, device: torch.device) -> torch.Tensor | None:
    """The K x K factor (scaled by 1/sqrt(K)) of QTIP's size-n Hadamard
    transform, n = K * 2^p, or None if n is a power of 2."""
    if is_pow2(n):
        return None
    k = next((k for k in _HADAMARD_SIZES if n % k == 0 and is_pow2(n // k)), None)
    if k is None:
        raise ValueError(f"QTIP: no supported Hadamard factor for dimension {n}.")
    return (_fetch_hadamard_divisor(k, torch.float32, device) / k**0.5).half()


def _hadamard(x: torch.Tensor, had: torch.Tensor | None) -> torch.Tensor:
    n = x.shape[-1]
    if had is None:
        return ops.hadacore_transform(x.reshape(-1, n), inplace=False).view_as(x)
    y = ops.hadacore_transform(x.reshape(-1, n // had.shape[0]), inplace=False)
    return (had @ y.view(-1, had.shape[0], n // had.shape[0])).view_as(x)


class QTIPLinearMethod(LinearMethodBase):
    """Every logical weight of a fused layer (e.g. q, k and v) is a separate
    QTIP matrix with its own SU, SV and codebook."""

    def __init__(self, quant_config: QTIPConfig):
        self.bits = quant_config.bits

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if (
            input_size_per_partition != input_size
            or sum(output_partition_sizes) != output_size
        ):
            raise ValueError("QTIP does not support tensor parallelism.")
        k, n = input_size, len(output_partition_sizes)
        if k % 128 or any(m % 32 for m in output_partition_sizes):
            raise ValueError(
                f"Unsupported QTIP layer shape {output_partition_sizes}x{k}."
            )
        sizes = layer.qtip_out_sizes = list(output_partition_sizes)
        rows = layer.qtip_rows = [m // 16 * (k // 16) for m in sizes]

        def add(name: str, data: torch.Tensor, shard_sizes=None):
            param = torch.nn.Parameter(data, requires_grad=False)
            loader = partial(_load_shard, sizes=shard_sizes)
            set_weight_attrs(param, {"weight_loader": loader})
            layer.register_parameter(name, param)

        add("trellis", torch.empty(sum(rows), 16 * self.bits, dtype=torch.int16), rows)
        add("SU", torch.empty(n, k, dtype=torch.float32))
        add("SV", torch.empty(output_size, dtype=torch.float32), sizes)
        add("tlut", torch.empty(n, 512, 2, dtype=torch.float32))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        k, device = layer.SU.shape[1], layer.SU.device
        layer.trellis.data = torch.cat(
            [
                qtip_utils.repack_trellis(t, m, k, self.bits)
                for t, m in zip(
                    layer.trellis.split(layer.qtip_rows), layer.qtip_out_sizes
                )
            ]
        )
        # Fold the reference implementation's /32 and *32 range scaling.
        layer.SU.data /= 32
        layer.SV.data *= 32
        layer.tlut.data = layer.tlut.data.half()
        had_in = _hadamard_factor(k, device)
        layer.register_buffer(
            "had_in", None if had_in is None else had_in.T, persistent=False
        )
        for s, m in enumerate(layer.qtip_out_sizes):
            layer.register_buffer(
                f"had_out{s}", _hadamard_factor(m, device), persistent=False
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        h = _hadamard((x2 * layer.SU[:, None]).half(), layer.had_in)
        shards = zip(
            layer.trellis.split(layer.qtip_rows),
            layer.SV.split(layer.qtip_out_sizes),
            layer.tlut,
        )
        y = torch.cat(
            [
                _hadamard(
                    torch.ops.vllm.qtip_gemm(h[s], words, codebook, sv.numel()),
                    getattr(layer, f"had_out{s}"),
                )
                * sv
                for s, (words, sv, codebook) in enumerate(shards)
            ],
            dim=-1,
        ).to(x.dtype)
        if bias is not None:
            y += bias
        return y.view(*x.shape[:-1], -1)


def _qtip_gemm(
    h: torch.Tensor, words: torch.Tensor, codebook: torch.Tensor, m: int
) -> torch.Tensor:
    if h.shape[0] <= qtip_utils.FUSED_MAX_TOKENS:
        return qtip_utils.gemm(h, words, codebook, m).half()
    return h @ qtip_utils.dequantize(words, codebook, m, h.shape[1]).T


def _qtip_gemm_fake(
    h: torch.Tensor, words: torch.Tensor, codebook: torch.Tensor, m: int
) -> torch.Tensor:
    return h.new_empty(h.shape[0], m)


direct_register_custom_op(
    op_name="qtip_gemm",
    op_func=_qtip_gemm,
    fake_impl=_qtip_gemm_fake,
)
