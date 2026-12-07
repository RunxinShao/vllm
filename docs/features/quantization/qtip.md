# QTIP

[QTIP](https://arxiv.org/abs/2406.11235) is a weight-only quantization method that
makes weight matrices approximately Gaussian with random Hadamard transforms and
quantizes them with a trellis code, reaching 2 to 4 bits per weight.

vLLM runs the published checkpoints that use the HYB code (`L=16`, `V=2`,
9-bit tunable codebook, 16x16 tiles), for example the
[relaxml QTIP collection](https://huggingface.co/collections/relaxml/qtip-quantized-models-66fa253ad3186746f4b62803).
The quantization method is detected from the `quip_params` entry of the model
config:

```bash
vllm serve relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit
```

Steps with up to 4 tokens decode the weights inside a fused GEMV
kernel; larger steps decode each weight matrix to FP16 and use a dense GEMM.

Limitations:

- Tensor parallelism is not supported.
- Checkpoints quantized with per-GPU Hadamard transforms (names ending in `TP8`)
  are not supported.
- Layer dimensions whose Hadamard factor is 20 or 124 (for example Llama 2 13B,
  hidden size 5120) are not supported.
- Checkpoints that leave some layers unquantized (`skip_list` in `quip_params`,
  for example Llama 3.3 70B) are not supported.
- Requires compute capability 8.0 or newer.
