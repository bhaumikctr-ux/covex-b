# SPDX-License-Identifier: Apache-2.0
"""Torch entry point for the in-tree Qwen3-32B BF16 decode MLP kernel.

Wraps the ``@nki.jit`` kernel in ``vllm_neuron._kernels.mlp`` so the Qwen3-32B
BF16 decode path can call it from the traced model graph, the same way
``qwen3_intree_mlp`` wraps the MXFP8 kernel. The kernel is launched at the
process LNC degree. Each tensor-parallel rank runs it on its own weight shard,
and vLLM does the cross-rank all-reduce.

The kernel's matmuls contract the 128-wide partition axis, so this wrapper
re-orients the natural tensors into the kernel's ``[128, ...]`` layout:

- ``hidden`` ``[T, H]`` -> ``[128, H // 128, T]`` (transposed, then reshaped).
- ``gate_w`` / ``up_w`` ``[H, I]`` -> ``[128, H // 128, I]`` (reshaped, no
  transpose).
- ``down_w`` ``[I, H]`` -> ``[128, I // 128, H]`` (reshaped, no transpose).

All three use ``reshape(128, n, ...)``, which places ``index // n`` on the
partition axis and ``index % n`` on the free axis; the gate/up pair shares
``n = H // 128`` and the down pair shares ``n = I // 128``, so each matmul's two
operands enumerate the same contraction elements on the partition axis.

Disabled by default; enable with ``VLLM_NEURON_QWEN3_INTREE_MLP_BF16=1``.
"""

from __future__ import annotations

from torch import Tensor

from vllm_neuron._kernels.mlp.qwen3_32b_bf16_mlp_tkg import (
    _P,
    qwen3_32b_bf16_mlp_tkg,
)

__all__ = ["qwen3_intree_mlp_bf16"]


def qwen3_intree_mlp_bf16(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
) -> Tensor:
    """Run the in-tree Qwen3-32B BF16 decode MLP for one tensor-parallel rank.

    Args:
        hidden: bf16 ``[T, H]`` activation, already normalized (the caller applies
            the post-attention RMSNorm, matching the BF16 model).
        gate_w: bf16 ``[H, I]`` gate weight.
        up_w: bf16 ``[H, I]`` up weight.
        down_w: bf16 ``[I, H]`` down weight.

    Returns:
        bf16 ``[T, H]`` per-rank MLP output (the caller does the all-reduce).
    """
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    t, h = hidden.shape
    i = gate_w.shape[1]
    assert h % _P == 0, f"H ({h}) must be a multiple of {_P}."
    assert i % _P == 0, f"I ({i}) must be a multiple of {_P}."
    n_h = h // _P
    n_i = i // _P

    # hidden: [T, H] -> [H, T] -> [128, n_h, T]; weights are already in the
    # [H, I] / [I, H] orientations the kernel wants, so only reshape them.
    hidden_k = hidden.t().contiguous().reshape(_P, n_h, t)
    gate_w_k = gate_w.contiguous().reshape(_P, n_h, i)
    up_w_k = up_w.contiguous().reshape(_P, n_h, i)
    down_w_k = down_w.contiguous().reshape(_P, n_i, h)

    lnc = get_logical_nc_config()
    result = wrap_nki(qwen3_32b_bf16_mlp_tkg)[lnc](
        hidden=hidden_k,
        gate_w=gate_w_k,
        up_w=up_w_k,
        down_w=down_w_k,
    )
    return result[0] if isinstance(result, (tuple, list)) else result
