# SPDX-License-Identifier: Apache-2.0
"""In-tree Qwen3-32B BF16 decode MLP NKI kernel (tiled, pipelined).

Computes ``silu(x @ gate^T) * (x @ up^T) @ down^T`` for one tensor-parallel
rank of a BF16 dense Qwen3-32B decode step, sharded across the logical
NeuronCores (LNC) of the process.

This is the BF16 counterpart of :mod:`qwen3_32b_mxfp8_mlp_tkg` without any
quantization: plain bf16 operands, no scales, no MX packing, no activation
quantize. It keeps the same *weight-stationary* gate/up operand choice as the
MXFP8 kernel (PORT CHANGE #8 there): the gate/up weight is the stationary
operand and the hidden activation is the moving operand, so the intermediate
lands in the ``[128, n_i, T]`` (I on the partition axis) layout the down
projection consumes directly, with no transpose.

Input layout contract (produced by
:mod:`vllm_neuron.functional.qwen3_intree_mlp_bf16`):

- ``hidden``:  bf16 ``[128, n_h, T]`` with ``n_h = H // 128``. Element
  ``hidden[p, k, t] = x[t, p * n_h + k]``: the natural ``[T, H]`` activation
  is transposed to ``[H, T]`` and reshaped, so H is tiled 128-wide onto the
  partition axis and ``k`` indexes the H tile.
- ``gate_w`` / ``up_w``: bf16 ``[128, n_h, I]`` with
  ``gate_w[p, k, i] = W_gate[p * n_h + k, i]`` (the natural ``[H, I]`` weight
  reshaped the same way, no transpose).
- ``down_w``: bf16 ``[128, n_i, H]`` with ``n_i = I // 128`` and
  ``down_w[p, k, h] = W_down[p * n_i + k, h]``.

Every tensor is reshaped as ``x.reshape(128, n, ...)``, which puts
``index // n`` on the partition axis and ``index % n`` on the free axis. The
gate/up pair (hidden + gate/up weight) shares ``n_h`` and the down pair
(intermediate + down weight) shares ``n_i``, so the partition axis enumerates
the same contraction elements for both operands of every matmul.

Matmul contract (``nisa.nc_matmul(dst, stationary, moving)``)::

    dst[stationary_free, moving_free] = stationary.T @ moving

where the contraction is the shared partition axis (size <= 128), the
stationary free axis is <= 128, the moving free axis is <= 512, both operands
are SBUF and ``dst`` is PSUM. ``tensor_copy`` from an fp32 PSUM tile to a bf16
SBUF tile performs the dtype cast (the pattern used by the vendored GPT-OSS
lm_head GEMM).

Tile mapping (per gate/up projection)
-------------------------------------
The wrapper fixes the contraction tile at the full partition width, so the
contraction dimension is ``K = 128`` per ``nc_matmul`` and the H contraction is
traversed as ``n_h`` 128-wide slices. The output (intermediate) dimension is
traversed as ``n_i = I // 128`` 128-wide I lanes.

For output lane ``i_lane`` and H slice ``k_glob``::

    stationary = gate_w[:, k_glob, i_lane*128 : (i_lane+1)*128]   # [K=128, M=128]
    moving     = hidden[:, k_glob, :]                              # [K=128, N=T]
    dst        = [M=128, N=T] = [128, T]                           # one I lane

    dst[p, tok] = sum_{h in slice} W_gate[h, i_lane*128 + p] * x[tok, h]

Accumulated over ``k_glob`` (``accumulate=(k != 0)``) this yields one complete
``[128, T]`` I lane of ``x @ W_gate.T``. Gate and up share the same hidden
tile, so both projections consume the same staged ``X`` tile.

Down projection is unchanged from the previous revision: the intermediate is
the stationary operand ``[128, T]`` (contraction = one 128-wide I slice) and
the down weight tile ``[128, 512]`` is the moving operand, ``dst = [T, 512]``,
accumulated over the I slices.

LNC sharding: gate/up shard the H contraction (each core accumulates a partial
over its own H slices, then a cross-core ``sendrecv`` + add reduces them before
the nonlinear activation); down shards the H output (each core writes a
disjoint H slice, no reduce). At grid 1 this reduces to the single-core path.

Pipelining
----------
Two independent opportunities are implemented and are NOT conflated:

A. SBUF input ping-pong. Six double-buffered SBUF staging buffers -- two gate
   weight tiles, two up weight tiles, two hidden (X) tiles -- alternate roles
   across the H contraction so the DMA of slice ``k+1`` overlaps the TensorE
   work on slice ``k``. The weight and X buffers have independent lifetimes.

B. PSUM accumulation/drain ping-pong. Two independent PSUM groups (each one
   gate fp32 tile + one up fp32 tile) alternate across the I lanes. A completed
   group is drained PSUM->SBUF while the other group accumulates the next
   output lane; at grid 1 the SiLU/Hadamard on the drained lane also overlaps
   the next lane's TensorE work. At grid 2 the SiLU/Hadamard must wait for the
   cross-core reduce (``silu(a+b) != silu(a) + silu(b)``), so only the
   PSUM->SBUF drain overlaps there.

The kernel is gated behind ``VLLM_NEURON_QWEN3_INTREE_MLP_BF16`` (off by
default).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

# Partition size == the contraction tile width. 128 on both Trn2 and Trn3.
_P = 128
# Moving-free tile for the down projection (H columns per matmul). The moving
# free axis of nc_matmul is capped at 512 for an fp32 PSUM accumulator (one
# PSUM bank holds 2 KiB per partition: 512 * 4 bytes).
_F = 512
# PSUM bank count. Each fp32 [128, <=128] accumulator tile stays within one
# bank, so the two gate/up groups (4 tiles) fit comfortably in the 8 banks.
_PSUM_BMAX = 8


def _accumulate_gate_up_tile(
    gate_w: nl.ndarray,
    up_w: nl.ndarray,
    hidden: nl.ndarray,
    gate_acc: nl.ndarray,
    up_acc: nl.ndarray,
    wg_buf,
    wu_buf,
    x_buf,
    i_lane: int,
    n_h_shard: int,
    h_shard_off: int,
    t: int,
):
    """Accumulate one gate/up output lane ``i_lane`` into ``gate_acc``/``up_acc``.

    Both projections contract the full H (this core's ``n_h_shard`` slices) for
    the 128-wide I lane ``i_lane`` and accumulate into the caller's fp32 PSUM
    tiles. The gate weight tile, the up weight tile and the shared hidden (X)
    tile are double-buffered across the contraction so the DMA of slice
    ``k + 1`` targets the buffer the current matmuls are not reading.

    Args:
        gate_w / up_w: bf16 HBM ``[128, n_h, I]`` weights.
        hidden: bf16 HBM ``[128, n_h, T]`` activation.
        gate_acc / up_acc: fp32 PSUM ``[128, T]`` accumulators for this lane.
        wg_buf / wu_buf / x_buf: two-slot bf16 SBUF ping-pong buffers of shape
            ``[128, 1, 128]``, ``[128, 1, 128]`` and ``[128, 1, T]``.
        i_lane: output/intermediate lane index (0 <= i_lane < n_i).
        n_h_shard: number of H contraction slices this core contracts.
        h_shard_off: first global H-slice index owned by this core.
        t: token count (moving free axis).
    """
    i0 = i_lane * _P
    # Prologue: load contraction slice 0 into slot 0.
    nisa.dma_copy(
        dst=wg_buf[0],
        src=gate_w[:, h_shard_off : h_shard_off + 1, i0 : i0 + _P],
    )
    nisa.dma_copy(
        dst=wu_buf[0],
        src=up_w[:, h_shard_off : h_shard_off + 1, i0 : i0 + _P],
    )
    nisa.dma_copy(dst=x_buf[0], src=hidden[:, h_shard_off : h_shard_off + 1, :])

    for k in range(n_h_shard):
        slot = k % 2
        # Prefetch the next contraction slice into the alternate slot. The
        # alternate slot was last read at slice k - 1, so this DMA does not
        # clobber the tile the two matmuls below are about to read.
        if k + 1 < n_h_shard:
            nxt = (k + 1) % 2
            kg_next = h_shard_off + k + 1
            nisa.dma_copy(
                dst=wg_buf[nxt],
                src=gate_w[:, kg_next : kg_next + 1, i0 : i0 + _P],
            )
            nisa.dma_copy(
                dst=wu_buf[nxt],
                src=up_w[:, kg_next : kg_next + 1, i0 : i0 + _P],
            )
            nisa.dma_copy(dst=x_buf[nxt], src=hidden[:, kg_next : kg_next + 1, :])
        # TensorE on the current slice. ``k == 0`` overwrites the PSUM tile
        # (each lane starts fresh); later slices accumulate. PSUM does not
        # start at zero, so the overwrite is stated explicitly and never left
        # to compiler inference.
        nisa.nc_matmul(
            dst=gate_acc,
            stationary=wg_buf[slot][:, 0, :],
            moving=x_buf[slot][:, 0, :],
            accumulate=(k != 0),
        )
        nisa.nc_matmul(
            dst=up_acc,
            stationary=wu_buf[slot][:, 0, :],
            moving=x_buf[slot][:, 0, :],
            accumulate=(k != 0),
        )


@nki.jit
def qwen3_32b_bf16_mlp_tkg(
    hidden: nl.ndarray,
    gate_w: nl.ndarray,
    up_w: nl.ndarray,
    down_w: nl.ndarray,
) -> nl.ndarray:
    """Compute the Qwen3-32B BF16 decode MLP for one tensor-parallel rank.

    The caller has already applied the post-attention RMSNorm to ``hidden``
    (matching the current BF16 model, which does NOT fuse the norm).

    Args:
        hidden: bf16 ``[128, n_h, T]`` activation in the layout above.
        gate_w: bf16 ``[128, n_h, I]`` gate weight.
        up_w: bf16 ``[128, n_h, I]`` up weight.
        down_w: bf16 ``[128, n_i, H]`` down weight.

    Returns:
        bf16 ``[T, H]`` MLP output in HBM (full H, with each LNC core having
        written its own H slice).
    """
    p, n_h, t = hidden.shape
    i_size = gate_w.shape[2]
    h_size = down_w.shape[2]
    n_i = i_size // _P
    n_hf = h_size // _F

    assert p == _P, f"hidden partition axis must be {_P}, got {p}."
    assert t <= _P, (
        f"the down projection keeps the token axis on the stationary free axis, "
        f"so T must not exceed {_P}; got T={t}."
    )
    assert h_size % _P == 0, f"H ({h_size}) must be a multiple of {_P}."
    assert i_size % _P == 0, f"I ({i_size}) must be a multiple of {_P}."
    assert h_size % _F == 0, f"H ({h_size}) must be a multiple of {_F}."
    assert gate_w.shape == (_P, n_h, i_size), (
        f"gate_w must be [{_P}, {n_h}, {i_size}], got {gate_w.shape}."
    )
    assert up_w.shape == gate_w.shape, (
        f"up_w {up_w.shape} must match gate_w {gate_w.shape}."
    )
    assert down_w.shape == (_P, n_i, h_size), (
        f"down_w must be [{_P}, {n_i}, {h_size}], got {down_w.shape}."
    )

    # ---- LNC grid -----------------------------------------------------------
    num_shards = 1
    shard_id = 0
    if nl.program_ndim() != 0:
        num_shards = nl.num_programs(axes=0)
        shard_id = nl.program_id(axis=0)
    assert num_shards in (1, 2), (
        f"this kernel supports LNC1/LNC2 only, got {num_shards} programs."
    )
    assert n_h % num_shards == 0, (
        f"H={h_size} gives {n_h} 128-wide slices; the core count {num_shards} "
        f"must divide {n_h} so gate/up shard the H contraction evenly."
    )
    assert n_hf % num_shards == 0, (
        f"H={h_size} gives {n_hf} 512-wide tiles; the core count {num_shards} "
        f"must divide {n_hf} so down shards the H output evenly."
    )
    n_h_shard = n_h // num_shards
    h_shard_off = shard_id * n_h_shard
    n_hf_shard = n_hf // num_shards
    h_per_shard = h_size // num_shards
    h_out_off = shard_id * h_per_shard

    # ---- gate/up staging buffers -------------------------------------------
    # Output: one [128, n_i, T] tensor per projection, in the I-on-partition
    # layout the down projection reads as its stationary operand.
    gate_sb = nl.ndarray((_P, n_i, t), dtype=nl.bfloat16, buffer=nl.sbuf, name="gate")
    up_sb = nl.ndarray((_P, n_i, t), dtype=nl.bfloat16, buffer=nl.sbuf, name="up")

    # Two independent PSUM accumulation groups. Each group is one gate tile +
    # one up tile, both fp32 [128, T]. Four tiles total, each within one PSUM
    # bank, so the two groups coexist inside the 8-bank budget. Group g
    # accumulates lane i_lane == g (mod 2).
    gate_psum = []
    for _i in range(2):
        gate_psum.append(
            nl.ndarray((_P, t), dtype=nl.float32, buffer=nl.psum, name=f"gate_psum{_i}")
        )
    up_psum = []
    for _i in range(2):
        up_psum.append(
            nl.ndarray((_P, t), dtype=nl.float32, buffer=nl.psum, name=f"up_psum{_i}")
        )

    # SBUF input ping-pong (six logical buffers). Rank-3 slots with a singleton
    # axis mirror the HBM slice shape so a single DMA fills each tile; the
    # matmul operands scalar-index the singleton axis to get [128, 128] /
    # [128, T].
    wg_buf = []
    for _i in range(2):
        wg_buf.append(
            nl.ndarray((_P, 1, _P), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"wg_buf{_i}")
        )
    wu_buf = []
    for _i in range(2):
        wu_buf.append(
            nl.ndarray((_P, 1, _P), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"wu_buf{_i}")
        )
    x_buf = []
    for _i in range(2):
        x_buf.append(
            nl.ndarray((_P, 1, t), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"x_buf{_i}")
        )

    # Prologue: accumulate output lane 0 into PSUM group 0.
    _accumulate_gate_up_tile(
        gate_w,
        up_w,
        hidden,
        gate_psum[0],
        up_psum[0],
        wg_buf,
        wu_buf,
        x_buf,
        0,
        n_h_shard,
        h_shard_off,
        t,
    )

    # Steady state + epilogue over the I lanes. At the top of iteration i_lane,
    # PSUM group (i_lane % 2) already holds the complete lane i_lane: lane 0
    # from the prologue above, every later lane from the previous iteration's
    # accumulate step below.
    for i_lane in range(n_i):
        g = i_lane % 2
        # Drain the completed group to SBUF (fp32 -> bf16 cast). This reads
        # group g; the next lane's matmuls write group (1 - g), so the two
        # operations use different PSUM banks and can overlap.
        nisa.tensor_copy(dst=gate_sb[:, i_lane, :], src=gate_psum[g])
        nisa.tensor_copy(dst=up_sb[:, i_lane, :], src=up_psum[g])

        # Accumulate the next output lane in the alternate group. Its TensorE
        # work overlaps the PSUM->SBUF drain just issued.
        if i_lane + 1 < n_i:
            _accumulate_gate_up_tile(
                gate_w,
                up_w,
                hidden,
                gate_psum[1 - g],
                up_psum[1 - g],
                wg_buf,
                wu_buf,
                x_buf,
                i_lane + 1,
                n_h_shard,
                h_shard_off,
                t,
            )

        # At grid 1 the lane is complete as soon as it is drained, so SiLU and
        # the Hadamard product run per-lane and overlap the next lane's
        # accumulation. At grid 2 they must wait for the cross-core reduce, so
        # they are deferred to the reduce block below.
        if num_shards == 1:
            nisa.activation(
                dst=gate_sb[:, i_lane, :], op=nl.silu, data=gate_sb[:, i_lane, :]
            )
            nisa.tensor_tensor(
                dst=gate_sb[:, i_lane, :],
                data1=gate_sb[:, i_lane, :],
                data2=up_sb[:, i_lane, :],
                op=nl.multiply,
            )

    # ---- cross-core reduce of gate/up partials ------------------------------
    # At grid 2 each core holds a partial full-I gate/up over its own H slices.
    # silu(a + b) != silu(a) + silu(b) and (a + b) * (c + d) != a*c + b*d, so
    # the partials must be summed BEFORE the activation. Point-to-point sendrecv
    # exchanges the bf16 partials, then both cores add the peer's copy in place,
    # matching the MXFP8 H-shard rendezvous. This reduce is kept separate from
    # the pipelining work and is not verified by this change on its own.
    if num_shards > 1:
        gate_recv = nl.ndarray((_P, n_i, t), dtype=nl.bfloat16, buffer=nl.sbuf)
        up_recv = nl.ndarray((_P, n_i, t), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.sendrecv(
            src=gate_sb,
            dst=gate_recv,
            send_to_rank=(1 - shard_id),
            recv_from_rank=(1 - shard_id),
            pipe_id=0,
        )
        nisa.sendrecv(
            src=up_sb,
            dst=up_recv,
            send_to_rank=(1 - shard_id),
            recv_from_rank=(1 - shard_id),
            pipe_id=0,
        )
        nisa.tensor_tensor(dst=gate_sb, data1=gate_sb, data2=gate_recv, op=nl.add)
        nisa.tensor_tensor(dst=up_sb, data1=up_sb, data2=up_recv, op=nl.add)

    # ---- activation A = silu(gate) * up -------------------------------------
    # At grid 1 the per-lane activation already ran above, so this is a no-op
    # there. At grid 2 the reduce completed above, so the full [128, n_i, T]
    # tensors are activated here. In place on gate_sb: silu, then multiply by
    # up_sb; gate_sb becomes the intermediate the down projection reads.
    if num_shards > 1:
        nisa.activation(dst=gate_sb, op=nl.silu, data=gate_sb)
        nisa.tensor_tensor(dst=gate_sb, data1=gate_sb, data2=up_sb, op=nl.multiply)
    act_sb = gate_sb

    # ---- down projection ----------------------------------------------------
    # out[T, H] = act[T, I] @ down_w[I, H]. Contraction is I, tiled 128-wide on
    # the partition axis. Each core writes its own H output slice; the full
    # [T, H] HBM tensor is complete once every core has written its slice.
    out = nl.ndarray((t, h_size), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    out_sb = nl.ndarray((t, h_per_shard), dtype=nl.bfloat16, buffer=nl.sbuf)
    down_psum = nl.ndarray((t, _F), dtype=nl.float32, buffer=nl.psum)
    down_buf = []
    for _i in range(2):
        down_buf.append(
            nl.ndarray((_P, 1, _F), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"down_w{_i}")
        )
    for j in range(n_hf_shard):
        h0 = h_out_off + j * _F
        for k in range(n_i):
            buf = down_buf[k % 2]
            nisa.dma_copy(dst=buf, src=down_w[:, k : k + 1, h0 : h0 + _F])
            nisa.nc_matmul(
                dst=down_psum,
                stationary=act_sb[:, k, :],
                moving=buf[:, 0, :],
                accumulate=(k != 0),
            )
        nisa.tensor_copy(dst=out_sb[:, j * _F : (j + 1) * _F], src=down_psum)

    nisa.dma_copy(dst=out[:, h_out_off : h_out_off + h_per_shard], src=out_sb)
    return out
