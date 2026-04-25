"""Fabricate a synthetic QMoE-compressed expert with Mixtral-scale dimensions.

Produces a `.pt` file with the same schema as `sub1.Sub1Linear.make` emits
(w_comp, row_off, ter_minmax, weight buffers), plus a `.bin` dump in the
format `calm/tools/qmoe_bench.cu` reads. This lets us benchmark the existing
QMoE kernel against Mixtral shapes before we commit to actually quantising
Mixtral (Phase 0.5 / gate G0.5).

Ternary distribution mimics QMoE's P(0)=0.885 prior so the Huffman LUT decodes
realistic code-length distributions.

Usage:
  python3 fabricate_mixtral_expert.py \\
      --rows 14336 --cols 4096 \\
      --out-pt  /tmp/fake_w1.pt \\
      --out-bin /tmp/fake_w1.bin
"""

import argparse
import os
import struct
import sys
import numpy as np
import torch

# Make sub1's TRIE/DEC setup importable; run from the qmoe dir.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sub1 import Sub1Linear, TRIE, dec as TRIE_DEC, DEV


def fabricate(rows: int, cols: int, p_zero: float, seed: int, dev) -> torch.Tensor:
    """Make a random ternary matrix on `dev` matching QMoE's distributional prior.

    Per-row min/max are drawn uniform; each element is then 0 w.p. p_zero,
    else min or max with equal probability.
    Output: bf16 (rows, cols), values in {min_r, 0, max_r}.
    """
    g = torch.Generator(device=dev).manual_seed(seed)

    # per-row scales: uniform in [-0.1, 0] for min, [0, 0.1] for max (typical GPTQ range)
    termin = -torch.rand((rows, 1), generator=g, device=dev) * 0.1
    termax = +torch.rand((rows, 1), generator=g, device=dev) * 0.1

    # nonzero mask, then sign
    u = torch.rand((rows, cols), generator=g, device=dev)
    is_nonzero = u >= p_zero
    # among nonzeros, half are min, half max
    sign_u = torch.rand((rows, cols), generator=g, device=dev)
    is_min = is_nonzero & (sign_u < 0.5)
    is_max = is_nonzero & (sign_u >= 0.5)

    w = torch.zeros((rows, cols), device=dev, dtype=torch.float32)
    w[is_min] = termin.expand_as(w)[is_min]
    w[is_max] = termax.expand_as(w)[is_max]

    return w.bfloat16()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, required=True)
    ap.add_argument("--p-zero", type=float, default=0.885)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-pt", type=str, required=True)
    ap.add_argument("--out-bin", type=str, required=True)
    args = ap.parse_args()

    dev = DEV
    print(f"[fab] rows={args.rows} cols={args.cols} p_zero={args.p_zero} dev={dev}")

    w = fabricate(args.rows, args.cols, args.p_zero, args.seed, dev)
    print(f"[fab] synthesised matrix: shape={tuple(w.shape)} dtype={w.dtype}")
    nnz_frac = ((w != 0).float().mean()).item()
    print(f"[fab] nonzero fraction: {nnz_frac:.3f}")

    # Compress via Sub1Linear.make (requires CUDA)
    linear = Sub1Linear.make(w)
    print(f"[fab] compressed w_comp size: {linear.w_comp.numel()} u16")
    print(f"[fab] row_off[-1]={linear.row_off[-1].item()} (matches)")

    # Save .pt
    sd = {
        "w_comp":     linear.w_comp.cpu(),
        "row_off":    linear.row_off.cpu(),
        "ter_minmax": linear.ter_minmax.cpu(),
    }
    torch.save(sd, args.out_pt)
    print(f"[fab] wrote pt: {args.out_pt}")

    # Build the .bin format consumed by qmoe_bench.cu
    # See tools/qmoe_bench.cu: magic(QMOE), h, w, L, dec_copy, has_yref, then
    # w_comp, row_off, ter_minmax_raw, dec[131072 int32], y_ref[h].
    MAGIC = 0x514D4F45
    h = args.rows
    w_ = args.cols
    w_comp_np = linear.w_comp.view(torch.int16).cpu().numpy().view(np.uint16)
    row_off_np = linear.row_off.cpu().numpy().astype(np.int32)
    ter_raw = linear.ter_minmax.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
    dec_np = TRIE_DEC.to(torch.int32).cpu().numpy()  # 2 * 65536 int32

    # Deterministic x (match bench's own seed formula so numpy y_ref matches CUDA output)
    x = np.empty(w_, dtype=np.float32)
    for i in range(w_):
        h_val = ((i * 2654435761) & 0xFFFFFFFF) % 65537
        x[i] = float(h_val) / 32768.0 - 1.0

    # Compute y_ref via simple Python decoder (slow but once per expert)
    from qmoe_codec import matvec  # calm/tools/qmoe_codec.py
    # imported from calm/tools
    # (this requires adding calm/tools to sys.path)

    y_ref = matvec(
        x,
        w_comp_np,
        row_off_np,
        linear.ter_minmax.to(torch.float32).cpu().numpy(),
        dec_np,
        w_,
    )

    with open(args.out_bin, "wb") as f:
        f.write(struct.pack("<IIIIII", MAGIC, h, w_, int(w_comp_np.size), 1, 1))
        f.write(w_comp_np.tobytes())
        f.write(row_off_np.tobytes())
        f.write(ter_raw.tobytes())
        f.write(dec_np.tobytes())
        f.write(y_ref.astype(np.float32).tobytes())
    total_bytes = os.path.getsize(args.out_bin)
    print(f"[fab] wrote bin: {args.out_bin} ({total_bytes/1e6:.2f} MB)")

    # Compression ratio numbers
    raw_bytes = h * w_ * 2  # bf16 dense
    comp_bytes = w_comp_np.size * 2 + (h + 1) * 4 + h * 4  # w_comp + row_off + ter
    bits_per_weight = (w_comp_np.size * 16) / (h * w_)
    print(f"[fab] raw bf16: {raw_bytes/1e6:.2f} MB  compressed: {comp_bytes/1e6:.2f} MB  "
          f"ratio: {raw_bytes/comp_bytes:.2f}×  bits/weight: {bits_per_weight:.3f}")


if __name__ == "__main__":
    main()
