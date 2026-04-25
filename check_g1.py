"""Gate G1 check: decompress layer 0 experts and compare to original fp16 weights.

Expects the output of `python mixtral.py --single-layer 0 --save DIR`.
"""
import argparse
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/erik/src/rej/mixtral-qmoe/calm/tools')
from qmoe_codec import build_dec_trie, decode_matrix


def decompress_expert_matrix(comp_dir, layer, expert, which):
    """Load a compressed (w_comp, row_off, ter_minmax) triple from exp{NN}.pt and decompress."""
    exp_pt = os.path.join(comp_dir, f'exp{layer:02d}.pt')
    sd = torch.load(exp_pt, map_location='cpu', weights_only=True)
    base = f'model.layers.{layer}.block_sparse_moe.experts.{expert}.{which}'
    w_comp_t = sd[base + '.w_comp']
    row_off = sd[base + '.row_off'].numpy().astype(np.int32)
    ter_minmax = sd[base + '.ter_minmax'].to(torch.float32).numpy()

    # w_comp is stored as int16; interpret bit pattern as uint16 per sub1.py convention
    w_comp = w_comp_t.view(torch.int16).numpy().view(np.uint16)

    dec, _, _ = build_dec_trie()
    height = row_off.shape[0] - 1
    # width is inferred from the row_off count vs trits — but easier: dec from ter_minmax
    # Actually we need width. It comes from the original: for w1/w3 -> ffn_dim=14336, for w2 -> hidden=4096.
    # But depends on matrix: w1/w3 output is (out=ffn_dim, in=hidden), so width=hidden=4096.
    # w2 output is (out=hidden, in=ffn_dim), so width=ffn_dim=14336.
    # Let's just pass width as an argument from caller.
    return w_comp, row_off, ter_minmax, dec, height


def decompress_full(w_comp, row_off, ter_minmax, dec, width):
    return decode_matrix(w_comp, row_off, ter_minmax, dec, width)


def load_original_expert(model_dir, layer, expert, which):
    """Load the fp16 original weight from safetensors (before quantisation)."""
    import json
    from safetensors.torch import load_file
    key = f'model.layers.{layer}.block_sparse_moe.experts.{expert}.{which}.weight'
    idx_path = os.path.join(model_dir, 'model.safetensors.index.json')
    with open(idx_path) as f:
        idx = json.load(f)
    shard_fn = idx['weight_map'][key]
    shard_sd = load_file(os.path.join(model_dir, shard_fn))
    return shard_sd[key]


def cosine_per_row(A, B):
    """Cosine similarity per row of (A, B), both shape (n_rows, n_cols)."""
    A = A.astype(np.float64)
    B = B.astype(np.float64)
    dot = (A * B).sum(axis=1)
    na = np.linalg.norm(A, axis=1) + 1e-12
    nb = np.linalg.norm(B, axis=1) + 1e-12
    return dot / (na * nb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/home/erik/src/rej/mixtral-qmoe/model/Mixtral-8x7B-Instruct-v0.1')
    ap.add_argument('--comp', default='/home/erik/src/rej/mixtral-qmoe/output/mixtral-layer0')
    ap.add_argument('--layer', type=int, default=0)
    args = ap.parse_args()

    # Shapes
    shapes = {'w1': (14336, 4096), 'w2': (4096, 14336), 'w3': (14336, 4096)}

    print(f'Gate G1 check — layer {args.layer}')
    print(f'{"expert":8s} {"matrix":4s} {"cos-median":>12s} {"cos-10%":>10s} {"cos-mean":>10s} {"nnz-frac":>10s}')
    cos_medians = []
    for e in range(8):
        for which in ('w1', 'w2', 'w3'):
            out_rows, in_cols = shapes[which]
            w_comp, row_off, ter_minmax, dec, h = decompress_expert_matrix(
                args.comp, args.layer, e, which
            )
            assert h == out_rows, f'{which} height {h} != expected {out_rows}'
            dense_comp = decompress_full(w_comp, row_off, ter_minmax, dec, in_cols)
            dense_orig = load_original_expert(args.model, args.layer, e, which).to(torch.float32).numpy()

            cos = cosine_per_row(dense_comp, dense_orig)
            nnz = (dense_comp != 0).mean()
            print(f'{e:8d} {which:4s} {np.median(cos):12.4f} {np.percentile(cos, 10):10.4f} {np.mean(cos):10.4f} {nnz:10.3f}')
            cos_medians.append((e, which, np.median(cos)))

    # Overall verdict
    print()
    worst_median = min(v for _, _, v in cos_medians)
    print(f'WORST median cosine: {worst_median:.4f}')
    if worst_median >= 0.90:
        print('G1 PASS (≥ 0.90)')
    elif worst_median >= 0.80:
        print('G1 SOFT-PASS (0.80-0.90 — marginal)')
    else:
        print('G1 FAIL (< 0.80)')


if __name__ == '__main__':
    main()
