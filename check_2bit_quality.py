"""Step 1.5: verify GPTQ at wbits=2 gives acceptable cosine on Mixtral, before
committing days to a 2-bit Sub1Linear codec port.

Runs the same Hessian collection as `mixtral.py` but quantises with wbits=2,
SKIPS Sub1Linear.make (which is ternary-only), and saves the raw quantised
fp16 weights so we can measure cosine directly.

Output: per-matrix cosine, plus `output/mixtral-base-layer0-2bit/raw_q.pt` with
the raw quantised w1/w2/w3 stacks for each of 8 experts.
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/erik/src/rej/mixtral-qmoe/calm/tools')

from mixtral import (
    load_mixtral, find_layers, ListBuffer, _run_until,
    get_c4_samples,
)
from gptq import batch_gptq, hessian
from quant import Quantizer


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", default='/home/erik/src/rej/mixtral-qmoe/model/Mixtral-8x7B-v0.1', nargs='?')
    ap.add_argument("--trainsamples", type=int, default=128)
    ap.add_argument("--wbits", type=float, default=2)
    ap.add_argument("--out", default='/home/erik/src/rej/mixtral-qmoe/output/mixtral-base-layer0-2bit/raw_q.pt')
    args = ap.parse_args()

    dev = torch.device('cuda:0')
    model, loader, config = load_mixtral(args.model)
    print(f'[2bit] loaded mixtral; n_experts={config.num_local_experts} '
          f'top_k={config.num_experts_per_tok} dim={config.hidden_size} '
          f'ffn={config.intermediate_size}')

    # Calibration data
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    samples = get_c4_samples(tok, args.trainsamples, seq_len=2048, seed=0)

    # Embed input + run to layer 0
    loader.load(model.model.embed_tokens, root='model.embed_tokens', dev=dev)
    sizes = [s.shape[1] for s in samples]
    inps = ListBuffer(sizes, dim=config.hidden_size, dtype=torch.bfloat16)
    _run_until(model, model.model.layers[0], samples, dev, inps)

    layer = model.model.layers[0]
    non_expert_lazys = [v for k, v in find_layers(layer).items() if 'experts.' not in k]
    for lz in non_expert_lazys:
        lz.load(dev)
    for n, p in layer.named_parameters():
        if '.linear.' in n:
            continue
        try:
            w = loader.get(f'model.layers.0.{n}')
            with torch.no_grad():
                p.data = w.to(dev).to(p.dtype)
        except KeyError:
            pass
    layer.to(dev)

    moe = layer.block_sparse_moe
    experts = moe.experts
    n_experts = len(experts)
    hidden = config.hidden_size
    ffn = config.intermediate_size

    # Compute per-token post-attn input + top-2 routing
    sizes_flat = [s for s in sizes]
    expert_index_0 = ListBuffer(sizes_flat, dtype=torch.long)
    expert_index_1 = ListBuffer(sizes_flat, dtype=torch.long)
    post_attn = ListBuffer(sizes, dim=hidden, dtype=torch.bfloat16)

    print('[2bit] computing post-attn + routing for', len(samples), 'samples')
    for i in range(len(samples)):
        sh = inps[i].to(dev)
        residual = sh
        x = layer.input_layernorm(sh)
        attn_out = layer.self_attn(hidden_states=x)[0]
        x = residual + attn_out
        x = layer.post_attention_layernorm(x)
        post_attn[i] = x.cpu()

        flat = x.view(-1, hidden)
        rlogits = moe.gate(flat)
        probs = torch.nn.functional.softmax(rlogits, dim=-1, dtype=torch.float)
        top_w, top_idx = torch.topk(probs, 2, dim=-1)
        expert_index_0[i] = top_idx[:, 0].cpu()
        expert_index_1[i] = top_idx[:, 1].cpu()

    # Per expert: collect H + run GPTQ at wbits=2, save raw quantised weights
    expert_token_indices = []
    train_tok_end = inps.slices[args.trainsamples - 1][1]
    for e in range(n_experts):
        idx0 = torch.nonzero(expert_index_0.buffer[:train_tok_end] == e).flatten()
        idx1 = torch.nonzero(expert_index_1.buffer[:train_tok_end] == e).flatten()
        expert_token_indices.append(torch.cat([idx0, idx1]).sort()[0])

    raw_q = {}  # 'w1'/'w2'/'w3' -> tensor[n_experts, out, in] of quantised fp16
    for e in range(n_experts):
        t_e = time.time()
        expert_lazys = list(find_layers(experts[e]).values())
        for lz in expert_lazys:
            lz.load(dev)
        expert = experts[e]
        sub = {'w1': expert.w1.linear, 'w2': expert.w2.linear, 'w3': expert.w3.linear}

        toks = expert_token_indices[e]
        max_tok = 32768
        if toks.numel() > max_tok:
            sel = toks[torch.randperm(toks.numel(), device='cpu')[:max_tok]]
        elif toks.numel() == 0:
            sel = None
        else:
            sel = toks

        for which in ('w1', 'w3', 'w2'):
            store = [None]
            def _hook(m, inp, out, store=store):
                h = hessian(inp[0].data, baseline=False)
                store[0] = h if store[0] is None else store[0] + h
            handle = sub[which].register_forward_hook(_hook)
            if sel is not None:
                expert(post_attn.buffer[sel].to(dev))
            handle.remove()
            H = store[0] if store[0] is not None else torch.zeros(
                sub[which].in_features, sub[which].in_features, device=dev, dtype=torch.float
            )

            W = sub[which].weight.data.unsqueeze(0)
            Hb = H.unsqueeze(0)
            quantizer = Quantizer()
            quantizer.configure(args.wbits, sym=False)
            Q = batch_gptq(W, Hb, quantizer, percdamp=0.01, groupsize=-1, actorder=False)
            q_clean = torch.nan_to_num(Q[0], nan=0.0, posinf=0.0, neginf=0.0).cpu()
            raw_q.setdefault(which, []).append(q_clean)
            del H, Hb, Q
            torch.cuda.empty_cache()
        print(f'[2bit] e{e} done in {time.time() - t_e:.1f}s')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save = {k: torch.stack(v) for k, v in raw_q.items()}
    torch.save(save, args.out)
    print(f'[2bit] wrote {args.out}: ' + ', '.join(f'{k}={list(v.shape)}' for k, v in save.items()))


if __name__ == '__main__':
    main()
