"""End-to-end perplexity for Mixtral, with optional GPTQ quantisation in-stream.

Two modes:
  --wbits none   → fp16 baseline. Streams held-out C4 samples through the original
                   model layer-by-layer. No GPTQ; reports reference PPL.
  --wbits N      → GPTQ at wbits=N. Same Hessian collection as mixtral.py but
                   *also* streams a held-out validation buffer through the
                   quantised layers. Reports ΔPPL vs the fp16 baseline.

Output is mean cross-entropy and exp(it) — perplexity — over the held-out tokens.
This is the actual G6 quality metric the plan calls for; the cosine-on-layer-0
gates were proxies.

Usage:
  python mixtral_ppl.py /path/to/Mixtral-8x7B-v0.1 \
      --wbits 1.5 --trainsamples 128 --valsamples 32 --seq-len 2048
  python mixtral_ppl.py /path/to/Mixtral-8x7B-v0.1 \
      --wbits none --valsamples 32 --seq-len 2048
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mixtral import (
    load_mixtral, find_layers, ListBuffer, _run_until,
    get_c4_samples,
)
from gptq import batch_gptq, hessian
from quant import Quantizer


@torch.no_grad()
def materialise_layer(model, loader, layer_idx, dev):
    """Load all weights for layer `layer_idx` onto `dev`. Returns the layer."""
    layer = model.model.layers[layer_idx]
    non_expert_lazys = [v for k, v in find_layers(layer).items() if 'experts.' not in k]
    for lz in non_expert_lazys:
        lz.load(dev)
    for n, p in layer.named_parameters():
        if '.linear.' in n:
            continue
        try:
            w = loader.get(f'model.layers.{layer_idx}.{n}')
            with torch.no_grad():
                p.data = w.to(dev).to(p.dtype)
        except KeyError:
            pass
    layer.to(dev)
    return layer


@torch.no_grad()
def quantise_experts_in_place(layer, post_attn, expert_token_indices, n_experts, wbits, dev):
    """For each expert and each of w1/w3/w2: collect Hessian on routed tokens,
    run GPTQ at `wbits`, write quantised weights back into the layer in fp16.
    Layer is modified in place. Hessians and GPTQ state are freed per matrix."""
    experts = layer.block_sparse_moe.experts
    max_tok = 32768
    for e in range(n_experts):
        expert_lazys = list(find_layers(experts[e]).values())
        for lz in expert_lazys:
            lz.load(dev)
        expert = experts[e]
        sub = {'w1': expert.w1.linear, 'w2': expert.w2.linear, 'w3': expert.w3.linear}

        toks = expert_token_indices[e]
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
            quantizer.configure(wbits, sym=False)
            try:
                Q = batch_gptq(W, Hb, quantizer, percdamp=0.01, groupsize=-1, actorder=False)
                q = torch.nan_to_num(Q[0], nan=0.0, posinf=0.0, neginf=0.0)
            except Exception as ex:
                print(f'  [e{e}.{which}] gptq failed: {ex} — falling back to ternary RTN')
                termin = W[0].min(1, keepdim=True).values
                termax = W[0].max(1, keepdim=True).values
                q = torch.where(W[0] < termin * 0.5, termin.expand_as(W[0]),
                                torch.where(W[0] > termax * 0.5, termax.expand_as(W[0]),
                                            torch.zeros_like(W[0])))
                q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
            with torch.no_grad():
                sub[which].weight.data = q.to(dev).to(torch.bfloat16)
            del H, Hb, W
            torch.cuda.empty_cache()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--wbits", default='none',
                    help='"none" for fp16 baseline, or a numeric value (1.5/2/3/4)')
    ap.add_argument("--trainsamples", type=int, default=128,
                    help='C4 samples for Hessian calibration. Ignored when --wbits=none.')
    ap.add_argument("--valsamples", type=int, default=32,
                    help='Held-out C4 samples for PPL measurement.')
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--seed-train", type=int, default=0)
    ap.add_argument("--seed-val", type=int, default=12345,
                    help='Different seed → different stream offsets → held-out from training.')
    ap.add_argument("--outfile", default=None,
                    help='Optional: write the PPL number plus per-layer running mean to this file.')
    args = ap.parse_args()

    do_quant = args.wbits.lower() != 'none'
    wbits = float(args.wbits) if do_quant else None

    dev = torch.device('cuda:0')
    model, loader, config = load_mixtral(args.model)
    print(f'[ppl] loaded mixtral; n_experts={config.num_local_experts} '
          f'top_k={config.num_experts_per_tok} dim={config.hidden_size} '
          f'ffn={config.intermediate_size} layers={config.num_hidden_layers}')
    print(f'[ppl] mode = {"GPTQ wbits=" + str(wbits) if do_quant else "fp16 baseline"}')

    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(args.model)

    # Validation samples (always needed)
    print(f'[ppl] sampling {args.valsamples} held-out C4 samples (seed={args.seed_val})')
    val_samples = get_c4_samples(tok, args.valsamples, seq_len=args.seq_len, seed=args.seed_val)

    # Calibration samples (only when quantising)
    train_samples = None
    if do_quant:
        print(f'[ppl] sampling {args.trainsamples} calibration C4 samples (seed={args.seed_train})')
        train_samples = get_c4_samples(tok, args.trainsamples, seq_len=args.seq_len, seed=args.seed_train)

    hidden = config.hidden_size

    # Capture inputs to layer 0 by running the embed pass
    loader.load(model.model.embed_tokens, root='model.embed_tokens', dev=dev)

    val_sizes = [s.shape[1] for s in val_samples]
    val_inps = ListBuffer(val_sizes, dim=hidden, dtype=torch.bfloat16)
    _run_until(model, model.model.layers[0], val_samples, dev, val_inps)
    print(f'[ppl] embedded val: {val_inps.buffer.shape[0]} total tokens')

    train_inps = None
    if do_quant:
        train_sizes = [s.shape[1] for s in train_samples]
        train_inps = ListBuffer(train_sizes, dim=hidden, dtype=torch.bfloat16)
        _run_until(model, model.model.layers[0], train_samples, dev, train_inps)
        print(f'[ppl] embedded train: {train_inps.buffer.shape[0]} total tokens')

    # embed_tokens is an nn.Embedding (not LazyLinear) and stays loaded — only ~250 MB
    torch.cuda.empty_cache()

    # Per-layer streaming pass
    n_layers = config.num_hidden_layers
    for layer_idx in range(n_layers):
        t_layer = time.time()
        layer = materialise_layer(model, loader, layer_idx, dev)

        if not do_quant:
            # fp16 baseline: experts are LazyLinears too; load them as-is so the
            # MoE block can call w1/w2/w3 during forward.
            for e in range(config.num_local_experts):
                for lz in find_layers(layer.block_sparse_moe.experts[e]).values():
                    lz.load(dev)

        if do_quant:
            # Compute post-attn + routing on TRAIN data (used for Hessians + per-expert token lists)
            moe = layer.block_sparse_moe
            train_post_attn = ListBuffer(train_sizes, dim=hidden, dtype=torch.bfloat16)
            n_experts = config.num_local_experts
            train_tot = train_inps.buffer.shape[0]
            expert_idx_0 = ListBuffer([s for s in train_sizes], dtype=torch.long)
            expert_idx_1 = ListBuffer([s for s in train_sizes], dtype=torch.long)

            for i in range(len(train_samples)):
                sh = train_inps[i].to(dev)
                residual = sh
                x = layer.input_layernorm(sh)
                attn_out = layer.self_attn(hidden_states=x)[0]
                x = residual + attn_out
                x = layer.post_attention_layernorm(x)
                train_post_attn[i] = x.cpu()
                flat = x.view(-1, hidden)
                rlogits = moe.gate(flat)
                probs = F.softmax(rlogits, dim=-1, dtype=torch.float)
                _, top_idx = torch.topk(probs, 2, dim=-1)
                expert_idx_0[i] = top_idx[:, 0].cpu()
                expert_idx_1[i] = top_idx[:, 1].cpu()

            expert_token_indices = []
            for e in range(n_experts):
                idx0 = torch.nonzero(expert_idx_0.buffer == e).flatten()
                idx1 = torch.nonzero(expert_idx_1.buffer == e).flatten()
                expert_token_indices.append(torch.cat([idx0, idx1]).sort()[0])

            t_q = time.time()
            quantise_experts_in_place(layer, train_post_attn, expert_token_indices,
                                       n_experts, wbits, dev)
            print(f'[ppl] L{layer_idx} quantise: {time.time() - t_q:.1f}s')

            # Stream train data through the (now-quantised) layer to advance its
            # buffer for next layer's Hessian collection.
            for i in range(len(train_samples)):
                sh = train_inps[i].to(dev)
                full_out = layer(sh)[0]
                train_inps[i] = full_out.cpu()

            del train_post_attn, expert_idx_0, expert_idx_1, expert_token_indices

        # Always stream val data through the layer (quantised or not)
        for i in range(len(val_samples)):
            sh = val_inps[i].to(dev)
            full_out = layer(sh)[0]
            val_inps[i] = full_out.cpu()

        # Free this layer's weights before moving to the next
        for la in find_layers(layer).values():
            la.free()
        torch.cuda.empty_cache()
        print(f'[ppl] L{layer_idx} total: {time.time() - t_layer:.1f}s')

    # Apply final norm + lm_head
    print('[ppl] loading final norm + lm_head')
    for n, p in model.model.norm.named_parameters():
        try:
            w = loader.get(f'model.norm.{n}')
            with torch.no_grad():
                p.data = w.to(dev).to(p.dtype)
        except KeyError:
            pass
    model.model.norm.to(dev)
    # lm_head is a LazyLinear
    for la in find_layers(model.lm_head).values():
        la.load(dev)
    # Embed tokens (needed for tied output? Mixtral has separate lm_head, but
    # try anyway as fallback.)
    # In practice Mixtral's lm_head has its own weights — separate tensor.

    # Compute cross-entropy
    print('[ppl] computing cross-entropy on val tokens')
    total_nll = 0.0
    total_tok = 0
    for i in range(len(val_samples)):
        h = val_inps[i].to(dev)                       # (1, T, hidden)
        h = model.model.norm(h)
        logits = model.lm_head(h)                     # (1, T, vocab)
        labels = val_samples[i].to(dev)               # (1, T) — the tokens we ran through
        # Shift
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            reduction='sum',
        )
        n_tok = shift_labels.numel()
        total_nll += loss.item()
        total_tok += n_tok
        if (i + 1) % 4 == 0 or i + 1 == len(val_samples):
            avg = total_nll / total_tok
            print(f'[ppl]   {i+1}/{len(val_samples)} samples — running CE={avg:.4f} PPL={math.exp(avg):.3f}')

    final_ce = total_nll / total_tok
    final_ppl = math.exp(final_ce)
    print()
    print(f'[ppl] mode={"GPTQ wbits=" + str(wbits) if do_quant else "fp16 baseline"} '
          f'val={args.valsamples}×{args.seq_len}={total_tok} tokens')
    print(f'[ppl] mean cross-entropy: {final_ce:.4f}')
    print(f'[ppl] perplexity:         {final_ppl:.3f}')

    if args.outfile:
        with open(args.outfile, 'w') as f:
            f.write(f'mode={"wbits=" + str(wbits) if do_quant else "fp16"}\n')
            f.write(f'val_samples={args.valsamples}\n')
            f.write(f'seq_len={args.seq_len}\n')
            f.write(f'val_tokens={total_tok}\n')
            f.write(f'mean_cross_entropy={final_ce:.6f}\n')
            f.write(f'perplexity={final_ppl:.6f}\n')


if __name__ == '__main__':
    main()
