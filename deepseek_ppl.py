"""End-to-end perplexity for DeepSeek-V2 / V3, with optional GPTQ in-stream.

Same per-layer streaming pattern as mixtral_ppl.py, adapted for DeepSeek-V2/V3:
  - 27 layers; first `first_k_dense_replace` layers are dense (one MLP, no experts)
  - MoE layers have 64 routed experts + 2 shared experts (V2-Lite)
  - Top-6 of 64 routing instead of Mixtral's top-2 of 8
  - Expert sub-matrices named `gate_proj` / `up_proj` / `down_proj`
    (analogues of Mixtral's w1 / w3 / w2)
  - Quantises only the *routed* experts. Dense layer 0's MLP and the always-on
    shared experts stay at fp16 (the QMoE codec is for routed experts; that's
    the most charitable "is this architecture compressible" reading).

Usage:
  python deepseek_ppl.py /path/to/DeepSeek-V2-Lite \
      --wbits 1.5 --trainsamples 128 --valsamples 32 --seq-len 2048
"""

import argparse
import importlib.util
import math
import os
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mixtral import (
    ShardLoader, LazyLinear, find_layers, ListBuffer, _run_until,
    get_c4_samples,
)
from gptq import batch_gptq, hessian
from quant import Quantizer


def load_deepseek(model_path):
    """Load DeepSeek-V2/V3 with LazyLinear placeholders.

    Uses AutoModelForCausalLM.from_config(trust_remote_code=True) which consults
    config.auto_map and loads the modeling class from the cached
    transformers_modules dir, where relative imports resolve correctly.
    """
    import json

    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    index = {k: os.path.join(model_path, v) for k, v in idx['weight_map'].items()}

    config = transformers.AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.use_cache = False

    # Monkey-patch nn.Linear → LazyLinear during instantiation
    original_linear = nn.Linear
    setattr(nn, 'Linear', LazyLinear)
    try:
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        with transformers.modeling_utils.no_init_weights():
            model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        torch.set_default_dtype(default_dtype)
    finally:
        setattr(nn, 'Linear', original_linear)

    loader = ShardLoader(index)
    for layername, lazy in find_layers(model).items():
        lazy.set_resources(layername, loader)

    model.eval()
    return model, loader, config


def is_moe_layer(layer):
    """V2/V3 layers expose self.mlp; if it has .experts attribute it's a routed MoE layer."""
    return hasattr(layer.mlp, 'experts')


def make_causal_mask(seq_len, dtype, dev):
    """Build the (1, 1, T, T) additive causal mask V2's attention requires."""
    mask = torch.full((seq_len, seq_len), float('-inf'), dtype=dtype, device=dev).triu(1)
    return mask.unsqueeze(0).unsqueeze(0)


def make_position_ids(seq_len, dev):
    return torch.arange(seq_len, device=dev).unsqueeze(0)


def install_lazy_moe_infer(layer, dev):
    """Monkey-patch a layer's MoE block to load each expert JIT during moe_infer.

    Default moe_infer assumes all experts are GPU-resident. For DeepSeek-V3
    (256 experts/layer × ~88 MB = 22.5 GB) that overflows a 24 GB 4090.
    This wrapper loads each expert immediately before its forward and frees
    immediately after, keeping VRAM bounded to one expert at a time."""
    mlp = layer.mlp
    if not hasattr(mlp, 'moe_infer'):
        return  # not a MoE layer

    @torch.no_grad()
    def lazy_moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0).cpu().numpy()
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + int(num_tokens)
            if num_tokens == 0:
                continue
            expert = self.experts[i]
            # Load expert JIT
            lazies = list(find_layers(expert).values())
            for lz in lazies:
                lz.load(dev)
            try:
                tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
                expert_out = expert(tokens_for_this_expert)
                outputs.append(expert_out)
            finally:
                for lz in lazies:
                    lz.free()
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0)
        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out

    import types
    mlp.moe_infer = types.MethodType(lazy_moe_infer, mlp)


@torch.no_grad()
def materialise_layer(model, loader, layer_idx, dev):
    """Load all weights for layer `layer_idx` onto `dev`."""
    layer = model.model.layers[layer_idx]
    non_expert_lazys = [v for k, v in find_layers(layer).items() if '.experts.' not in k]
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
def quantise_routed_experts(layer, post_attn, expert_token_indices, n_experts, wbits, dev,
                             chunk_size=4):
    """Per-routed-expert GPTQ at `wbits`, replacing weights in bf16 in place.

    Mini-batched across experts: processes `chunk_size` experts at a time. For
    each chunk:
      1. For each expert in chunk: load weights, register hooks on its 3
         matrices, run one forward pass on its routed tokens (gives all 3 H).
         Stash H_gate, H_up, H_down on GPU. Free expert's GPU linear.
      2. Stack the chunk's gate+up weights+Hessians (2 × chunk_size matrices,
         all same shape) → ONE batched GPTQ call.
      3. Stack the chunk's down weights+Hessians (chunk_size matrices) →
         second batched GPTQ call.
      4. Write quantised weights back into experts; update CPU caches.
    Step 2/3 give batch sizes of 16/8 respectively for V3's default chunk=8,
    pushing GPU utilization much higher than the per-expert (batch=2/1) path."""
    experts = layer.mlp.experts
    max_tok = 32768

    def _hook_factory(store):
        def _hook(m, inp, out):
            h = hessian(inp[0].data, baseline=False)
            store[0] = h if store[0] is None else store[0] + h
        return _hook

    def _zero_H(in_features):
        return torch.zeros(in_features, in_features, device=dev, dtype=torch.float)

    def _ternary_rtn(W):
        termin = W.min(1, keepdim=True).values
        termax = W.max(1, keepdim=True).values
        q = torch.where(W < termin * 0.5, termin.expand_as(W),
                        torch.where(W > termax * 0.5, termax.expand_as(W), torch.zeros_like(W)))
        return torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

    e = 0
    while e < n_experts:
        chunk = list(range(e, min(e + chunk_size, n_experts)))

        # Phase 1: collect Hessians + original weights for the whole chunk.
        chunk_data = []  # list of dicts: {gate, up, down weights and Hessians}
        for ce in chunk:
            for lz in find_layers(experts[ce]).values():
                lz.load(dev)
            expert = experts[ce]
            sub = {
                'gate_proj': expert.gate_proj.linear,
                'up_proj':   expert.up_proj.linear,
                'down_proj': expert.down_proj.linear,
            }
            toks = expert_token_indices[ce]
            if toks.numel() > max_tok:
                sel = toks[torch.randperm(toks.numel(), device='cpu')[:max_tok]]
            elif toks.numel() == 0:
                sel = None
            else:
                sel = toks

            stores = {w: [None] for w in ('gate_proj', 'up_proj', 'down_proj')}
            handles = [sub[w].register_forward_hook(_hook_factory(stores[w]))
                       for w in ('gate_proj', 'up_proj', 'down_proj')]
            if sel is not None:
                expert(post_attn.buffer[sel].to(dev))
            for h in handles:
                h.remove()

            # Stash weights (snapshot — they'll be overwritten with quantised below)
            # and Hessians for this expert. Free the GPU linears now: weights
            # we need are already captured in chunk_data[ce]['W_*'].
            chunk_data.append({
                'idx': ce,
                'W_gate':  sub['gate_proj'].weight.data.clone(),
                'W_up':    sub['up_proj'].weight.data.clone(),
                'W_down':  sub['down_proj'].weight.data.clone(),
                'H_gate':  stores['gate_proj'][0] if stores['gate_proj'][0] is not None else _zero_H(sub['gate_proj'].in_features),
                'H_up':    stores['up_proj'][0]   if stores['up_proj'][0]   is not None else _zero_H(sub['up_proj'].in_features),
                'H_down':  stores['down_proj'][0] if stores['down_proj'][0] is not None else _zero_H(sub['down_proj'].in_features),
            })
            for lz in find_layers(experts[ce]).values():
                lz.free()

        # Phase 2: batched GPTQ across the chunk for gate+up (same shape).
        # Free originals immediately after stacking to avoid 2× memory.
        quantizer = Quantizer()
        quantizer.configure(wbits, sym=False)
        Ws_gu = torch.stack([d[w] for d in chunk_data for w in ('W_gate', 'W_up')], dim=0)
        Hs_gu = torch.stack([d[w] for d in chunk_data for w in ('H_gate', 'H_up')], dim=0)
        for d in chunk_data:
            del d['W_gate'], d['W_up'], d['H_gate'], d['H_up']
        torch.cuda.empty_cache()
        try:
            Q_gu = batch_gptq(Ws_gu, Hs_gu, quantizer, percdamp=0.01, groupsize=-1, actorder=False)
            qs_gu = [torch.nan_to_num(Q_gu[i], nan=0.0, posinf=0.0, neginf=0.0)
                     for i in range(Ws_gu.shape[0])]
        except Exception as ex:
            print(f'  chunk {chunk} gate+up batched gptq failed: {ex} — ternary RTN fallback')
            qs_gu = [_ternary_rtn(Ws_gu[i]) for i in range(Ws_gu.shape[0])]
        del Ws_gu, Hs_gu
        torch.cuda.empty_cache()

        # Phase 3: batched GPTQ across the chunk for down (different shape).
        Ws_d = torch.stack([d['W_down'] for d in chunk_data], dim=0)
        Hs_d = torch.stack([d['H_down'] for d in chunk_data], dim=0)
        for d in chunk_data:
            del d['W_down'], d['H_down']
        torch.cuda.empty_cache()
        try:
            Q_d = batch_gptq(Ws_d, Hs_d, quantizer, percdamp=0.01, groupsize=-1, actorder=False)
            qs_d = [torch.nan_to_num(Q_d[i], nan=0.0, posinf=0.0, neginf=0.0)
                    for i in range(Ws_d.shape[0])]
        except Exception as ex:
            print(f'  chunk {chunk} down batched gptq failed: {ex} — ternary RTN fallback')
            qs_d = [_ternary_rtn(Ws_d[i]) for i in range(Ws_d.shape[0])]
        del Ws_d, Hs_d
        torch.cuda.empty_cache()

        # Phase 4: write back. qs_gu has chunk_size × 2 entries interleaved
        # [gate_0, up_0, gate_1, up_1, ...]; qs_d has chunk_size entries.
        for i, d in enumerate(chunk_data):
            ce = d['idx']
            expert = experts[ce]
            for which, q in zip(('gate_proj', 'up_proj', 'down_proj'),
                                (qs_gu[2*i], qs_gu[2*i+1], qs_d[i])):
                q_bf16 = q.to(dev).to(torch.bfloat16)
                lz_outer = getattr(expert, which)
                if hasattr(lz_outer, '_cached_weight'):
                    lz_outer._cached_weight = q_bf16.detach().to('cpu', non_blocking=True).contiguous()
                # Don't keep .linear loaded — lazy_moe_infer will reconstruct
                # from _cached_weight on demand during the train/val forward.

        del chunk_data
        torch.cuda.empty_cache()
        e += chunk_size


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--wbits", default='none')
    ap.add_argument("--trainsamples", type=int, default=128)
    ap.add_argument("--valsamples", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--seed-train", type=int, default=0)
    ap.add_argument("--seed-val", type=int, default=12345)
    ap.add_argument("--outfile", default=None)
    args = ap.parse_args()

    do_quant = args.wbits.lower() != 'none'
    wbits = float(args.wbits) if do_quant else None

    dev = torch.device('cuda:0')
    model, loader, config = load_deepseek(args.model)
    n_layers = config.num_hidden_layers
    first_dense = getattr(config, 'first_k_dense_replace', 0)
    n_routed = config.n_routed_experts
    top_k = config.num_experts_per_tok
    print(f'[ppl] loaded deepseek; layers={n_layers} first_dense={first_dense} '
          f'n_routed={n_routed} top_k={top_k} dim={config.hidden_size} '
          f'moe_inter={config.moe_intermediate_size}')
    print(f'[ppl] mode = {"GPTQ wbits=" + str(wbits) if do_quant else "fp16 baseline"}')

    tok = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print(f'[ppl] sampling {args.valsamples} held-out C4 samples (seed={args.seed_val})')
    val_samples = get_c4_samples(tok, args.valsamples, seq_len=args.seq_len, seed=args.seed_val)

    train_samples = None
    if do_quant:
        print(f'[ppl] sampling {args.trainsamples} calibration C4 samples (seed={args.seed_train})')
        train_samples = get_c4_samples(tok, args.trainsamples, seq_len=args.seq_len, seed=args.seed_train)

    hidden = config.hidden_size

    # Embed pass to capture inputs to layer 0
    loader.load(model.model.embed_tokens, root='model.embed_tokens', dev=dev)
    val_sizes = [s.shape[1] for s in val_samples]
    val_inps = ListBuffer(val_sizes, dim=hidden, dtype=torch.bfloat16)
    _run_until(model, model.model.layers[0], val_samples, dev, val_inps)
    print(f'[ppl] embedded val: {val_inps.buffer.shape[0]} tokens')

    train_inps = None
    if do_quant:
        train_sizes = [s.shape[1] for s in train_samples]
        train_inps = ListBuffer(train_sizes, dim=hidden, dtype=torch.bfloat16)
        _run_until(model, model.model.layers[0], train_samples, dev, train_inps)
        print(f'[ppl] embedded train: {train_inps.buffer.shape[0]} tokens')
    torch.cuda.empty_cache()

    for layer_idx in range(n_layers):
        t_layer = time.time()
        layer = materialise_layer(model, loader, layer_idx, dev)
        moe_layer = is_moe_layer(layer)
        sys.stdout.flush()

        # Per-layer load policy: for big-MoE layers (V3's 256 experts × 88 MB =
        # 22.5 GB, OOM on a 24 GB card) load routed experts JIT in moe_infer
        # using a CPU bf16 cache (one-time fp8 dequant per layer); for small-MoE
        # layers (V2-Lite's 64 experts) preload directly to GPU.
        use_lazy_experts = moe_layer and len(layer.mlp.experts) > 128
        expert_lazies_for_cache = []
        for name, lz in find_layers(layer).items():
            if use_lazy_experts and '.experts.' in name:
                expert_lazies_for_cache.append(lz)
                continue
            if not hasattr(lz, 'linear'):
                lz.load(dev)
        if use_lazy_experts:
            # One-time fp8→bf16 dequant per layer; cache on CPU. Subsequent
            # lazy_moe_infer loads copy from this cache instead of re-running
            # fp8 dequant per call.
            t_cache = time.time()
            for lz in expert_lazies_for_cache:
                lz.cache_to_cpu(dev)
            torch.cuda.empty_cache()
            print(f'[ppl] L{layer_idx} expert cache→cpu: {time.time() - t_cache:.1f}s '
                  f'({len(expert_lazies_for_cache)} matrices)')
            install_lazy_moe_infer(layer, dev)

        if do_quant and moe_layer:
            # Compute post-attn input + top-K routing on TRAIN data
            mlp = layer.mlp
            train_post_attn = ListBuffer(train_sizes, dim=hidden, dtype=torch.bfloat16)
            # Per-pick expert index buffers (one per top_k slot, so we don't need
            # to materialise the (tokens, top_k) matrix in CPU long-term)
            picks = [ListBuffer([s for s in train_sizes], dtype=torch.long) for _ in range(top_k)]

            for i in range(len(train_samples)):
                sh = train_inps[i].to(dev)
                T = sh.shape[1]
                amask = make_causal_mask(T, sh.dtype, dev)
                pids = make_position_ids(T, dev)
                residual = sh
                x = layer.input_layernorm(sh)
                attn_out = layer.self_attn(hidden_states=x, attention_mask=amask, position_ids=pids)[0]
                x = residual + attn_out
                x = layer.post_attention_layernorm(x)
                train_post_attn[i] = x.cpu()
                # Use the actual gate module — handles V2's greedy-softmax and
                # V3's noaux_tc-sigmoid-grouped routing uniformly. Returns
                # (topk_idx, topk_weight) for V3 or (topk_idx, topk_weight, aux)
                # for V2; we only need topk_idx of shape (tokens, top_k).
                gate_out = mlp.gate(x)
                topk_idx = gate_out[0]  # (tokens, top_k)
                for k_slot in range(top_k):
                    picks[k_slot][i] = topk_idx[:, k_slot].cpu()

            # Per-expert: union of all token-positions where that expert was a pick
            expert_token_indices = []
            for e in range(n_routed):
                idxs = []
                for k_slot in range(top_k):
                    idxs.append(torch.nonzero(picks[k_slot].buffer == e).flatten())
                if idxs:
                    expert_token_indices.append(torch.cat(idxs).sort()[0])
                else:
                    expert_token_indices.append(torch.empty(0, dtype=torch.long))

            t_q = time.time()
            quantise_routed_experts(layer, train_post_attn, expert_token_indices,
                                     n_routed, wbits, dev)
            print(f'[ppl] L{layer_idx} quantise: {time.time() - t_q:.1f}s')

            # Stream train data through (now-quantised) layer
            for i in range(len(train_samples)):
                sh = train_inps[i].to(dev)
                T = sh.shape[1]
                amask = make_causal_mask(T, sh.dtype, dev)
                pids = make_position_ids(T, dev)
                full_out = layer(sh, attention_mask=amask, position_ids=pids)[0]
                train_inps[i] = full_out.cpu()

            del train_post_attn, picks, expert_token_indices

        elif do_quant and not moe_layer:
            # Dense layer (e.g. layer 0): leave at fp16; just advance train activations
            for i in range(len(train_samples)):
                sh = train_inps[i].to(dev)
                T = sh.shape[1]
                amask = make_causal_mask(T, sh.dtype, dev)
                pids = make_position_ids(T, dev)
                full_out = layer(sh, attention_mask=amask, position_ids=pids)[0]
                train_inps[i] = full_out.cpu()

        # Stream val data through the layer, in batches to share expert loads
        # across multiple samples per moe_infer call (key V3 perf optimisation).
        # Batch size is also constrained by attention memory: for V3
        # (hidden=7168, ~128 heads), (batch × heads × seq²) attention scores
        # alone hit 70 GB at batch=32 seq=2048. Cap at 2 for large models.
        large_model = config.hidden_size >= 4096
        val_batch_size = 2 if large_model else len(val_samples)
        i = 0
        while i < len(val_samples):
            j = min(i + val_batch_size, len(val_samples))
            sh = torch.cat([val_inps[k] for k in range(i, j)], dim=0).to(dev)
            T = sh.shape[1]
            amask = make_causal_mask(T, sh.dtype, dev).expand(sh.shape[0], 1, T, T)
            pids = make_position_ids(T, dev).expand(sh.shape[0], T)
            full_out = layer(sh, attention_mask=amask, position_ids=pids)[0]
            for k in range(i, j):
                val_inps[k] = full_out[k-i:k-i+1].cpu()
            del full_out, sh, amask, pids
            i = j

        # Free layer weights + expert CPU cache
        for la in find_layers(layer).values():
            la.free()
        if use_lazy_experts:
            for lz in expert_lazies_for_cache:
                lz.drop_cache()
        torch.cuda.empty_cache()
        kind = 'MoE' if moe_layer else 'dense'
        print(f'[ppl] L{layer_idx} ({kind}) total: {time.time() - t_layer:.1f}s')

    print('[ppl] loading final norm + lm_head')
    for n, p in model.model.norm.named_parameters():
        try:
            w = loader.get(f'model.norm.{n}')
            with torch.no_grad():
                p.data = w.to(dev).to(p.dtype)
        except KeyError:
            pass
    model.model.norm.to(dev)
    for la in find_layers(model.lm_head).values():
        la.load(dev)

    print('[ppl] computing cross-entropy on val tokens')
    total_nll = 0.0
    total_tok = 0
    for i in range(len(val_samples)):
        h = val_inps[i].to(dev)
        h = model.model.norm(h)
        logits = model.lm_head(h)
        labels = val_samples[i].to(dev)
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
