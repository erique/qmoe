# QMoE ternary quantization for Mixtral-8x7B-Instruct (and similar Mixtral MoE models).
#
# Port of `switch.py` to a decoder-only Mixtral architecture:
#   - MixtralDecoderLayer (self-attn + SwiGLU MoE)
#   - Top-2 routing instead of top-1
#   - Three matrices per expert (w1, w2, w3) vs Switch's two (wi, wo)
#
# Reuses qmoe/gptq.py (batch_gptq, Quantizer) and qmoe/sub1.py
# (Sub1Linear.make, Sub1CheckpointManager) verbatim.
#
# Output layout:
#   save_dir/
#     config.json
#     noexp.pt              # non-expert weights (bf16)
#     exp{NN}.pt            # one file per decoder layer; holds that layer's 8 experts' w1/w2/w3 compressed
#     sizes.pt              # {expert_prefix.w{1,2,3}: w_comp.numel()}
#
# Usage:
#   python mixtral.py /path/to/Mixtral-8x7B-Instruct-v0.1 \
#       --wbits 1.5 --trainsamples 10000 --save output/Mixtral-8x7B-Instruct-qmoe
#
# The single-layer test path:
#   python mixtral.py /path/to/Mixtral... --wbits 1.5 --trainsamples 2000 \
#       --save output/mixtral-layer0 --single-layer 0


import argparse
import collections
import json
import os
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datautils import set_seed
from gptq import batch_gptq, hessian
from quant import Quantizer


# -----------------------------------------------------------------------------
# Lazy loading + ShardLoader (copied from switch.py; works for any HF model).
# -----------------------------------------------------------------------------

def _dequant_fp8_block(w_fp8, scale_inv, block=128):
    """Block-wise fp8 dequantization (DeepSeek-V3 style):
    bf16_weight[i,j] = fp8_weight[i,j].float() * scale_inv[i//block, j//block]
    scale_inv shape: (ceil(out/block), ceil(in/block))."""
    out, inp = w_fp8.shape
    scale_full = scale_inv.repeat_interleave(block, 0).repeat_interleave(block, 1)
    scale_full = scale_full[:out, :inp]
    return (w_fp8.float() * scale_full).to(torch.bfloat16)


class ShardLoader:
    """Memory manager for lazily loading weights from HF safetensors shards.

    Auto-dequantizes DeepSeek-V3 fp8 block-quantised weights on-the-fly when
    a matching `.weight_scale_inv` tensor exists in the index. Non-fp8 tensors
    pass through unchanged."""

    def __init__(self, index, max_shards=5):
        self.index = index                  # dict: tensor_name -> shard_file_path
        self.loaded = collections.OrderedDict()
        self.max_shards = max_shards

    def _load_shard(self, shard):
        from safetensors.torch import load_file
        if shard not in self.loaded:
            self.loaded[shard] = load_file(shard)
            if len(self.loaded) > self.max_shards:
                self.loaded.popitem(last=False)
        return self.loaded[shard]

    def get(self, name, dev=None):
        """Fetch tensor `name`. If it's an fp8 block-quantised weight, dequantise
        to bf16 (on `dev` if provided, else on CPU). Non-fp8 tensors pass through."""
        shard = self.index[name]
        t = self._load_shard(shard)[name]
        fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2) if hasattr(torch, 'float8_e4m3fn') else ()
        if t.dtype in fp8_dtypes and name.endswith('.weight'):
            scale_key = name[:-len('.weight')] + '.weight_scale_inv'
            if scale_key in self.index:
                scale = self._load_shard(self.index[scale_key])[scale_key]
                if dev is not None:
                    t = t.to(dev)
                    scale = scale.to(dev)
                t = _dequant_fp8_block(t, scale)
        return t

    def load(self, module, root='', dev=None):
        sd = module.state_dict()
        for name in sd:
            key = (root + '.' + name) if root else name
            sd[name] = self.get(key, dev=dev)  # propagate dev so fp8 dequant runs on GPU
        module.load_state_dict(sd)
        if dev is not None:
            module.to(dev)


class LazyLinear(nn.Module):
    """Linear layer whose weights get loaded explicitly via `load()`."""

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        self._in_features = in_features
        self._out_features = out_features
        self._bias = bias
        self._device = device
        # Capture the effective default dtype at construction time so we get
        # bf16 when the model is built under torch.set_default_dtype(bf16).
        self._dtype = dtype if dtype is not None else torch.get_default_dtype()
        self.weight = None  # Mixtral forward code reads .weight via its submodule

    def set_resources(self, name, loader):
        self.name = name
        self.loader = loader

    def load(self, dev):
        if hasattr(self, '_cached_weight'):
            # Fast path: bypass nn.Linear's kaiming_uniform_ init (~30ms per call
            # for 14M weights). Construct the module without running its
            # __init__, then attach the cached tensor as a Parameter directly.
            self.linear = nn.Linear.__new__(nn.Linear)
            nn.Module.__init__(self.linear)
            self.linear.in_features = self._in_features
            self.linear.out_features = self._out_features
            self.linear.weight = nn.Parameter(self._cached_weight.to(dev, non_blocking=True))
            if self._bias and self._cached_bias is not None:
                self.linear.bias = nn.Parameter(self._cached_bias.to(dev, non_blocking=True))
            else:
                self.linear.register_parameter('bias', None)
        else:
            self.linear = nn.Linear(
                self._in_features, self._out_features, self._bias, dtype=self._dtype
            )
            self.loader.load(self.linear, root=self.name, dev=dev)

    def cache_to_cpu(self, dev):
        """One-time: fetch weights via loader (fp8 dequant on `dev`), snapshot to
        CPU bf16. Subsequent .load(dev) copies from cache, skipping fp8 dequant.

        Bypasses nn.Linear construction (which runs kaiming_uniform_ on 14M
        elements — ~30ms per call on CPU); fetches tensors directly via
        loader.get() and only materialises a real nn.Linear in .load()."""
        if hasattr(self, '_cached_weight'):
            return
        w = self.loader.get(self.name + '.weight', dev=dev)
        self._cached_weight = w.to(self._dtype).to('cpu', non_blocking=True).contiguous()
        if self._bias:
            try:
                b = self.loader.get(self.name + '.bias', dev=dev)
                self._cached_bias = b.to(self._dtype).to('cpu', non_blocking=True).contiguous()
            except KeyError:
                self._cached_bias = None
        else:
            self._cached_bias = None

    def free(self):
        if hasattr(self, 'linear'):
            del self.linear

    def drop_cache(self):
        if hasattr(self, '_cached_weight'):
            del self._cached_weight
        if hasattr(self, '_cached_bias'):
            del self._cached_bias

    def forward(self, inp):
        return self.linear(inp)


def find_layers(module, layers=[LazyLinear], name=''):
    """Recursively find all instances of `layers` (LazyLinear) in a module."""
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


class LazyLoad:
    """Context manager: load a set of LazyLinears on entry, free on exit."""
    def __init__(self, lazys, dev):
        self.lazys = lazys
        self.dev = dev

    def __enter__(self):
        for lazy in self.lazys:
            lazy.load(self.dev)

    def __exit__(self, *args):
        for lazy in self.lazys:
            lazy.free()


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------

def load_mixtral(model_path):
    """Load Mixtral config and construct an empty lazy model.

    Returns: (model, loader).

    The model has LazyLinear placeholders for every nn.Linear; weights are
    materialised on demand via `loader.load(module)`.
    """
    # Parse safetensors sharding index
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    # index maps tensor_name -> shard basename; resolve to absolute paths
    index = {
        k: os.path.join(model_path, v) for k, v in idx['weight_map'].items()
    }

    # Monkey-patch nn.Linear → LazyLinear while instantiating the model
    original_linear = nn.Linear
    setattr(nn, 'Linear', LazyLinear)
    try:
        config = transformers.MixtralConfig.from_pretrained(model_path)
        config.use_cache = False  # avoid extra memory
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        with transformers.modeling_utils.no_init_weights():
            model = transformers.MixtralForCausalLM(config)
        torch.set_default_dtype(default_dtype)
    finally:
        setattr(nn, 'Linear', original_linear)

    # Wire up the LazyLinears with their tensor names
    loader = ShardLoader(index)
    for layername, lazy in find_layers(model).items():
        lazy.set_resources(layername, loader)

    model.eval()
    return model, loader, config


# -----------------------------------------------------------------------------
# Calibration dataset
# -----------------------------------------------------------------------------

def get_c4_samples(tokenizer, n_samples, seq_len=2048, seed=0):
    """Load n_samples sequences of length seq_len from C4."""
    from datasets import load_dataset
    import random
    random.seed(seed)
    ds = load_dataset('allenai/c4', 'en', split='train', streaming=True)
    samples = []
    it = iter(ds)
    attempts = 0
    while len(samples) < n_samples and attempts < n_samples * 50:
        item = next(it)
        ids = tokenizer.encode(item['text'], return_tensors='pt')
        if ids.shape[1] >= seq_len:
            start = random.randint(0, ids.shape[1] - seq_len)
            samples.append(ids[:, start:start + seq_len])
            if len(samples) % 50 == 0:
                print(f"  [c4] collected {len(samples)}/{n_samples}")
        attempts += 1
    if len(samples) < n_samples:
        print(f"  [c4] warning: only got {len(samples)}/{n_samples} (short streams)")
    return samples


# -----------------------------------------------------------------------------
# Per-layer calibration & quantisation
# -----------------------------------------------------------------------------

def _run_until(model, stop_layer, input_ids_list, dev, outs):
    """Forward each input through the model, capturing what arrives at stop_layer."""
    cache = {'i': 0}

    class StopInference(Exception):
        pass

    def new_forward(self, *args, **kwargs):
        # The first positional arg is hidden_states at the decoder layer boundary
        outs[cache['i']] = args[0].detach().cpu()
        cache['i'] += 1
        raise StopInference

    original = stop_layer.forward
    stop_layer.forward = types.MethodType(new_forward, stop_layer)
    for ids in input_ids_list:
        try:
            model(ids.to(dev))
        except StopInference:
            pass
    stop_layer.forward = original


class ListBuffer:
    """Contiguous flat buffer with per-sample slicing (matches switch.py semantics)."""
    def __init__(self, sizes, dim=None, dtype=None, dev=None):
        self.slices = []
        tot = 0
        for s in sizes:
            self.slices.append((tot, tot + s))
            tot += s
        shape = (tot, dim) if dim else (tot,)
        self.buffer = torch.empty(shape, dtype=dtype, device=dev)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, i):
        lo, hi = self.slices[i]
        return self.buffer[lo:hi].unsqueeze(0)

    def __setitem__(self, i, value):
        lo, hi = self.slices[i]
        self.buffer[lo:hi] = value.squeeze(0)


@torch.no_grad()
def quantize_mixtral(model, loader, config, calibration_samples, save_dir,
                     wbits=1.5, trainsamples=None, percdamp=0.01, groupsize=-1,
                     actorder=False, dev='cuda', single_layer=None, par_exp=4):
    """Main quantisation loop: layer by layer, calibrate & compress.

    par_exp: number of experts to load & process in parallel (memory trade-off).
    single_layer: if not None, only quantise that layer index (for Gate G1 proof).
    """
    from sub1 import Sub1CheckpointManager

    n_samples = len(calibration_samples)
    if trainsamples is None:
        trainsamples = n_samples

    # Embedding must be resident for the embed pass
    loader.load(model.model.embed_tokens, root='model.embed_tokens', dev=dev)

    # Capture the input to layer 0
    sizes = [s.shape[1] for s in calibration_samples]
    inps = ListBuffer(sizes, dim=config.hidden_size, dtype=torch.bfloat16)
    _run_until(model, model.model.layers[0], calibration_samples, dev, inps)

    # Prepare checkpoint manager
    ckpt = None
    if save_dir:
        ckpt = _MixtralCheckpointer(save_dir, config, model_path=None)
        # Seed noexp.pt with embeddings + final norm + lm_head — done after we
        # finish all layers (we load each non-expert tensor on demand below).

    layers_to_run = [single_layer] if single_layer is not None else list(range(config.num_hidden_layers))
    print(f"[mixtral] quantising layers: {layers_to_run}")

    for layer_idx in layers_to_run:
        t_layer = time.time()
        layer = model.model.layers[layer_idx]
        # Load non-expert lazy linears inside the layer (attn qkvo, moegate).
        # Experts are loaded per-batch in step 3.
        non_expert_lazys = [v for k, v in find_layers(layer).items() if 'experts.' not in k]
        for lz in non_expert_lazys:
            lz.load(dev)
        # Load RMSNorm params (and anything else that's a live nn.Parameter needing weights)
        for n, p in layer.named_parameters():
            # Skip params inside LazyLinears (they handle themselves)
            if '.linear.' in n:
                continue
            tensor_name = f'model.layers.{layer_idx}.{n}'
            try:
                w = loader.get(tensor_name)
                with torch.no_grad():
                    p.data = w.to(dev).to(p.dtype)
            except KeyError:
                pass
        # Move any non-Parameter buffers (rotary cos/sin caches, etc.) to dev
        layer.to(dev)

        moe = layer.block_sparse_moe
        experts = moe.experts                           # ModuleList[MixtralBlockSparseTop2MLP]
        n_experts = len(experts)
        hidden_size = config.hidden_size
        ffn_dim = config.intermediate_size

        # --- Step 1: for each calibration sample, run attention + post-layernorm
        #     up to (but not entering) the MoE. Get the pre-MoE activations.
        post_attn = ListBuffer(sizes, dim=hidden_size, dtype=torch.bfloat16)

        def compute_post_attn(sample_hidden):
            """Run self-attn + residual + post_attention_layernorm, returning input to mlp."""
            # Mirror MixtralDecoderLayer.forward up to the mlp call.
            residual = sample_hidden
            x = layer.input_layernorm(sample_hidden)
            attn_out = layer.self_attn(hidden_states=x)[0]
            x = residual + attn_out
            residual = x
            x = layer.post_attention_layernorm(x)
            return x, residual

        # Also build the router logits + expert index + routing weights for each token
        sizes_flat = [s for s in sizes]
        expert_index_0 = ListBuffer(sizes_flat, dtype=torch.long)     # top-1 pick
        expert_index_1 = ListBuffer(sizes_flat, dtype=torch.long)     # top-2 pick
        rw_0 = ListBuffer(sizes_flat, dtype=torch.bfloat16, dev=dev)  # weight for top-1 pick
        rw_1 = ListBuffer(sizes_flat, dtype=torch.bfloat16, dev=dev)

        for i in range(n_samples):
            sh = inps[i].to(dev)
            mlp_input, residual = compute_post_attn(sh)
            post_attn[i] = mlp_input.cpu()
            # Router: MixtralSparseMoeBlock-style
            flat = mlp_input.view(-1, hidden_size)
            rlogits = moe.gate(flat)                              # (tok, n_experts)
            probs = F.softmax(rlogits, dim=-1, dtype=torch.float)
            top_w, top_idx = torch.topk(probs, 2, dim=-1)
            top_w /= top_w.sum(dim=-1, keepdim=True)
            top_w = top_w.to(torch.bfloat16)
            # Flatten to per-token entries
            expert_index_0[i] = top_idx[:, 0].cpu()
            expert_index_1[i] = top_idx[:, 1].cpu()
            rw_0.buffer[rw_0.slices[i][0]:rw_0.slices[i][1]] = top_w[:, 0]
            rw_1.buffer[rw_1.slices[i][0]:rw_1.slices[i][1]] = top_w[:, 1]
            # also save residual for later write-back: we'll regenerate after quantisation

        torch.cuda.synchronize()
        print(f'[L{layer_idx}] post-attn + routing: {time.time() - t_layer:.1f}s')

        # --- Step 2: for each expert, collect per-expert inputs from training tokens only
        train_tok_end = inps.slices[trainsamples - 1][1]  # first trainsamples of the flat buffer

        # For each expert, gather the indices of tokens routed to it (top-1 OR top-2)
        t_exp = time.time()
        expert_token_indices = []
        for e in range(n_experts):
            idx0 = torch.nonzero(expert_index_0.buffer[:train_tok_end] == e).flatten()
            idx1 = torch.nonzero(expert_index_1.buffer[:train_tok_end] == e).flatten()
            # tokens where this expert is top-1 OR top-2
            expert_token_indices.append(torch.cat([idx0, idx1]).sort()[0])

        # --- Step 3: per expert, per matrix: collect Hessian, quantise, save, free.
        # Memory per matrix: H=(in,in)fp32, W=(out,in)bf16. At Mixtral scale w2's
        # H is 14336²×4=800 MB. We stream one matrix at a time — no cross-expert
        # stacking — to fit in 24 GB VRAM.
        quantised_experts = []  # holds the quantised nn.Linear trios for save
        for e in range(n_experts):
            t_e = time.time()
            expert_lazys = list(find_layers(experts[e]).values())
            for lz in expert_lazys:
                lz.load(dev)
            expert = experts[e]
            sub = {'w1': expert.w1.linear, 'w2': expert.w2.linear, 'w3': expert.w3.linear}

            # Collect tokens routed to this expert (top-1 OR top-2)
            toks = expert_token_indices[e]
            max_tok = 32768  # need >> matrix column count for well-conditioned H
            if toks.numel() > max_tok:
                sel = toks[torch.randperm(toks.numel(), device='cpu')[:max_tok]]
            elif toks.numel() == 0:
                sel = None
            else:
                sel = toks

            quant = {}  # 'w1'/'w2'/'w3' -> quantised weight tensor (cpu)

            # Sanitise weight before Sub1Linear.make: any NaN/Inf would break
            # the CUDA trie packer. Replace with 0 (safe: decoded as zero-trit).
            def _sanitise(w):
                w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
                return w

            for which in ('w1', 'w3', 'w2'):   # order matters: w1/w3 free up before w2 needs 800 MB
                H = None
                def _hook(m, inp, out, store=[None]):
                    h = hessian(inp[0].data, baseline=False)
                    if store[0] is None:
                        store[0] = h
                    else:
                        store[0] += h
                store_ref = [None]
                def _hook_with_store(m, inp, out):
                    h = hessian(inp[0].data, baseline=False)
                    if store_ref[0] is None:
                        store_ref[0] = h
                    else:
                        store_ref[0] += h
                handle = sub[which].register_forward_hook(_hook_with_store)
                if sel is not None:
                    with torch.no_grad():
                        expert(post_attn.buffer[sel].to(dev))
                handle.remove()

                if store_ref[0] is None:
                    in_features = sub[which].in_features
                    H = torch.zeros(in_features, in_features, device=dev, dtype=torch.float)
                else:
                    H = store_ref[0]

                # batch-size-1 gptq call
                W = sub[which].weight.data.unsqueeze(0)     # (1, out, in)
                Hb = H.unsqueeze(0)                         # (1, in, in)
                quantizer = Quantizer()
                quantizer.configure(wbits, sym=False)
                try:
                    Q = batch_gptq(W, Hb, quantizer, percdamp=percdamp,
                                   groupsize=groupsize, actorder=actorder)
                    q_weight = _sanitise(Q[0])
                    quant[which] = q_weight.cpu()
                except Exception as ex:
                    print(f'[L{layer_idx}.e{e}.{which}] gptq FAILED: {ex}')
                    # fallback: nearest-round to ternary using min/max per row
                    termin = W[0].min(1, keepdim=True).values
                    termax = W[0].max(1, keepdim=True).values
                    Wq = torch.where(W[0] < termin * 0.5, termin.expand_as(W[0]),
                                     torch.where(W[0] > termax * 0.5, termax.expand_as(W[0]), torch.zeros_like(W[0])))
                    quant[which] = _sanitise(Wq).cpu()
                del H, Hb, W
                torch.cuda.empty_cache()

            # Run (now-quantised) expert forward is skipped per-expert; we'll
            # reconstruct the whole layer and run once after all experts done.
            # Save the quantised weights to the expert's linears for the forward.
            with torch.no_grad():
                sub['w1'].weight.data = quant['w1'].to(dev).to(torch.bfloat16)
                sub['w2'].weight.data = quant['w2'].to(dev).to(torch.bfloat16)
                sub['w3'].weight.data = quant['w3'].to(dev).to(torch.bfloat16)
            quantised_experts.append((e, expert, quant))
            print(f'[L{layer_idx}.e{e}] done in {time.time() - t_e:.1f}s')

        torch.cuda.synchronize()
        print(f'[L{layer_idx}] all experts quantised: {time.time() - t_exp:.1f}s')

        # --- Step 5: write out via Sub1CheckpointManager (per-expert, per-matrix)
        t_sv = time.time()
        if ckpt is not None:
            for e, expert, quant in quantised_experts:
                name = f'model.layers.{layer_idx}.block_sparse_moe.experts.{e}'
                ckpt.add_expert(name, expert)
            ckpt.save_experts()
        torch.cuda.synchronize()
        print(f'[L{layer_idx}] save: {time.time() - t_sv:.1f}s')

        # --- Step 6: run the (now-quantised) layer forward to produce next layer's inputs
        if single_layer is None:
            t_fw = time.time()
            for i in range(n_samples):
                sh = inps[i].to(dev)
                full_out = layer(sh)[0]
                inps[i] = full_out.cpu()
            torch.cuda.synchronize()
            print(f'[L{layer_idx}] run-through: {time.time() - t_fw:.1f}s')

        # Free layer weights before moving on
        for la in find_layers(layer).values():
            la.free()
        del quantised_experts
        torch.cuda.empty_cache()
        print(f'[L{layer_idx}] total: {time.time() - t_layer:.1f}s')

    # Save remaining non-expert state (embeddings, norm, lm_head)
    if ckpt is not None and single_layer is None:
        ckpt.finalize_noexp(model, loader, dev)
    elif ckpt is not None:
        # Single-layer mode — still finalise so tests can load the partial artefact
        ckpt.finalize_noexp(model, loader, dev)


# -----------------------------------------------------------------------------
# Mixtral-specific checkpoint manager (thin wrapper around the Switch one)
# -----------------------------------------------------------------------------

class _MixtralCheckpointer:
    """Writes noexp.pt, exp{NN}.pt, sizes.pt matching the Switch QMoE layout."""

    def __init__(self, path, config, model_path=None):
        self.path = path
        self.config = config
        self.sd_exp = {}          # current in-flight layer's expert dict
        self.sizes = {}
        self.layer_count = 0
        os.makedirs(path, exist_ok=True)
        # Save config for reference
        config.save_pretrained(path)

    def add_expert(self, name, expert):
        """Compress w1/w2/w3 of one expert and stash in current in-flight dict."""
        from sub1 import Sub1Linear
        for which in ('w1', 'w2', 'w3'):
            lin = getattr(expert, which).linear    # nn.Linear
            sub1 = Sub1Linear.make(lin.weight.data)
            for n, p in sub1.state_dict().items():
                self.sd_exp[f'{name}.{which}.{n}'] = p.cpu()
            self.sizes[f'{name}.{which}'] = sub1.w_comp.numel()

    def save_experts(self):
        """Flush current layer's compressed experts to exp{NN}.pt."""
        fn = os.path.join(self.path, f'exp{self.layer_count:02d}.pt')
        torch.save(self.sd_exp, fn)
        self.sd_exp = {}
        self.layer_count += 1

    def finalize_noexp(self, model, loader, dev):
        """Save all non-expert weights + sizes.pt."""
        noexp = {}
        # Non-expert lazy linears: everything that doesn't contain 'experts.'
        for name, lazy in find_layers(model).items():
            if 'experts.' in name:
                continue
            # Load the weight from the shard
            w = loader.get(name + '.weight')
            noexp[name + '.weight'] = w.cpu()
        # Also the norm + embed weights (they are nn.Parameter, not LazyLinear)
        for n, p in model.named_parameters():
            if 'experts.' in n:
                continue
            if n in noexp:
                continue
            # Already captured LazyLinear weights above; skip anything non-lazy.
            # embed_tokens.weight, lm_head.weight, final_norm.weight,
            # per-layer norm weights
            try:
                w = loader.get(n)
                noexp[n] = w.cpu()
            except KeyError:
                pass

        torch.save(noexp, os.path.join(self.path, 'noexp.pt'))
        torch.save(self.sizes, os.path.join(self.path, 'sizes.pt'))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', help='local path or HF id of Mixtral weights')
    ap.add_argument('--wbits', type=float, default=1.5)
    ap.add_argument('--trainsamples', type=int, default=128,
                    help='calibration samples from C4 (seq_len=2048 each)')
    ap.add_argument('--save', default=None,
                    help='output directory for compressed checkpoint')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--percdamp', type=float, default=0.01)
    ap.add_argument('--groupsize', type=int, default=-1)
    ap.add_argument('--actorder', action='store_true')
    ap.add_argument('--par-exp', type=int, default=4,
                    help='experts loaded in parallel (memory trade-off)')
    ap.add_argument('--single-layer', type=int, default=None,
                    help='if set, only quantise that layer (Gate G1 check)')
    args = ap.parse_args()

    set_seed(args.seed)

    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'[mixtral] device: {dev}')

    # Load Mixtral (lazy)
    model, loader, config = load_mixtral(args.model)
    print(f'[mixtral] loaded: n_layers={config.num_hidden_layers} '
          f'n_experts={config.num_local_experts} top_k={config.num_experts_per_tok}')

    # Calibration data
    print(f'[mixtral] collecting {args.trainsamples} C4 samples ...')
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    samples = get_c4_samples(tok, args.trainsamples, seq_len=2048, seed=args.seed)
    print(f'[mixtral] got {len(samples)} samples')

    # Quantise
    quantize_mixtral(
        model, loader, config, samples,
        save_dir=args.save,
        wbits=args.wbits,
        trainsamples=args.trainsamples,
        percdamp=args.percdamp,
        groupsize=args.groupsize,
        actorder=args.actorder,
        dev=dev,
        single_layer=args.single_layer,
        par_exp=args.par_exp,
    )

    print('[mixtral] done')


if __name__ == '__main__':
    main()
