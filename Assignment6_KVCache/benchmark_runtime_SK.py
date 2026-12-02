"""
Problem 2 runtime comparison: standard multi-head attention (8 kv heads), GQA (4 and 2 kv heads) and
multi-query attention (1 kv head), all generating with the KV cache. The MHA model is also timed with the
previous assignment's generation (no cache) to show what the KV cache itself saves.

For each kv-head setting the fine tuned checkpoint checkpoint/GPT_SK_model_GQA{k}.pt is used if it exists,
otherwise the MHA checkpoint is converted by mean pooling (same weights the fine tuning starts from).
Runtime does not depend on how well the weights are trained, only perplexity does.
"""
import os
import sys
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "models"))

import time
import math
import argparse
import torch
from DeviceConfig import DEVICE
import Utils
from TransformerSK_KVC_GQA_main import (build_model, convert_mha_checkpoint_to_gqa, compute_test_perplexity,
                                        gqa_checkpoint_path, tokenizer, MHA_CHECKPOINT_PATH, SEQ_LENGTH)

def sync():
    if DEVICE.type == 'mps':
        torch.mps.synchronize()
    elif DEVICE.type == 'cuda':
        torch.cuda.synchronize()

def time_generation(fn, prompt, gen_len, repeats):
    fn(prompt, 8)  # warm up
    sync()
    times = []
    for r in range(repeats):
        torch.manual_seed(r)
        sync()
        t0 = time.perf_counter()
        out = fn(prompt, gen_len)
        sync()
        times.append(time.perf_counter() - t0)
    return sum(times) / len(times), out.shape[-1]

def kv_cache_mb(model, prompt, gen_len):
    # size of the cache after prompt + generated tokens: layers * 2 (k, v) * batch * kv_heads * tokens * dim_head
    net = model.model
    attn = net.layers[0].mhsa
    tokens = prompt.shape[-1] + gen_len
    elements = len(net.layers) * 2 * prompt.shape[0] * attn.num_kv_heads * tokens * attn.dim_head
    return elements * 4 / 2**20  # float32

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt_len', type=int, default=256)
    parser.add_argument('--gen_len', type=int, default=256, help='prompt_len + gen_len must be <= 612')
    parser.add_argument('--batch', type=int, default=1, help='prompts generated in parallel')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--kv_heads', type=int, nargs='+', default=[8, 4, 2, 1])
    parser.add_argument('--perplexity', action='store_true', help='also compute validation perplexity of each model')
    parser.add_argument('--out', default='runtime_results.md')
    args = parser.parse_args()

    mha_ckpt = torch.load(MHA_CHECKPOINT_PATH, map_location=DEVICE)
    _, val_loader, _, val_dataset = Utils.get_loaders_wikitext_103(tokenizer, SEQ_LENGTH, 4)
    val_count = math.ceil(len(val_dataset) / 4)
    prompt = torch.stack([val_dataset[i][:args.prompt_len] for i in range(args.batch)]).to(DEVICE)
    print(f"device={DEVICE} batch={args.batch} prompt={args.prompt_len} tokens, generate={args.gen_len} tokens, "
          f"{args.repeats} timed runs each")

    rows = []
    for kv in args.kv_heads:
        model = build_model(num_kv_heads=kv)
        source = "trained MHA"
        if kv != 8:
            path = gqa_checkpoint_path(kv)
            if os.path.isfile(path):
                ck = torch.load(path, map_location=DEVICE)
                model.load_state_dict(ck['state_dict'])
                source = f"fine tuned ({ck['epoch'] + 1} it)"
            else:
                model.load_state_dict(convert_mha_checkpoint_to_gqa(mha_ckpt['state_dict'], 8, kv, 512))
                source = "mean pooled, not fine tuned"
        else:
            model.load_state_dict(mha_ckpt['state_dict'])
        model.eval()
        name = {8: "MHA (standard)", 1: "MQA"}.get(kv, f"GQA-{kv}")
        params = sum(p.numel() for p in model.parameters()) / 1e6

        t_cache, n = time_generation(model.generate, prompt, args.gen_len, args.repeats)
        row = dict(name=name, kv=kv, source=source, params=params, t_cache=t_cache, n=n,
                   cache_mb=kv_cache_mb(model, prompt, args.gen_len), t_nocache=None, ppl=None)
        if kv == 8:
            row['t_nocache'], _ = time_generation(model.generate_no_cache, prompt, args.gen_len, args.repeats)
        if args.perplexity:
            row['ppl'], _ = compute_test_perplexity(model, val_loader, val_count)
        print(row)
        rows.append(row)
        del model
        if DEVICE.type == 'mps':
            torch.mps.empty_cache()

    base = rows[0]['t_cache']
    lines = [f"Device: {DEVICE}; batch {args.batch}; prompt {args.prompt_len} tokens; {rows[0]['n']} tokens generated; "
             f"mean of {args.repeats} runs\n",
             "| Model | KV heads | Weights | Params (M) | Gen. time, KV cache (s) | ms / token | Speed vs MHA | KV cache size (MB) | Val. perplexity |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ppl = f"{r['ppl']:.2f}" if r['ppl'] is not None else "-"
        lines.append(f"| {r['name']} | {r['kv']} | {r['source']} | {r['params']:.2f} | {r['t_cache']:.3f} | "
                     f"{1000 * r['t_cache'] / r['n']:.2f} | {base / r['t_cache']:.2f}x | {r['cache_mb']:.1f} | {ppl} |")
    mha = rows[0]
    if mha['t_nocache'] is not None:
        lines.append(f"\nMHA without KV cache (previous assignment's generate): {mha['t_nocache']:.3f} s "
                     f"({1000 * mha['t_nocache'] / mha['n']:.2f} ms/token) -> KV cache is "
                     f"{mha['t_nocache'] / mha['t_cache']:.2f}x faster")
    text = "\n".join(lines)
    print("\n" + text)
    with open(args.out, "a") as f:
        f.write(text + "\n\n")

if __name__ == "__main__":
    main()
