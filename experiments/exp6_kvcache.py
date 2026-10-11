"""Experiment 6: KV-cache quantization on a small open LLM (reduced-scale).

Model: Qwen2.5-0.5B-Instruct (CPU). We quantify K/V per head with
TurboQuant at 2/3/4 bits and a uniform baseline, then measure
(a) teacher-forced token NLL of WikiText windows given the quantized cache,
(b) a simple needle-in-a-haystack check (prompt completion of a needle).

This is intentionally reduced-scale (small model, CPU, few windows); see the
report's Limitations section.
"""
import csv, math, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAXLEN = 256
N_WINDOWS = 6
BITS = [2, 3, 4]

os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from turboquant.mse import TurboQuantMSE
from turboquant.baselines import UniformScalarQuantizer


_MODEL_CACHE = {}


def _get_model(kind, b, seed):
    key = (kind, b, seed)
    if key not in _MODEL_CACHE:
        if kind == "turboquant":
            _MODEL_CACHE[key] = TurboQuantMSE(_HD_GLOBAL, b, seed=seed)
        else:
            _MODEL_CACHE[key] = UniformScalarQuantizer(_HD_GLOBAL, b)
    return _MODEL_CACHE[key]


_HD_GLOBAL = None


def quantize_kv(past, method, b, seed=0):
    global _HD_GLOBAL
    layers = []
    for li, layer in enumerate(past.layers):
        K, V = layer.keys, layer.values  # (bs, h, t, hd)
        B, H, T, Hd = K.shape
        _HD_GLOBAL = Hd
        Kq = torch.empty_like(K); Vq = torch.empty_like(V)
        for h in range(H):
            mk = _get_model(method, b, seed * 7919 + li * 31 + h)
            Kq[0, h] = mk.quantize_dequantize(K[0, h])
            mv = _get_model(method, max(b, 1), seed * 7919 + li * 31 + h + 7)
            Vq[0, h] = mv.quantize_dequantize(V[0, h])
        layers.append((Kq, Vq))
    cache = DynamicCache()
    for Kq, Vq in layers:
        cache.update(Kq, Vq, len(cache.layers))
    return cache


@torch.no_grad()
def window_nll(model, ids, mask, cache_fn):
    half = ids.shape[1] // 2
    prompt, target = ids[:, :half], ids[:, half:]
    out = model(input_ids=prompt, use_cache=True)
    cache = cache_fn(out.past_key_values)
    out2 = model(input_ids=target, past_key_values=cache)
    logits = out2.logits[:, :-1]
    labels = target[:, 1:]
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="mean")
    return loss.item()


def main():
    print("loading", MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()

    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids

    rows = []
    windows = []
    for i in range(N_WINDOWS):
        start = i * MAXLEN
        w = ids[:, start:start + MAXLEN]
        if w.shape[1] == MAXLEN:
            windows.append(w)
    configs = [("fp16", lambda past: past)]
    for b in BITS:
        configs.append((f"turboquant_b{b}",
                        (lambda b: lambda past: quantize_kv(past, "turboquant", b))(b)))
        configs.append((f"uniform_b{b}",
                        (lambda b: lambda past: quantize_kv(past, "uniform", b))(b)))
    for name, fn in configs:
        nlls = []
        for w in windows:
            nlls.append(window_nll(model, w, None, fn))
        ppl = math.exp(float(np.mean(nlls)))
        rows.append({"config": name, "nll": float(np.mean(nlls)), "ppl": ppl})
        print(rows[-1])

    with open("results/data/exp6.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Needle check
    needle = ("\nThe secret passphrase for the archive is \"blue falcon seven\". "
              "Remember it carefully.\n")
    filler_piece = "The quick brown fox jumps over the lazy dog. "
    context = needle + (filler_piece * 60)[:4000]
    prompt = context + "\nQuestion: what is the secret passphrase? Answer:"
    ins = tok(prompt, return_tensors="pt")

    target = " blue"
    tid = tok.encode(target, add_special_tokens=False)[0]
    # Split: the long context is cached (and quantized); the short question
    # is then conditioned on that cache. P(" blue" | context + question)
    # should stay high iff the quantized cache preserves the needle.
    qstr = "\nQuestion: what is the secret passphrase? Answer:"
    ctx_ids = tok(context, return_tensors="pt").input_ids
    q_ids = tok(qstr, return_tensors="pt", add_special_tokens=False).input_ids
    needle_rows = []
    for name, fn in configs:
        out = model(input_ids=ctx_ids, use_cache=True)
        cache = fn(out.past_key_values)
        out2 = model(input_ids=q_ids, past_key_values=cache)
        logits = out2.logits[0, -1]
        top1 = int(logits.argmax())
        p_target = torch.softmax(logits, -1)[tid].item()
        needle_rows.append({"config": name, "target_token_prob": p_target,
                            "top1_is_target": int(top1 == tid)})
        print(needle_rows[-1])
    with open("results/data/exp6_needle.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(needle_rows[0].keys()))
        w.writeheader(); w.writerows(needle_rows)

    plt.figure(figsize=(8, 5))
    plt.bar([r["config"] for r in rows], [r["ppl"] for r in rows], color="steelblue")
    plt.ylabel("perplexity (teacher-forced, quantized KV cache)")
    plt.title(f"Exp6: {MODEL} WikiText-2 PPL")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("results/figures/exp6_perplexity.png", dpi=150)
    plt.savefig("results/figures/exp6_perplexity.pdf")
    print("saved")


if __name__ == "__main__":
    main()
