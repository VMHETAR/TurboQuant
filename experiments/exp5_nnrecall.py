"""Experiment 5: nearest-neighbor recall on GloVe embeddings.

Quantize a GloVe database with TurboQuant-MSE at several bit rates; query with
original vectors; report recall@1/@10 vs bits/dim, compared with PQ.
"""
import csv, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turboquant.mse import TurboQuantMSE
from turboquant.baselines import PQBaseline

GLOVE = os.path.join("data", "glove.6B.200d.txt")
D_EXPECTED = 200
N_DB = 20000
N_Q = 200
BITS = [1, 2, 3, 4]
os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)


def load_glove(path, d):
    words, vecs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != d + 1:
                continue
            words.append(parts[0])
            vecs.append(np.asarray(parts[1:], dtype=np.float32))
            if len(words) >= N_DB + N_Q:
                break
    return words, np.stack(vecs)


def cosine_nn(query, db):
    q = query / np.linalg.norm(query, axis=1, keepdims=True)
    nd = np.linalg.norm(db, axis=1)
    nd[nd == 0] = 1
    return (q @ (db / nd[:, None]).T)


def recall_at_k(true_idx, scores, k):
    top = np.argsort(-scores, axis=1)[:, :k]
    hits = np.array([true_idx[i] in top[i] for i in range(len(true_idx))])
    return hits.mean()


words, V = load_glove(GLOVE, D_EXPECTED)
assert V.shape[1] == D_EXPECTED
rng = np.random.default_rng(0)
perm = rng.permutation(len(V))
db = torch.tensor(V[perm[:N_DB]])
q = V[perm[N_DB:N_DB + N_Q]]
true_scores = cosine_nn(q, db.numpy())
true_idx = true_scores.argmax(1)

rows = []
for b in BITS:
    for method in ["turboquant", "pq"]:
        if method == "turboquant":
            m = TurboQuantMSE(D_EXPECTED, b, seed=0)
            recs = []
            for chunk in torch.split(db, 2000):
                recs.append(m.quantize_dequantize(chunk))
            rec = torch.cat(recs).numpy()
        else:
            m = PQBaseline(D_EXPECTED, b, seed=0)
            m.fit(db.numpy())
            rec_chunks = []
            for chunk in torch.split(db, 2000):
                rec_chunks.append(m.quantize_dequantize(chunk).numpy())
            rec = np.vstack(rec_chunks)
        scores = cosine_nn(q, rec)
        r1 = recall_at_k(true_idx, scores, 1)
        r10 = recall_at_k(true_idx, scores, 10)
        b_eff = (8 * m.m / D_EXPECTED) if method == "pq" else b
        rows.append({"method": method, "b": b, "b_eff": b_eff, "recall1": r1, "recall10": r10})
        print(rows[-1])

with open("results/data/exp5.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

plt.figure(figsize=(7, 5))
for metric in ["recall1", "recall10"]:
    for method, style in [("turboquant", "o-"), ("pq", "s--")]:
        sub = [r for r in rows if r["method"] == method]
        plt.plot([r["b_eff"] for r in sub], [r[metric] for r in sub], style,
                 label=f"{method} {metric}")
plt.xlabel("bits per dimension"); plt.ylabel("recall")
plt.title("Exp5: GloVe-200d NN recall")
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/exp5_recall.png", dpi=150)
plt.savefig("results/figures/exp5_recall.pdf")
print("saved")
