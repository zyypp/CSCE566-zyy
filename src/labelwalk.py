"""LabelWalk: classify nodes purely with random walks on a paper-word-label heterogeneous graph.

Graph nodes:  papers [0, N) | words [N, N+F) | class-label nodes [N+F, N+F+C)
Edges:        paper-paper (citations, undirected)
              paper-word  (bag-of-words entries)
              paper-label (TRAINING papers only)
A typed random walk at a paper chooses the edge type with weights (w_cite, w_word, w_label)
(renormalised over the types the node actually has), then a uniform neighbour of that type.
Word / label nodes jump back to a uniform paper neighbour.
Skip-gram embeds all node types in one space; an unlabeled paper is classified by cosine
similarity to the C label-node embeddings (softmax with temperature -> probabilities).
No supervised parameters are trained: label information enters only through the walks.
"""
import argparse
import itertools
import time
import numpy as np
from gensim.models import Word2Vec

from common import load_dataset, evaluate, save_result, SEED


def csr(n, src, dst):
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(ptr, src + 1, 1)
    return np.cumsum(ptr), dst


def build_hetero(D, use_words=True, use_labels=True):
    N, Fd, C = D["num_nodes"], D["x"].shape[1], D["num_classes"]
    n = N + Fd + C
    graphs = {}
    s, t = D["edges_und"]
    graphs["cite"] = csr(n, s, t)
    if use_words:
        p, w = np.nonzero(D["x"])
        w = w + N
        graphs["word"] = csr(n, np.concatenate([p, w]), np.concatenate([w, p]))
    if use_labels:
        tr = D["train_idx"]
        lab = D["y"][tr] + N + Fd
        graphs["label"] = csr(n, np.concatenate([tr, lab]), np.concatenate([lab, tr]))
    return n, graphs


def typed_walks(n, graphs, weights, num_walks, walk_len, rng):
    types = list(graphs)
    deg = np.stack([graphs[k][0][1:] - graphs[k][0][:-1] for k in types], 1)  # n x T
    tw = np.array([weights[k] for k in types], dtype=np.float64)
    starts = np.repeat(np.arange(n), num_walks)
    starts = starts[deg[starts].sum(1) > 0]
    rng.shuffle(starts)
    W = np.empty((len(starts), walk_len), dtype=np.int64)
    W[:, 0] = cur = starts
    for step in range(1, walk_len):
        pr = (deg[cur] > 0) * tw
        pr = pr / pr.sum(1, keepdims=True)
        typ = (pr.cumsum(1) < rng.random((len(cur), 1))).sum(1)
        typ = np.minimum(typ, len(types) - 1)
        nxt = np.empty_like(cur)
        for ti, k in enumerate(types):
            m = typ == ti
            if m.any():
                ptr, idx = graphs[k]
                c = cur[m]
                off = (rng.random(m.sum()) * (ptr[c + 1] - ptr[c])).astype(np.int64)
                nxt[m] = idx[ptr[c] + off]
        W[:, step] = cur = nxt
    return W


def embed(W, dim, window, epochs):
    sents = [list(map(str, w)) for w in W]
    m = Word2Vec(sents, vector_size=dim, window=window, min_count=0, sg=1, negative=5,
                 sample=0, workers=1, epochs=epochs, seed=SEED)
    return m.wv


def label_probs(wv, D, T):
    N, Fd, C = D["num_nodes"], D["x"].shape[1], D["num_classes"]
    Z = np.stack([wv[str(i)] for i in range(N)])
    L = np.stack([wv[str(N + Fd + c)] for c in range(C)])
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    L /= np.linalg.norm(L, axis=1, keepdims=True) + 1e-12
    S = Z @ L.T / T
    S -= S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True), Z


def run(D, w_cite, w_word, w_label, dim=128, num_walks=10, walk_len=40, window=5, epochs=3,
        use_words=True, seed=SEED):
    rng = np.random.default_rng(seed)
    n, graphs = build_hetero(D, use_words=use_words)
    weights = dict(cite=w_cite, word=w_word, label=w_label)
    W = typed_walks(n, graphs, weights, num_walks, walk_len, rng)
    wv = embed(W, dim, window, epochs)
    # temperature chosen by validation log-loss (does not change accuracy)
    yv = D["y"][D["val_idx"]]
    best = None
    for T in [0.02, 0.05, 0.1, 0.2, 0.5]:
        P, Z = label_probs(wv, D, T)
        nll = -np.log(P[D["val_idx"], yv] + 1e-12).mean()
        if best is None or nll < best[0]:
            best = (nll, T, P, Z)
    return best[2], best[3], dict(T=best[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    args = ap.parse_args()
    grid = list(itertools.product([1.0], [0.5, 1.0, 2.0], [0.25, 0.5, 1.0]))  # (cite, word, label)
    for name in args.datasets:
        D = load_dataset(name)
        rows = []
        for wc, ww, wl in grid:
            t = time.time()
            P, _, info = run(D, wc, ww, wl)
            rv = evaluate(D["y"][D["val_idx"]], P[D["val_idx"]])
            rows.append((rv["acc"], (wc, ww, wl), P, info))
            print(f"{name} w=({wc},{ww},{wl}) val acc {rv['acc']:.4f} auc {rv['auc']:.4f} {info} {time.time()-t:.1f}s", flush=True)
        acc, w, P, info = max(rows, key=lambda r: r[0])
        r = evaluate(D["y"][D["test_idx"]], P[D["test_idx"]])
        save_result("LabelWalk", name, r, dict(val_acc=acc, weights=w, **info))
        print(f"==> {name} LabelWalk best w={w} val {acc:.4f} | TEST acc {r['acc']:.4f} auc {r['auc']:.4f}", flush=True)
