"""Iterative LabelWalk: predict -> attach confident nodes to label nodes (pseudo edges) -> re-walk.

Each round r:
  1. typed walks on hetero graph (citations, words, true train-label edges, pseudo-label edges)
  2. skip-gram, classify every paper by cosine to label nodes
  3. pick the most confident nodes in the pseudo pool (test nodes only; val nodes are never
     pseudo-labelled so validation stays an unbiased stopping signal) and rebuild pseudo edges
     (re-selected from scratch every round, so wrong early pseudo-labels can be revised)
Pseudo-label edges are a separate edge type with their own walk weight w_pseudo.
The round with best validation accuracy is reported.
"""
import argparse
import json
import time
import numpy as np

from common import load_dataset, evaluate, save_result, RESULTS_DIR, SEED
from labelwalk import build_hetero, csr, typed_walks, embed, label_probs
from baselines import fit_lr


def select_pseudo(P, pool, frac, balanced, n_classes):
    conf, pred = P[pool].max(1), P[pool].argmax(1)
    k = int(round(frac * len(pool)))
    if k == 0:
        return pool[:0], pred[:0]
    if not balanced:
        top = np.argsort(-conf)[:k]
        return pool[top], pred[top]
    # class-balanced: per predicted class, keep the same fraction of its most confident members
    keep = []
    for c in range(n_classes):
        idx = np.where(pred == c)[0]
        kc = int(round(frac * len(idx)))
        keep.append(idx[np.argsort(-conf[idx])[:kc]])
    keep = np.concatenate(keep)
    return pool[keep], pred[keep]


def run_iterative(D, rounds=6, step=0.15, w_cite=1.0, w_word=0.25, w_label=2.0, w_pseudo=1.0,
                  balanced=True, dim=128, num_walks=10, walk_len=40, window=5, epochs=3,
                  T=0.05, readout="cosine", seed=SEED, verbose=True):
    N, Fd, C = D["num_nodes"], D["x"].shape[1], D["num_classes"]
    pool = np.setdiff1d(np.arange(N), np.concatenate([D["train_idx"], D["val_idx"]]))  # unlabeled, non-val
    rng = np.random.default_rng(seed)
    n, graphs = build_hetero(D)
    weights = dict(cite=w_cite, word=w_word, label=w_label, pseudo=w_pseudo)
    hist, best = [], None
    for r in range(rounds + 1):
        W = typed_walks(n, graphs, weights, num_walks, walk_len, rng)
        wv = embed(W, dim, window, epochs)
        P, Z = label_probs(wv, D, T)
        if readout == "lr":
            P, _ = fit_lr(Z, D)
        rv = evaluate(D["y"][D["val_idx"]], P[D["val_idx"]])
        rt = evaluate(D["y"][D["test_idx"]], P[D["test_idx"]])
        n_ps = 0 if "pseudo" not in graphs else int(ps_nodes.size)
        ps_acc = float((ps_lab == D["y"][ps_nodes]).mean()) if n_ps else float("nan")
        hist.append(dict(round=r, n_pseudo=n_ps, pseudo_acc=ps_acc, val_acc=rv["acc"], val_auc=rv["auc"],
                         test_acc=rt["acc"], test_auc=rt["auc"]))
        if verbose:
            print(f"  round {r}: pseudo {n_ps:4d} (acc {ps_acc:.3f}) | val {rv['acc']:.4f}/{rv['auc']:.4f}"
                  f" | test {rt['acc']:.4f}/{rt['auc']:.4f}", flush=True)
        if best is None or rv["acc"] > best[0]:
            best = (rv["acc"], r, P)
        if r == rounds:
            break
        # rebuild pseudo-label edges from current predictions
        ps_nodes, ps_lab = select_pseudo(P, pool, min(1.0, step * (r + 1)), balanced, C)
        lab_ids = ps_lab + N + Fd
        graphs["pseudo"] = csr(n, np.concatenate([ps_nodes, lab_ids]), np.concatenate([lab_ids, ps_nodes]))
    return best[2], dict(best_round=best[1]), hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cora")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--step", type=float, default=0.15)
    ap.add_argument("--w_pseudo", type=float, default=1.0)
    ap.add_argument("--unbalanced", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--readout", default="cosine", choices=["cosine", "lr"])
    a = ap.parse_args()
    D = load_dataset(a.dataset)
    t = time.time()
    P, info, hist = run_iterative(D, rounds=a.rounds, step=a.step, w_pseudo=a.w_pseudo, balanced=not a.unbalanced, readout=a.readout)
    r = evaluate(D["y"][D["test_idx"]], P[D["test_idx"]])
    print(f"==> {a.dataset} best round {info['best_round']} | TEST acc {r['acc']:.4f} auc {r['auc']:.4f} | {time.time()-t:.0f}s")
    if a.save:
        save_result("IterLabelWalk", a.dataset, r, dict(**info, step=a.step, w_pseudo=a.w_pseudo))
        json.dump(hist, open(f"{RESULTS_DIR}/iter_hist_{a.dataset}.json", "w"), indent=2)
