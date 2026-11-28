"""LW-GCN: GCN on [BoW features || walk-derived features].

Walk-derived features:
  prior : out-of-fold LabelWalk class probabilities. Training set split into K folds; LabelWalk
          is run K times, each time with label-node edges only from the other K-1 folds.
          A training node gets the probabilities from the run that did NOT see its label;
          val/test nodes get the average over the K runs (every node sees ~(K-1)/K of labels).
  emb   : label-free walk embedding (walks on citation + word edges only, no label nodes).
GCN hyper-parameters identical to the GCN baseline.
"""
import argparse
import time
import numpy as np
import torch

from common import load_dataset, evaluate, save_result, set_seed, SEED
from labelwalk import run as labelwalk_run, build_hetero, typed_walks, embed
from baselines import GCN, train_full_batch, DEV

LW = dict(w_cite=1.0, w_word=0.25, w_label=2.0)


def oof_prior(D, K=5, seed=SEED, pseudo=None):
    """pseudo: optional (nodes, labels) -- extra label-node edges for unlabeled nodes (never train/val)."""
    y_aug, extra = D["y"], np.array([], dtype=np.int64)
    if pseudo is not None:
        extra = pseudo[0]
        y_aug = D["y"].copy(); y_aug[extra] = pseudo[1]
    rng = np.random.default_rng(seed)
    tr = rng.permutation(D["train_idx"])
    folds = np.array_split(tr, K)
    N, C = D["num_nodes"], D["num_classes"]
    prior = np.zeros((N, C)); avg = np.zeros((N, C))
    for k in range(K):
        Dk = dict(D, y=y_aug, train_idx=np.concatenate([folds[j] for j in range(K) if j != k] + [extra]))
        P, _, _ = labelwalk_run(Dk, **LW, seed=seed + k)
        prior[folds[k]] = P[folds[k]]
        avg += P / K
    rest = np.setdiff1d(np.arange(N), D["train_idx"])
    prior[rest] = avg[rest]
    return prior


def labelfree_emb(D, seed=SEED):
    n, graphs = build_hetero(D, use_labels=False)  # no label nodes
    W = typed_walks(n, graphs, dict(cite=LW["w_cite"], word=LW["w_word"]), 10, 40, np.random.default_rng(seed))
    wv = embed(W, 128, 5, 3)
    Z = np.stack([wv[str(i)] for i in range(D["num_nodes"])])
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def run_lwgcn(D, feats, hid=64):
    set_seed()
    x = torch.tensor(np.concatenate([D["x"]] + feats, 1), dtype=torch.float32, device=DEV)
    ei = torch.tensor(D["edges_und"], device=DEV)
    m = GCN(x.shape[1], hid, D["num_classes"]).to(DEV)
    return train_full_batch(m, x, ei, D)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--K", type=int, default=5)
    a = ap.parse_args()
    for name in a.datasets:
        D = load_dataset(name)
        t = time.time()
        prior = oof_prior(D, a.K)
        emb = labelfree_emb(D)
        yv, yt = D["y"][D["val_idx"]], D["y"][D["test_idx"]]
        print(f"{name}: OOF prior alone val acc {(prior[D['val_idx']].argmax(1)==yv).mean():.4f}"
              f" (train-node OOF acc {(prior[D['train_idx']].argmax(1)==D['y'][D['train_idx']]).mean():.4f}) {time.time()-t:.0f}s", flush=True)
        rows = []
        for tag, feats in [("X+prior", [prior]), ("X+emb", [emb]), ("X+prior+emb", [prior, emb])]:
            P, info = run_lwgcn(D, feats)
            rv, rt = evaluate(yv, P[D["val_idx"]]), evaluate(yt, P[D["test_idx"]])
            rows.append((rv["acc"], tag, rt, info))
            print(f"  {tag:12s} val {rv['acc']:.4f}/{rv['auc']:.4f} | test {rt['acc']:.4f}/{rt['auc']:.4f} {info}", flush=True)
        va, tag, rt, info = max(rows, key=lambda r: r[0])
        save_result("LW-GCN", name, rt, dict(val_acc=va, variant=tag, K=a.K, **info))
        print(f"==> {name} LW-GCN [{tag}] TEST acc {rt['acc']:.4f} auc {rt['auc']:.4f}", flush=True)
