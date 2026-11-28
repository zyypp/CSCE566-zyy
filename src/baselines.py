"""Baselines: Keras-style MLP (features only), DeepWalk + logistic regression, GCN."""
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from torch_geometric.nn import GCNConv

from common import load_dataset, evaluate, save_result, set_seed, SEED

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- MLP (replicates the Keras tutorial baseline) ----------------
def ffn(in_dim, units, p):
    layers = []
    for u in units:
        layers += [nn.BatchNorm1d(in_dim), nn.Dropout(p), nn.Linear(in_dim, u), nn.GELU()]
        in_dim = u
    return nn.Sequential(*layers)


class KerasBaseline(nn.Module):
    def __init__(self, in_dim, n_cls, hidden=(32, 32), p=0.2):
        super().__init__()
        self.b1 = ffn(in_dim, hidden, p)
        self.blocks = nn.ModuleList([ffn(hidden[-1], hidden, p) for _ in range(4)])
        self.out = nn.Linear(hidden[-1], n_cls)

    def forward(self, x):
        h = self.b1(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


def run_mlp(D, epochs=300, bs=256, lr=0.01, patience=50):
    set_seed()
    x = torch.tensor(D["x"], device=DEV); y = torch.tensor(D["y"], device=DEV)
    tr, va, te = (torch.tensor(D[k], device=DEV) for k in ["train_idx", "val_idx", "test_idx"])
    m = KerasBaseline(x.shape[1], D["num_classes"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad(); F.cross_entropy(m(x[b]), y[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = F.cross_entropy(m(x[va]), y[va]).item()
        if vl < best:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        p = F.softmax(m(x), 1).cpu().numpy()
    return p, dict(stop_epoch=ep + 1)


# ---------------- DeepWalk ----------------
def adjacency_lists(n, edges_und):
    nbrs = [[] for _ in range(n)]
    for s, t in edges_und.T:
        nbrs[s].append(t)
    return [np.array(a, dtype=np.int64) for a in nbrs]


def uniform_walks(nbrs, num_walks, walk_len, rng):
    n = len(nbrs); walks = []
    for _ in range(num_walks):
        for v in rng.permutation(n):
            w = [v]
            while len(w) < walk_len:
                nb = nbrs[w[-1]]
                if len(nb) == 0:
                    break
                w.append(nb[rng.integers(len(nb))])
            walks.append([str(u) for u in w])
    return walks


def fit_lr(Z, D):
    """Logistic regression on embeddings; C chosen on validation accuracy."""
    best = (-1, None)
    for C in [0.01, 0.1, 1, 10, 100]:
        clf = LogisticRegression(C=C, max_iter=2000).fit(Z[D["train_idx"]], D["y"][D["train_idx"]])
        acc = (clf.predict(Z[D["val_idx"]]) == D["y"][D["val_idx"]]).mean()
        if acc > best[0]:
            best = (acc, C, clf)
    return best[2].predict_proba(Z), best[1]


def run_deepwalk(D, dim=128, num_walks=10, walk_len=80, window=10):
    rng = np.random.default_rng(SEED)
    nbrs = adjacency_lists(D["num_nodes"], D["edges_und"])
    walks = uniform_walks(nbrs, num_walks, walk_len, rng)
    w2v = Word2Vec(walks, vector_size=dim, window=window, min_count=0, sg=1, hs=1, negative=0,
                   workers=1, epochs=1, seed=SEED)
    Z = np.stack([w2v.wv[str(i)] for i in range(D["num_nodes"])])
    p, C = fit_lr(Z, D)
    return p, dict(C=C)


# ---------------- GCN ----------------
class GCN(nn.Module):
    def __init__(self, in_dim, hid, n_cls, p=0.5):
        super().__init__()
        self.c1, self.c2, self.p = GCNConv(in_dim, hid), GCNConv(hid, n_cls), p

    def forward(self, x, ei):
        x = F.dropout(x, self.p, self.training)
        x = F.relu(self.c1(x, ei))
        x = F.dropout(x, self.p, self.training)
        return self.c2(x, ei)


def train_full_batch(model, x, ei, D, epochs=200, lr=0.01, wd=5e-4):
    y = torch.tensor(D["y"], device=DEV)
    tr, va = torch.tensor(D["train_idx"], device=DEV), torch.tensor(D["val_idx"], device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(x, ei)[tr], y[tr]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(x, ei)[va].argmax(1) == y[va]).float().mean().item()
        if acc > best:
            best, best_ep, best_state = acc, ep + 1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return F.softmax(model(x, ei), 1).cpu().numpy(), dict(best_epoch=best_ep)


def run_gcn(D, hid=64):
    set_seed()
    x = torch.tensor(D["x"], device=DEV)
    ei = torch.tensor(D["edges_und"], device=DEV)
    m = GCN(x.shape[1], hid, D["num_classes"]).to(DEV)
    return train_full_batch(m, x, ei, D)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    args = ap.parse_args()
    for name in args.datasets:
        D = load_dataset(name)
        for meth, fn in [("MLP", run_mlp), ("DeepWalk", run_deepwalk), ("GCN", run_gcn)]:
            t = time.time()
            p, info = fn(D)
            r = evaluate(D["y"][D["test_idx"]], p[D["test_idx"]])
            rv = evaluate(D["y"][D["val_idx"]], p[D["val_idx"]])
            save_result(meth, name, r, dict(val_acc=rv["acc"], time_s=round(time.time() - t, 1), **info))
            print(f"{name:9s} {meth:9s} test acc {r['acc']:.4f} auc {r['auc']:.4f} | val acc {rv['acc']:.4f} | {info} | {time.time()-t:.1f}s", flush=True)
