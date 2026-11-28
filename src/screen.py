"""Exploration: screen many variants with 5 model-init seeds (same Keras split) to find what really helps.
Diagnostic only -- reports mean ± std of test acc/AUC; model selection per run is still best val epoch."""
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, APPNP, GATConv, SGConv, GCN2Conv
from torch_geometric.utils import dropout_edge, to_undirected, coalesce

from common import load_dataset, evaluate, set_seed, RESULTS_DIR
from baselines import GCN, DEV


# ---------------- models ----------------
class APPNPNet(nn.Module):
    def __init__(s, i, h, c, p=0.5, K=10, alpha=0.1):
        super().__init__(); s.l1, s.l2, s.p, s.prop = nn.Linear(i, h), nn.Linear(h, c), p, APPNP(K, alpha)
    def forward(s, x, ei):
        x = F.dropout(x, s.p, s.training); x = F.relu(s.l1(x)); x = F.dropout(x, s.p, s.training)
        return s.prop(s.l2(x), ei)


class GPRGNN(nn.Module):
    def __init__(s, i, h, c, p=0.5, K=10, alpha=0.1):
        super().__init__(); s.l1, s.l2, s.p, s.K = nn.Linear(i, h), nn.Linear(h, c), p, K
        g = alpha * (1 - alpha) ** np.arange(K + 1); g[-1] = (1 - alpha) ** K
        s.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32))
        s.prop = APPNP(1, 0.0)  # one normalized-propagation step (sym-norm with self loops)
    def forward(s, x, ei):
        x = F.dropout(x, s.p, s.training); x = F.relu(s.l1(x)); x = F.dropout(x, s.p, s.training)
        h = s.l2(x); out = s.gamma[0] * h
        for k in range(1, s.K + 1):
            h = s.prop(h, ei); out = out + s.gamma[k] * h
        return out


class GCNII(nn.Module):
    def __init__(s, i, h, c, p=0.5, L=8, alpha=0.1, theta=0.5):
        super().__init__(); s.inp, s.out, s.p = nn.Linear(i, h), nn.Linear(h, c), p
        s.convs = nn.ModuleList([GCN2Conv(h, alpha, theta, l + 1) for l in range(L)])
    def forward(s, x, ei):
        x = F.dropout(x, s.p, s.training); x0 = h = F.relu(s.inp(x))
        for cv in s.convs:
            h = F.dropout(h, s.p, s.training); h = F.relu(cv(h, x0, ei))
        return s.out(F.dropout(h, s.p, s.training))


class SGC(nn.Module):
    def __init__(s, i, h, c, K=2):
        super().__init__(); s.c = SGConv(i, c, K=K, cached=True)
    def forward(s, x, ei):
        return s.c(x, ei)


class GAT(nn.Module):
    def __init__(s, i, h, c, p=0.6):
        super().__init__(); s.c1, s.c2, s.p = GATConv(i, 8, heads=8, dropout=p), GATConv(64, c, heads=1, dropout=p), p
    def forward(s, x, ei):
        x = F.dropout(x, s.p, s.training); x = F.elu(s.c1(x, ei)); x = F.dropout(x, s.p, s.training)
        return s.c2(x, ei)


class DropEdgeWrap(nn.Module):
    def __init__(s, m, p=0.3):
        super().__init__(); s.m, s.p = m, p
    def forward(s, x, ei):
        if s.training:
            ei, _ = dropout_edge(ei, p=s.p, force_undirected=True)
        return s.m(x, ei)


# ---------------- graphs / features ----------------
def knn_graph(x, k):
    """Cosine kNN over (row-normalised) BoW: papers sharing words, i.e. 2-hop paper-word-paper paths."""
    z = F.normalize(x, dim=1)
    S = z @ z.T; S.fill_diagonal_(-1)
    nb = S.topk(k, dim=1).indices
    src = torch.arange(x.shape[0], device=x.device).repeat_interleave(k)
    return to_undirected(torch.stack([src, nb.reshape(-1)]))


def train(model, x, ei, D, lr=0.01, wd=5e-4, epochs=200, ls=0.0):
    y = torch.tensor(D["y"], device=DEV)
    tr, va = torch.tensor(D["train_idx"], device=DEV), torch.tensor(D["val_idx"], device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, state = -1, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(x, ei)[tr], y[tr], label_smoothing=ls).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(x, ei)[va].argmax(1) == y[va]).float().mean().item()
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return F.softmax(model(x, ei), 1).cpu().numpy(), best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    allres = {}
    for name in a.datasets:
        D = load_dataset(name); C = D["num_classes"]; yt = D["y"][D["test_idx"]]
        x = torch.tensor(D["x"], device=DEV)
        xn = x / x.sum(1, keepdim=True).clamp(min=1)
        ei = torch.tensor(D["edges_und"], device=DEV)
        F_ = x.shape[1]
        g_knn = {k: coalesce(torch.cat([ei, knn_graph(xn, k)], 1)) for k in [3, 5, 10]}
        V = {  # tag: (model factory, features, edges, train kwargs)
            "GCN": (lambda: GCN(F_, 64, C), x, ei, {}),
            "GCN rownorm": (lambda: GCN(F_, 64, C), xn, ei, {}),
            "GCN +LS0.1": (lambda: GCN(F_, 64, C), x, ei, dict(ls=0.1)),
            "GCN +DropEdge.3": (lambda: DropEdgeWrap(GCN(F_, 64, C)), x, ei, {}),
            "GCN drop.7": (lambda: GCN(F_, 64, C, p=0.7), x, ei, {}),
            "GCN lr.005 e400": (lambda: GCN(F_, 64, C), x, ei, dict(lr=0.005, epochs=400)),
            "GCN cite+kNN3": (lambda: GCN(F_, 64, C), x, g_knn[3], {}),
            "GCN cite+kNN5": (lambda: GCN(F_, 64, C), x, g_knn[5], {}),
            "GCN cite+kNN10": (lambda: GCN(F_, 64, C), x, g_knn[10], {}),
            "SGC K2": (lambda: SGC(F_, 64, C, 2), x, ei, dict(lr=0.2, wd=5e-5)),
            "APPNP": (lambda: APPNPNet(F_, 64, C), x, ei, {}),
            "APPNP rownorm": (lambda: APPNPNet(F_, 64, C), xn, ei, {}),
            "GPRGNN": (lambda: GPRGNN(F_, 64, C), x, ei, {}),
            "GCNII L8": (lambda: GCNII(F_, 64, C), x, ei, {}),
            "GAT": (lambda: GAT(F_, 64, C), x, ei, dict(lr=0.005)),
            # combinations of the individually-helpful pieces
            "GCN rn drop.7": (lambda: GCN(F_, 64, C, p=0.7), xn, ei, {}),
            "GCN rn drop.7 h128": (lambda: GCN(F_, 128, C, p=0.7), xn, ei, {}),
            "APPNP rn drop.7": (lambda: APPNPNet(F_, 64, C, p=0.7), xn, ei, {}),
            "GCNII rn": (lambda: GCNII(F_, 64, C), xn, ei, {}),
            "GPRGNN rn": (lambda: GPRGNN(F_, 64, C), xn, ei, {}),
            "GAT rn": (lambda: GAT(F_, 64, C), xn, ei, dict(lr=0.005)),
            "SGC K2 rn": (lambda: SGC(F_, 64, C, 2), xn, ei, dict(lr=0.2, wd=5e-5)),
        }
        if a.only:
            V = {k: v for k, v in V.items() if k in a.only}
        allres[name] = {}
        for tag, (mk, xx, ee, kw) in V.items():
            accs, aucs, Ps = [], [], []
            for s in range(a.seeds):
                set_seed(s)
                P, _ = train(mk().to(DEV), xx, ee, D, **kw)
                r = evaluate(yt, P[D["test_idx"]]); accs.append(r["acc"]); aucs.append(r["auc"]); Ps.append(P)
            ens = evaluate(yt, np.mean(Ps, 0)[D["test_idx"]])
            allres[name][tag] = dict(acc_mean=np.mean(accs), acc_std=np.std(accs), auc_mean=np.mean(aucs), ens_acc=ens["acc"], ens_auc=ens["auc"])
            print(f"{name:9s} {tag:18s} acc {np.mean(accs):.4f} ± {np.std(accs):.4f} | auc {np.mean(aucs):.4f} | "
                  f"{a.seeds}-seed ensemble acc {ens['acc']:.4f} auc {ens['auc']:.4f}", flush=True)
    json.dump(allres, open(f"{RESULTS_DIR}/screen.json", "w"), indent=2, default=float)
