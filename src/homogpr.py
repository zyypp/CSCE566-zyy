"""HomoGPR: GPR propagation with an explicit, label-supervised "trust-your-neighbours" gate.

  out_v  = (1 - beta_v) * h0_v  +  beta_v * sum_k gamma_k (A_hat^k H)_v
  beta_v = sigmoid(g(c_v))  in (0,1)

c_v (no own label!): visible-labeled-neighbour statistics (1-/2-hop class histograms, entropies, log counts) and their
agreement with the node's feature prediction softmax(h0) and with the GPR prediction (both detached), i.e. label-based
estimates of the node's local homophily.
Auxiliary supervision: for training nodes in the loss half (labels masked from the inputs), the observed homophily
  hom_v = fraction of visible labeled 1-hop neighbours whose label == y_v      (nodes with >=1 such neighbour)
is the regression target of beta_v (BCE, weight lam). lam = 0 -> unsupervised gate (ablation).
Label masking each epoch as in LabelGCN/NodeGPR; at inference all training labels visible, val/test never.
"""
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.nn import APPNP

from common import load_dataset, evaluate, save_result, set_seed, RESULTS_DIR, SEED
from baselines import DEV
from nodegpr import adjacencies


def lab_stats(A1, A2, visible, Y1, p0, pg):
    Yv = Y1 * visible[:, None]
    f = []
    for A in (A1, A2):
        cnt = torch.sparse.mm(A, Yv); n = cnt.sum(1, keepdim=True); hist = cnt / n.clamp(min=1)
        has = (n > 0).float()
        f += [hist, -(hist * (hist + 1e-12).log()).sum(1, keepdim=True), torch.log1p(n), has,
              (hist * p0).sum(1, keepdim=True), (hist * pg).sum(1, keepdim=True)]
    return torch.cat(f, 1)


class HomoGPR(nn.Module):
    def __init__(s, i, h, c, p=0.5, K=10, alpha=0.1, gate_hidden=32, beta_init=0.9):
        super().__init__()
        s.l1, s.l2, s.p, s.K = nn.Linear(i, h), nn.Linear(h, c), p, K
        g = alpha * (1 - alpha) ** np.arange(K + 1); g[-1] = (1 - alpha) ** K
        s.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32))
        s.prop = APPNP(1, 0.0)
        s.gate = nn.Sequential(nn.Linear(2 * (c + 5), gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, 1))
        nn.init.zeros_(s.gate[-1].weight); nn.init.constant_(s.gate[-1].bias, float(np.log(beta_init / (1 - beta_init))))

    def encode(s, x):
        x = F.dropout(x, s.p, s.training); x = F.relu(s.l1(x)); x = F.dropout(x, s.p, s.training)
        return s.l2(x)

    def forward(s, x, ei, stats_fn):
        h0 = s.encode(x); h = h0; out = s.gamma[0] * h0
        for k in range(1, s.K + 1):
            h = s.prop(h, ei); out = out + s.gamma[k] * h
        ctx = stats_fn(F.softmax(h0, 1).detach(), F.softmax(out, 1).detach())
        beta = torch.sigmoid(s.gate(ctx)).squeeze(1)
        return (1 - beta[:, None]) * h0 + beta[:, None] * out, beta


def run_homogpr(D, lam=1.0, mask_rate=0.5, seed=SEED, hid=64, p=0.5, lr=0.01, wd=5e-4, epochs=200, beta_init=0.9):
    set_seed(seed); g = torch.Generator().manual_seed(seed)
    N, C = D["num_nodes"], D["num_classes"]
    X = D["x"] / np.maximum(D["x"].sum(1, keepdims=True), 1)
    x = torch.tensor(X, dtype=torch.float32, device=DEV)
    y = torch.tensor(D["y"], device=DEV); Y1 = F.one_hot(y, C).float()
    tr, va = torch.tensor(D["train_idx"], device=DEV), torch.tensor(D["val_idx"], device=DEV)
    ei, A1, A2 = adjacencies(D, N)
    model = HomoGPR(x.shape[1], hid, C, p=p, beta_init=beta_init).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    vis_full = torch.zeros(N, dtype=torch.bool, device=DEV); vis_full[tr] = True

    def fwd(visible):
        return model(x, ei, lambda p0, pg: lab_stats(A1, A2, visible, Y1, p0, pg))

    best, state, best_ep = -1, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        perm = tr[torch.randperm(len(tr), generator=g).to(DEV)]
        k = int(len(perm) * (1 - mask_rate))
        visible = torch.zeros(N, dtype=torch.bool, device=DEV); visible[perm[:k]] = True
        li = perm[k:]
        out, beta = fwd(visible)
        loss = F.cross_entropy(out[li], y[li])
        if lam > 0:
            Yv = Y1 * visible[:, None]
            cnt = torch.sparse.mm(A1, Yv)[li]; n = cnt.sum(1)
            hom = (cnt * Y1[li]).sum(1) / n.clamp(min=1)
            m = n > 0
            loss = loss + lam * F.binary_cross_entropy(beta[li][m].clamp(1e-6, 1 - 1e-6), hom[m])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (fwd(vis_full)[0][va].argmax(1) == y[va]).float().mean().item()
        if acc > best:
            best, best_ep, state = acc, ep + 1, {k_: v.clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        out, beta = fwd(vis_full)
    return F.softmax(out, 1).cpu().numpy(), dict(best_epoch=best_ep, lam=lam, mask_rate=mask_rate), beta.cpu().numpy()


def true_homophily(D):
    N = D["num_nodes"]; s, t = D["edges_und"]
    deg = np.bincount(s, minlength=N); same = np.zeros(N); np.add.at(same, s, (D["y"][s] == D["y"][t]).astype(float))
    return np.where(deg > 0, same / np.maximum(deg, 1), np.nan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mask_rate", type=float, default=0.5)
    ap.add_argument("--beta_init", type=float, default=0.9)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="homogpr")
    a = ap.parse_args()
    out = {}
    for name in a.datasets:
        D = load_dataset(name); te = D["test_idx"]; yt = D["y"][te]; hom = true_homophily(D)
        rs, vs, rho, lo_acc, beta_lo, beta_hi = [], [], [], [], [], []
        for s in a.seeds:
            P, info, beta = run_homogpr(D, lam=a.lam, mask_rate=a.mask_rate, seed=s, beta_init=a.beta_init)
            rs.append(evaluate(yt, P[te])); vs.append(evaluate(D["y"][D["val_idx"]], P[D["val_idx"]])["acc"])
            ok = ~np.isnan(hom[te]); rho.append(spearmanr(beta[te][ok], hom[te][ok]).correlation)
            lo = te[hom[te] < 0.5]; hi = te[hom[te] >= 0.5]
            lo_acc.append((P[lo].argmax(1) == D["y"][lo]).mean()); beta_lo.append(beta[lo].mean()); beta_hi.append(beta[hi].mean())
        A = np.array([[r["acc"], r["auc"]] for r in rs]); V = np.array(vs)
        out[name] = dict(seed42=rs[0], val42=V[0], mean_val=V[1:].mean(), mean_acc=A[1:, 0].mean(), std_acc=A[1:, 0].std(),
                         mean_auc=A[1:, 1].mean(), spearman=rho, lowhom_acc=np.mean(lo_acc), beta_lo=np.mean(beta_lo), beta_hi=np.mean(beta_hi))
        print(f"{name:9s} lam {a.lam} mask {a.mask_rate} binit {a.beta_init} | VAL s42 {V[0]:.4f} mean {V[1:].mean():.4f} | test s42 {A[0,0]:.4f}/{A[0,1]:.4f} "
              f"| mean {A[1:,0].mean():.4f}±{A[1:,0].std():.4f} auc {A[1:,1].mean():.4f} | rho(beta,hom) {np.round(rho,2)} "
              f"| beta lo/hi {np.mean(beta_lo):.3f}/{np.mean(beta_hi):.3f} | lowhom acc {np.mean(lo_acc):.4f}", flush=True)
    json.dump(out, open(f"{RESULTS_DIR}/{a.tag}.json", "w"), indent=2, default=float)
