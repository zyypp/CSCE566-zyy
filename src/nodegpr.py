"""NodeGPR: node-adaptive generalized PageRank propagation, gated by labeled-neighbour statistics.

GPRGNN:   out_v = sum_k gamma_k * (A_hat^k H)_v             (one global filter for all nodes)
NodeGPR:  out_v = sum_k (gamma_k + delta_{v,k}) * (A_hat^k H)_v
          delta_v = tanh(gate(c_v)) * s,   gate initialised to output 0  -> starts exactly as GPRGNN.
Gate context c_v:
  'hop'   : [softmax(h_0) , softmax(h_1), ..., softmax(h_K)]_v          (DAGNN-like, label-free)
  'label' : 'hop' + labeled-neighbour statistics: normalised class histogram of visible labels among 1-hop and
            2-hop neighbours, their entropies, log #labeled neighbours, and agreement of each histogram with
            the node's own feature prediction softmax(h_0).
Label masking (as LabelGCN): each epoch a random half of the training nodes is visible (feeds the statistics),
the loss is computed on the other half; at inference all training labels are visible. Labels never enter the
features -- they only decide *how much to trust each propagation hop* for each node.
"""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP
from torch_geometric.utils import to_torch_coo_tensor

from common import load_dataset, evaluate, save_result, set_seed, RESULTS_DIR, SEED
from baselines import DEV


class NodeGPR(nn.Module):
    def __init__(s, i, h, c, n_ctx, p=0.5, K=10, alpha=0.1, gate_hidden=32, scale=1.0, gate=True):
        super().__init__()
        s.l1, s.l2, s.p, s.K, s.scale, s.use_gate = nn.Linear(i, h), nn.Linear(h, c), p, K, scale, gate
        g = alpha * (1 - alpha) ** np.arange(K + 1); g[-1] = (1 - alpha) ** K
        s.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32))
        s.prop = APPNP(1, 0.0)
        if gate:
            s.gate = nn.Sequential(nn.Linear(n_ctx, gate_hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(gate_hidden, K + 1))
            nn.init.zeros_(s.gate[-1].weight); nn.init.zeros_(s.gate[-1].bias)

    def forward(s, x, ei, lab_ctx=None, return_delta=False):
        x = F.dropout(x, s.p, s.training); x = F.relu(s.l1(x)); x = F.dropout(x, s.p, s.training)
        h = s.l2(x); hs = [h]
        for _ in range(s.K):
            h = s.prop(h, ei); hs.append(h)
        H = torch.stack(hs, 1)  # N x (K+1) x C
        w = s.gamma[None, :].expand(H.shape[0], -1)
        delta = None
        if s.use_gate:
            ctx = [F.softmax(H, -1).detach().reshape(H.shape[0], -1)]
            if lab_ctx is not None:
                ctx.append(lab_ctx)
            delta = torch.tanh(s.gate(torch.cat(ctx, 1))) * s.scale
            w = w + delta
        out = (w[:, :, None] * H).sum(1)
        return (out, delta) if return_delta else out


def label_context(A1, A2, visible, y_onehot, p0):
    """Labeled-neighbour statistics from VISIBLE labels only."""
    Yv = y_onehot * visible[:, None]
    feats = []
    for A in (A1, A2):
        cnt = torch.sparse.mm(A, Yv)
        n = cnt.sum(1, keepdim=True)
        hist = cnt / n.clamp(min=1)
        ent = -(hist * (hist + 1e-12).log()).sum(1, keepdim=True)
        agree = (hist * p0).sum(1, keepdim=True)
        feats += [hist, ent, torch.log1p(n), agree]
    return torch.cat(feats, 1)


def adjacencies(D, N):
    ei = torch.tensor(D["edges_und"], device=DEV)
    A1 = to_torch_coo_tensor(ei, size=(N, N)).coalesce()
    A2 = torch.sparse.mm(A1, A1).coalesce()
    # 2-hop: exclude self and binarise
    idx, val = A2.indices(), A2.values()
    keep = idx[0] != idx[1]
    A2 = torch.sparse_coo_tensor(idx[:, keep], torch.ones(int(keep.sum()), device=DEV), (N, N)).coalesce()
    return ei, A1.float(), A2


def run_nodegpr(D, mode="label", seed=SEED, rownorm=True, mask_rate=0.5, hid=64, p=0.5, lr=0.01, wd=5e-4,
                epochs=200, K=10, alpha=0.1, scale=1.0):
    """mode: 'gpr' (no gate = GPRGNN), 'hop' (label-free gate), 'label' (gate + labeled-neighbour stats)."""
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    N, C = D["num_nodes"], D["num_classes"]
    X = D["x"] / np.maximum(D["x"].sum(1, keepdims=True), 1) if rownorm else D["x"]
    x = torch.tensor(X, dtype=torch.float32, device=DEV)
    y = torch.tensor(D["y"], device=DEV); Y1 = F.one_hot(y, C).float()
    tr, va = torch.tensor(D["train_idx"], device=DEV), torch.tensor(D["val_idx"], device=DEV)
    ei, A1, A2 = adjacencies(D, N)
    use_lab = mode == "label"
    n_ctx = (K + 1) * C + (2 * (C + 3) if use_lab else 0)
    model = NodeGPR(x.shape[1], hid, C, n_ctx, p=p, K=K, alpha=alpha, scale=scale, gate=mode != "gpr").to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    vis_full = torch.zeros(N, dtype=torch.bool, device=DEV); vis_full[tr] = True

    def fwd(visible, return_delta=False):
        ctx = None
        if use_lab:
            with torch.no_grad():  # p0 = feature-only prediction (hop 0), used for agreement features
                was = model.training; model.eval()
                xx = F.relu(model.l1(x)); p0 = F.softmax(model.l2(xx), 1)
                model.train(was)
            ctx = label_context(A1, A2, visible, Y1, p0)
        return model(x, ei, ctx, return_delta)

    best, state, best_ep = -1, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        if use_lab:
            perm = tr[torch.randperm(len(tr), generator=g).to(DEV)]
            k = int(len(perm) * (1 - mask_rate))
            visible = torch.zeros(N, dtype=torch.bool, device=DEV); visible[perm[:k]] = True
            loss_idx = perm[k:]
        else:
            visible, loss_idx = vis_full, tr
        F.cross_entropy(fwd(visible)[loss_idx], y[loss_idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (fwd(vis_full)[va].argmax(1) == y[va]).float().mean().item()
        if acc > best:
            best, best_ep, state = acc, ep + 1, {k_: v.clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        out, delta = fwd(vis_full, return_delta=True)
    info = dict(best_epoch=best_ep, mode=mode, gamma=model.gamma.detach().cpu().numpy().round(3).tolist())
    return F.softmax(out, 1).cpu().numpy(), info, (None if delta is None else delta.cpu().numpy())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--modes", nargs="+", default=["gpr", "hop", "label"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3, 4])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--mask_rate", type=float, default=0.5)
    ap.add_argument("--tag", default="nodegpr")
    a = ap.parse_args()
    out = {}
    for name in a.datasets:
        D = load_dataset(name); yt = D["y"][D["test_idx"]]
        out[name] = {}
        for mode in a.modes:
            rs, vs = [], []
            for s in a.seeds:
                P, info, _ = run_nodegpr(D, mode=mode, seed=s, scale=a.scale, mask_rate=a.mask_rate)
                rs.append(evaluate(yt, P[D["test_idx"]])); vs.append(evaluate(D["y"][D["val_idx"]], P[D["val_idx"]])["acc"])
            A = np.array([[r["acc"], r["auc"]] for r in rs]); V = np.array(vs)
            out[name][mode] = dict(seed42=rs[0], val42=V[0], mean_val=V[1:].mean(), mean_acc=A[1:, 0].mean(), std_acc=A[1:, 0].std(), mean_auc=A[1:, 1].mean())
            print(f"{name:9s} {mode:6s} scale {a.scale} mask {a.mask_rate} | VAL seed42 {V[0]:.4f} mean {V[1:].mean():.4f} | test seed42 {A[0,0]:.4f}/{A[0,1]:.4f} | seeds0-4 acc {A[1:,0].mean():.4f} ± {A[1:,0].std():.4f} auc {A[1:,1].mean():.4f}", flush=True)
    json.dump(out, open(f"{RESULTS_DIR}/{a.tag}.json", "w"), indent=2, default=float)
