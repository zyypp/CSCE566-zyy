"""LabelGCN: labels as message-passing inputs + prediction-recycling loop.

Input of node v = [x_v || l_v], where l_v is
  - one-hot(y_v) if v's label is visible (equivalent to linking v to a learnable label node:
    the first GCN layer's weight rows for l_v are the label-node embeddings), else
  - 0 in the first pass; in recycling pass t>=1, the (detached) soft prediction of pass t-1.
Training (each epoch): random half of the training nodes keep their label visible, the other half is
masked and carries the loss -> the model must infer a label from neighbours' labels + features, never
copy its own. Inference: all training labels visible; val/test labels never visible.
Same GCN hyper-parameters as the GCN baseline (2 layers, hidden 64, dropout .5, lr .01, wd 5e-4, 200 epochs).
Number of recycling passes chosen on validation accuracy.
"""
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F

from common import load_dataset, evaluate, save_result, set_seed, SEED
from baselines import GCN, DEV


def forward(model, x, ei, lab_in, visible, n_cls, recycle):
    """lab_in: N x C one-hot for visible nodes, zeros elsewhere; visible: bool N."""
    out = model(torch.cat([x, lab_in], 1), ei)
    for _ in range(recycle):
        soft = F.softmax(out, 1).detach()
        l = torch.where(visible[:, None], lab_in, soft)
        out = model(torch.cat([x, l], 1), ei)
    return out


def run_labelgcn(D, recycle=1, mask_rate=0.5, hid=64, p=0.5, lr=0.01, wd=5e-4, epochs=200, seed=SEED):
    set_seed(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    N, C = D["num_nodes"], D["num_classes"]
    x = torch.tensor(D["x"], device=DEV)
    ei = torch.tensor(D["edges_und"], device=DEV)
    y = torch.tensor(D["y"], device=DEV)
    tr = torch.tensor(D["train_idx"], device=DEV)
    va = torch.tensor(D["val_idx"], device=DEV)
    onehot = F.one_hot(y, C).float()

    def inputs(vis_idx):
        visible = torch.zeros(N, dtype=torch.bool, device=DEV); visible[vis_idx] = True
        return onehot * visible[:, None], visible

    model = GCN(x.shape[1] + C, hid, C, p=p).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    lab_full, vis_full = inputs(tr)  # inference: all train labels visible
    best, best_state, best_ep = -1, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        perm = tr[torch.randperm(len(tr), generator=g).to(DEV)]
        k = int(len(perm) * (1 - mask_rate))
        vis_idx, loss_idx = perm[:k], perm[k:]
        lab_in, visible = inputs(vis_idx)
        out = forward(model, x, ei, lab_in, visible, C, recycle)
        F.cross_entropy(out[loss_idx], y[loss_idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (forward(model, x, ei, lab_full, vis_full, C, recycle)[va].argmax(1) == y[va]).float().mean().item()
        if acc > best:
            best, best_ep, best_state = acc, ep + 1, {k_: v.clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        P = F.softmax(forward(model, x, ei, lab_full, vis_full, C, recycle), 1).cpu().numpy()
    return P, dict(best_epoch=best_ep, recycle=recycle, mask_rate=mask_rate)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--recycle", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--mask_rate", type=float, default=0.5)
    a = ap.parse_args()
    for name in a.datasets:
        D = load_dataset(name)
        yv, yt = D["y"][D["val_idx"]], D["y"][D["test_idx"]]
        rows = []
        for r in a.recycle:
            t = time.time()
            P, info = run_labelgcn(D, recycle=r, mask_rate=a.mask_rate)
            rv, rt = evaluate(yv, P[D["val_idx"]]), evaluate(yt, P[D["test_idx"]])
            rows.append(((rv["acc"], rv["auc"]), rt, info))
            print(f"{name} recycle={r}: val {rv['acc']:.4f}/{rv['auc']:.4f} | test {rt['acc']:.4f}/{rt['auc']:.4f} | {info} {time.time()-t:.1f}s", flush=True)
        (va, vauc), rt, info = max(rows, key=lambda r: r[0])
        save_result("LabelGCN", name, rt, dict(val_acc=va, **info))
        print(f"==> {name} LabelGCN (recycle={info['recycle']}) TEST acc {rt['acc']:.4f} auc {rt['auc']:.4f}", flush=True)
