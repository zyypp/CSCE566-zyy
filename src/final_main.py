"""Final main table (Keras split). Seed 42 for every method; plus mean±std over model seeds 0-4 for the GNNs."""
import json
import numpy as np
import torch

from common import load_dataset, evaluate, set_seed, RESULTS_DIR
from baselines import run_mlp, run_deepwalk, run_gcn, DEV
from screen import train, GPRGNN
from homogpr import run_homogpr, true_homophily
from final_config import HOMOGPR_CFG


def gpr_rn(D, seed):
    set_seed(seed)
    X = D["x"] / np.maximum(D["x"].sum(1, keepdims=True), 1)
    x = torch.tensor(X, dtype=torch.float32, device=DEV); ei = torch.tensor(D["edges_und"], device=DEV)
    return train(GPRGNN(x.shape[1], 64, D["num_classes"]).to(DEV), x, ei, D)[0]


def gcn(D, seed):
    set_seed(seed)
    from baselines import GCN, train_full_batch
    x = torch.tensor(D["x"], device=DEV); ei = torch.tensor(D["edges_und"], device=DEV)
    return train_full_batch(GCN(x.shape[1], 64, D["num_classes"]).to(DEV), x, ei, D)[0]


if __name__ == "__main__":
    out = {}
    for name in ["cora", "citeseer"]:
        D = load_dataset(name); te, va = D["test_idx"], D["val_idx"]; yt, yv = D["y"][te], D["y"][va]
        cfg = HOMOGPR_CFG[name]; hom = true_homophily(D); lo = te[hom[te] < 0.5]
        M = {
            "MLP": lambda s: run_mlp(D)[0],
            "DeepWalk": lambda s: run_deepwalk(D)[0],
            "GCN": lambda s: gcn(D, s),
            "GPRGNN-rn (ablation: no gate)": lambda s: gpr_rn(D, s),
            "HomoGPR, lambda=0 (ablation: no aux loss)": lambda s: run_homogpr(D, lam=0.0, mask_rate=cfg["mask_rate"], seed=s)[0],
            "HomoGPR (ours)": lambda s: run_homogpr(D, seed=s, **cfg)[0],
        }
        out[name] = {}
        for m, f in M.items():
            P = f(42)
            r = dict(test=evaluate(yt, P[te]), val=evaluate(yv, P[va]), lowhom_acc=float((P[lo].argmax(1) == D["y"][lo]).mean()))
            if m not in ("MLP", "DeepWalk"):
                R = [evaluate(yt, f(s)[te]) for s in range(5)]
                r["seeds0_4"] = dict(acc_mean=np.mean([x["acc"] for x in R]), acc_std=np.std([x["acc"] for x in R]),
                                     auc_mean=np.mean([x["auc"] for x in R]), auc_std=np.std([x["auc"] for x in R]))
            out[name][m] = r
            sm = r.get("seeds0_4")
            print(f"{name:9s} {m:44s} seed42 test acc {r['test']['acc']:.4f} auc {r['test']['auc']:.4f} | val {r['val']['acc']:.4f} | low-hom acc {r['lowhom_acc']:.3f}"
                  + (f" | seeds0-4 acc {sm['acc_mean']:.4f}±{sm['acc_std']:.4f} auc {sm['auc_mean']:.4f}±{sm['auc_std']:.4f}" if sm else ""), flush=True)
    json.dump(out, open(f"{RESULTS_DIR}/final_main.json", "w"), indent=2, default=float)
