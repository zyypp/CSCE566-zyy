"""Main-table experiment (Keras split, seed 42).

Fair comparison: GCN and our models share the SAME hyper-parameter grid; everything is selected
on validation accuracy (ties -> val AUC); test is evaluated once for the selected config.

  GCN            : X
  LW-GCN         : X + out-of-fold LabelWalk prior (round 0)
  Iter-LW-GCN    : loop r=1..R: confident LW-GCN predictions on unlabeled non-val nodes become
                   pseudo label-node edges -> recompute LabelWalk prior -> retrain GCN.
                   Round chosen on validation.
"""
import argparse, itertools, json, time
import numpy as np
import torch

from common import load_dataset, evaluate, save_result, set_seed, RESULTS_DIR
from baselines import GCN, train_full_batch, DEV
from lw_gcn import oof_prior
from iter_labelwalk import select_pseudo

GRID = list(itertools.product([64, 128], [0.5, 0.7], [5e-4, 1e-3]))  # hidden, dropout, weight decay


def tune(D, feats, tag):
    x = torch.tensor(np.concatenate([D["x"]] + feats, 1), dtype=torch.float32, device=DEV)
    ei = torch.tensor(D["edges_und"], device=DEV)
    best = None
    for hid, p, wd in GRID:
        set_seed()
        m = GCN(x.shape[1], hid, D["num_classes"], p=p).to(DEV)
        P, info = train_full_batch(m, x, ei, D, wd=wd)
        rv = evaluate(D["y"][D["val_idx"]], P[D["val_idx"]])
        key = (rv["acc"], rv["auc"])
        if best is None or key > best[0]:
            best = (key, P, dict(hidden=hid, dropout=p, wd=wd, **info))
    (va, vauc), P, cfg = best
    rt = evaluate(D["y"][D["test_idx"]], P[D["test_idx"]])
    print(f"  {tag:22s} val {va:.4f}/{vauc:.4f} | test {rt['acc']:.4f}/{rt['auc']:.4f} | {cfg}", flush=True)
    return dict(val_acc=va, val_auc=vauc, test=rt, cfg=cfg, P=P)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.3, 0.6, 0.9])
    a = ap.parse_args()
    log = {}
    for name in a.datasets:
        D = load_dataset(name); t = time.time()
        print(f"== {name}", flush=True)
        res = {"GCN": tune(D, [], "GCN (tuned)")}
        prior = oof_prior(D)
        res["LW-GCN"] = tune(D, [prior], "LW-GCN r0")
        pool = np.setdiff1d(np.arange(D["num_nodes"]), np.concatenate([D["train_idx"], D["val_idx"]]))
        rounds = [res["LW-GCN"]]
        P = res["LW-GCN"]["P"]
        for r in range(1, a.rounds + 1):
            ps = select_pseudo(P, pool, a.fracs[min(r, len(a.fracs)) - 1], True, D["num_classes"])
            pacc = (ps[1] == D["y"][ps[0]]).mean()
            prior = oof_prior(D, pseudo=ps)
            out = tune(D, [prior], f"Iter-LW-GCN r{r} (ps {len(ps[0])}, {pacc:.3f})")
            out["pseudo_n"], out["pseudo_acc"] = int(len(ps[0])), float(pacc)
            rounds.append(out); P = out["P"]
        bi = max(range(len(rounds)), key=lambda i: (rounds[i]["val_acc"], rounds[i]["val_auc"]))
        res["Iter-LW-GCN"] = dict(rounds[bi], best_round=bi)
        print(f"  -> Iter-LW-GCN best round {bi}: test {rounds[bi]['test']}  ({time.time()-t:.0f}s)", flush=True)
        for m in ["GCN", "LW-GCN", "Iter-LW-GCN"]:
            r = res[m]
            save_result(m + " (tuned)" if m == "GCN" else m, name, r["test"],
                        dict(val_acc=r["val_acc"], **r["cfg"], **({"best_round": r["best_round"]} if "best_round" in r else {})))
        log[name] = {m: {k: v for k, v in r.items() if k != "P"} for m, r in res.items()}
        log[name]["rounds"] = [{k: v for k, v in r.items() if k != "P"} for r in rounds]
        json.dump(log[name], open(f"{RESULTS_DIR}/main_table_{name}.json", "w"), indent=2, default=float)
