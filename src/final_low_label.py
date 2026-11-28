"""Final low-label analysis: k labels/class drawn from the Keras training set (rng 42); val/test unchanged; seed 42."""
import argparse
import json
import numpy as np

from common import load_dataset, evaluate, RESULTS_DIR, SEED
from baselines import run_deepwalk
from final_main import gcn, gpr_rn
from homogpr import run_homogpr
from labelwalk import run as lw_run
from iter_labelwalk import run_iterative
from final_config import HOMOGPR_CFG

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--k", type=int, required=True)
a = ap.parse_args()
D0 = load_dataset(a.dataset)
rng = np.random.default_rng(SEED)
tr = np.concatenate([rng.choice(D0["train_idx"][D0["y"][D0["train_idx"]] == c], a.k, replace=False) for c in range(D0["num_classes"])])
D = dict(D0, train_idx=tr); te = D["test_idx"]; yt = D["y"][te]
LW = dict(w_cite=1.0, w_word=0.25, w_label=2.0)
res = {}
res["DeepWalk"] = evaluate(yt, run_deepwalk(D)[0][te])
res["GCN"] = evaluate(yt, gcn(D, 42)[te])
res["GPRGNN-rn"] = evaluate(yt, gpr_rn(D, 42)[te])
res["HomoGPR"] = evaluate(yt, run_homogpr(D, seed=42, **HOMOGPR_CFG[a.dataset])[0][te])
res["LabelWalk"] = evaluate(yt, lw_run(D, **LW)[0][te])
P, info, hist = run_iterative(D, **LW, rounds=6, step=0.15, verbose=False)
res["IterLabelWalk"] = dict(**evaluate(yt, P[te]), **info, pseudo_acc_by_round=[h["pseudo_acc"] for h in hist])
print(f"{a.dataset} k={a.k:2d}: " + " | ".join(f"{m} {r['acc']:.4f}/{r['auc']:.4f}" for m, r in res.items()), flush=True)
json.dump(res, open(f"{RESULTS_DIR}/final_low_{a.dataset}_k{a.k}.json", "w"), indent=2, default=float)
