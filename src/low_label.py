"""Low-label analysis: subsample k labels per class from the Keras training set (val/test unchanged)
and compare GCN, LabelWalk and Iterative LabelWalk."""
import json
import numpy as np
from common import load_dataset, evaluate, RESULTS_DIR, SEED
from baselines import run_gcn, run_deepwalk, fit_lr, adjacency_lists, uniform_walks
from gensim.models import Word2Vec
from labelwalk import run as lw_run
from iter_labelwalk import run_iterative

LW = dict(w_cite=1.0, w_word=0.25, w_label=2.0)
out = {}
for name in ["cora", "citeseer"]:
    D0 = load_dataset(name)
    out[name] = {}
    # DeepWalk embedding is label-free: learn once per dataset, refit LR per k (same settings as baseline)
    walks = uniform_walks(adjacency_lists(D0["num_nodes"], D0["edges_und"]), 10, 80, np.random.default_rng(SEED))
    w2v = Word2Vec(walks, vector_size=128, window=10, min_count=0, sg=1, hs=1, negative=0, workers=1, epochs=1, seed=SEED)
    Zdw = np.stack([w2v.wv[str(i)] for i in range(D0["num_nodes"])])
    for k in [2, 5, 10, 20]:
        rng = np.random.default_rng(SEED)
        tr = np.concatenate([rng.choice(D0["train_idx"][D0["y"][D0["train_idx"]] == c], k, replace=False)
                             for c in range(D0["num_classes"])])
        D = dict(D0, train_idx=tr)
        yt = D["y"][D["test_idx"]]
        res = {}
        P, _ = fit_lr(Zdw, D); res["DeepWalk"] = evaluate(yt, P[D["test_idx"]])
        P, _ = run_gcn(D); res["GCN"] = evaluate(yt, P[D["test_idx"]])
        P, _, _ = lw_run(D, **LW); res["LabelWalk"] = evaluate(yt, P[D["test_idx"]])
        P, info, hist = run_iterative(D, **LW, rounds=6, step=0.15, verbose=False)
        res["IterLabelWalk"] = dict(**evaluate(yt, P[D["test_idx"]]), **info,
                                    pseudo_acc_by_round=[h["pseudo_acc"] for h in hist])
        out[name][k] = res
        print(f"{name} k={k:2d}: " + " | ".join(f"{m} {r['acc']:.4f}/{r['auc']:.4f}" for m, r in res.items())
              + f" | best round {info['best_round']}", flush=True)
json.dump(out, open(f"{RESULTS_DIR}/low_label.json", "w"), indent=2)
