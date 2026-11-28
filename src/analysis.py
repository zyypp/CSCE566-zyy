"""Analysis numbers used in the report (writes results/analysis.json):
  - dataset statistics and edge homophily
  - what GCN ignores: labeled-neighbour vote / label propagation accuracy on val
  - GCN error analysis (node homophily of wrong vs right test nodes)
  - HomoGPR gate: Spearman(beta, true node homophily) over 6 seeds, beta and accuracy per homophily bin (seed 42)
True node homophily uses ground-truth labels of ALL neighbours and is used ONLY for analysis, never by any model.
"""
import json
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

from common import load_dataset, RESULTS_DIR
from final_main import gcn, gpr_rn
from baselines import run_mlp
from homogpr import run_homogpr, true_homophily
from final_config import HOMOGPR_CFG

BINS = [0.0, 0.25, 0.5, 0.75, 1.0001]
out = {}
for name in ["cora", "citeseer"]:
    D = load_dataset(name); N, C = D["num_nodes"], D["num_classes"]
    te, va, tr = D["test_idx"], D["val_idx"], D["train_idx"]
    s, t = D["edges_und"]
    hom = true_homophily(D)
    r = dict(nodes=N, features=int(D["x"].shape[1]), classes=C, edges_directed=int(D["edges"].shape[1]),
             edges_undirected=int(len(s) // 2), dropped_edges=int(D["n_dropped_edges"]),
             split=[len(tr), len(va), len(te)], edge_homophily=float((D["y"][s] == D["y"][t]).mean()),
             isolated=float((np.bincount(s, minlength=N) == 0).mean()))
    # labels GCN never sees as input
    A = sp.csr_matrix((np.ones(len(s)), (s, t)), shape=(N, N))
    Y = np.zeros((N, C)); Y[tr, D["y"][tr]] = 1
    S1 = np.asarray(A @ Y)[va]; cov = S1.sum(1) > 0
    r["val_1hop_label_vote"] = dict(coverage=float(cov.mean()), acc_on_covered=float((S1[cov].argmax(1) == D["y"][va][cov]).mean()))
    deg = np.asarray(A.sum(1)).ravel() + 1; Dm = sp.diags(1 / np.sqrt(deg)); Ah = Dm @ (A + sp.eye(N)) @ Dm
    Z = Y.copy()
    for _ in range(10):
        Z = 0.9 * (Ah @ Z) + 0.1 * Y
    r["val_label_propagation_acc"] = float((Z[va].argmax(1) == D["y"][va]).mean())
    # GCN error analysis (seed 42)
    Pg = gcn(D, 42); wrong = te[Pg[te].argmax(1) != D["y"][te]]; right = te[Pg[te].argmax(1) == D["y"][te]]
    r["gcn_errors"] = dict(n_wrong=len(wrong), n_test=len(te), hom_wrong=float(np.nanmean(hom[wrong])),
                           hom_right=float(np.nanmean(hom[right])), frac_wrong_hom_lt_half=float((hom[wrong] < 0.5).mean()))
    # GCN vs features-only MLP (seed 42): how often could the node's own features rescue a GCN error?
    from common import set_seed
    set_seed(42); Pm = run_mlp(D)[0]
    g = Pg[te].argmax(1) == D["y"][te]; m = Pm[te].argmax(1) == D["y"][te]; dis = Pg[te].argmax(1) != Pm[te].argmax(1)
    r["gcn_vs_mlp"] = dict(oracle_either=float((g | m).mean()), n_disagree=int(dis.sum()),
                           gcn_right_on_disagree=float(g[dis].mean()), mlp_right_on_disagree=float(m[dis].mean()),
                           gcn_wrong_mlp_right=int((~g & m).sum()), gcn_right_mlp_wrong=int((g & ~m).sum()))
    # val nodes with >=1 labelled 1-hop neighbour (train labels)
    r["val_with_labelled_nbr"] = float(cov.mean())
    # HomoGPR gate behaviour
    cfg = HOMOGPR_CFG[name]; ok = ~np.isnan(hom[te])
    rhos, rhos0 = [], []
    for seed in [42, 0, 1, 2, 3, 4]:
        P, _, beta = run_homogpr(D, seed=seed, **cfg)
        rhos.append(float(spearmanr(beta[te][ok], hom[te][ok]).correlation))
        _, _, beta0 = run_homogpr(D, seed=seed, lam=0.0, mask_rate=cfg["mask_rate"])
        rhos0.append(float(spearmanr(beta0[te][ok], hom[te][ok]).correlation))
        if seed == 42:
            P42, beta42 = P, beta
    Pgpr = gpr_rn(D, 42)
    bins = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        idx = te[(hom[te] >= lo) & (hom[te] < hi)]
        f = lambda P: float((P[idx].argmax(1) == D["y"][idx]).mean()) if len(idx) else float("nan")
        bins.append(dict(lo=lo, hi=min(hi, 1.0), n=int(len(idx)), beta_mean=float(beta42[idx].mean()) if len(idx) else float("nan"),
                         beta_std=float(beta42[idx].std()) if len(idx) else float("nan"),
                         acc_gcn=f(Pg), acc_gpr=f(Pgpr), acc_homogpr=f(P42)))
    r["gate"] = dict(spearman_by_seed=rhos, spearman_mean=float(np.mean(rhos)),
                     spearman_no_aux_by_seed=rhos0, spearman_no_aux_mean=float(np.mean(rhos0)), bins=bins)
    out[name] = r
    print(name, json.dumps(r, indent=1, default=float), flush=True)
json.dump(out, open(f"{RESULTS_DIR}/analysis.json", "w"), indent=2, default=float)
