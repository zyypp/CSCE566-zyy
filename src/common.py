"""Data loading (following the Keras gnn_citations tutorial), metrics, utilities."""
import os
import json
import fcntl
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(name):
    """Load Cora/Citeseer as in https://keras.io/examples/graph/gnn_citations/.

    - paper ids -> 0..N-1 by sorted unique id
    - class names -> 0..C-1 by sorted name
    - features: raw binary bag-of-words (no normalization)
    - edges: (source=citing, target=cited); citations referencing papers
      missing from .content are dropped (17 edges in Citeseer, 0 in Cora)
    - split: stratified per class, 50% train / 15% val / rest test,
      rng = np.random.default_rng(42)
    """
    d = os.path.join(DATA_DIR, name)
    content = pd.read_csv(os.path.join(d, f"{name}.content"), sep="\t", header=None, dtype=str)
    n_feat = content.shape[1] - 2
    content.columns = ["paper_id"] + [f"term_{i}" for i in range(n_feat)] + ["subject"]
    cites = pd.read_csv(os.path.join(d, f"{name}.cites"), sep="\t", header=None,
                        names=["target", "source"], dtype=str)

    paper_ids = sorted(content["paper_id"].unique())
    paper_idx = {pid: i for i, pid in enumerate(paper_ids)}
    class_values = sorted(content["subject"].unique())
    class_idx = {c: i for i, c in enumerate(class_values)}

    n_raw = len(cites)
    cites = cites[cites["source"].isin(paper_idx) & cites["target"].isin(paper_idx)]
    n_dropped = n_raw - len(cites)
    src = cites["source"].map(paper_idx).to_numpy()
    dst = cites["target"].map(paper_idx).to_numpy()

    srt = content.assign(_i=content["paper_id"].map(paper_idx)).sort_values("_i")
    x = srt[[f"term_{i}" for i in range(n_feat)]].to_numpy(dtype=np.float32)
    y = srt["subject"].map(class_idx).to_numpy()

    # Keras split: groupby subject on the papers table (file order), shuffle ids per class
    rng = np.random.default_rng(SEED)
    tr, va, te = [], [], []
    for _, group in content.groupby("subject"):
        ids = group["paper_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = int(0.50 * n), int(0.15 * n)
        tr.append(ids[:n_tr]); va.append(ids[n_tr:n_tr + n_va]); te.append(ids[n_tr + n_va:])
    to_idx = lambda arrs: np.array([paper_idx[p] for p in np.concatenate(arrs)])
    train_idx, val_idx, test_idx = to_idx(tr), to_idx(va), to_idx(te)

    edges = np.stack([src, dst])  # directed: citing -> cited
    und = np.concatenate([edges, edges[::-1]], axis=1)
    und = np.unique(und[:, und[0] != und[1]], axis=1)  # undirected, no self-loops, deduped

    return dict(name=name, x=x, y=y, edges=edges, edges_und=und,
                train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
                classes=class_values, num_nodes=len(paper_ids), num_classes=len(class_values),
                n_dropped_edges=n_dropped)


def evaluate(y_true, prob):
    """Accuracy and macro one-vs-rest AUC from class-probability matrix."""
    prob = np.asarray(prob, dtype=np.float64)
    prob = prob / prob.sum(1, keepdims=True)
    return dict(acc=float(accuracy_score(y_true, prob.argmax(1))),
                auc=float(roc_auc_score(y_true, prob, multi_class="ovr", average="macro")))


def save_result(method, dataset, metrics, extra=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "results.json")
    with open(path + ".lock", "w") as lk:  # several experiments may run in parallel
        fcntl.flock(lk, fcntl.LOCK_EX)
        allr = json.load(open(path)) if os.path.exists(path) else {}
        allr.setdefault(dataset, {})[method] = dict(**metrics, **(extra or {}))
        json.dump(allr, open(path, "w"), indent=2, default=float)


if __name__ == "__main__":
    for n in ["cora", "citeseer"]:
        D = load_dataset(n)
        print(n, "nodes", D["num_nodes"], "feat", D["x"].shape[1], "classes", D["num_classes"],
              "edges(dir)", D["edges"].shape[1], "edges(und,dedup)", D["edges_und"].shape[1] // 2,
              "dropped", D["n_dropped_edges"],
              "split", len(D["train_idx"]), len(D["val_idx"]), len(D["test_idx"]))
