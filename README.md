# HomoGPR: Learning When to Trust Neighbours for Node Classification

CSCE566 Final Project, Problem 4: graph representation learning and node classification on **Cora** and **Citeseer**.
The metrics are accuracy and macro one-vs-rest AUC. The required benchmarks are DeepWalk and GCN.
The report is in [`report/main.pdf`](report/main.pdf).

**HomoGPR** puts a per-node *trust gate* on top of a generalized-PageRank (GPR) backbone. The gate is computed from the
visible training labels around a node and is supervised to predict the node's local homophily. It mixes the
propagated logits with the node's own logits, so that a node whose neighbours belong to other classes relies less
on them.

## Results (Keras 50/15/35 split, seed 42, test set)

| Method | Cora Acc | Cora AUC | Citeseer Acc | Citeseer AUC |
|---|---|---|---|---|
| MLP (features only) | 70.62 | 91.98 | 68.42 | 90.70 |
| DeepWalk + LR | 83.21 | 96.79 | 57.57 | 80.98 |
| GCN | 87.83 | 98.68 | 76.68 | 93.66 |
| **HomoGPR (ours)** | 88.46 | **98.89** | 78.57 | 94.03 |
| ablation: w/o gate (= GPRGNN, row-norm) | **88.98** | 98.83 | **79.00** | **94.12** |
| ablation: w/o aux. loss (λ=0) | 88.77 | 98.78 | 77.54 | 93.95 |

The report also gives the mean ± std over model seeds 0–4, the gate analysis and the low-label study. With 50 % of the
labels, the gate does not improve accuracy over its gate-free GPR ablation. We report this in the paper.

## Setup

```bash
conda create -n csce566 -c conda-forge python=3.11
conda activate csce566
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # or CPU wheel
pip install -r requirements.txt
bash scripts/get_data.sh      # extracts data/cora.tgz, data/citeseer.tgz
```

## Reproduce

All commands are run from the repository root. Logs and JSON files are written to `results/`.

| What | Command | Output |
|---|---|---|
| Final main table (Tab. 2) | `python src/final_main.py` | `results/final_main.{log,json}` |
| Low-label study (Fig. 3) | `python src/final_low_label.py --dataset cora --k 2` (k ∈ {2,5,10,20}, both datasets) | `results/final_low_*.json` |
| Gate / error analysis (Fig. 2, Tab. 1) | `python src/analysis.py` | `results/analysis.json` |
| Figures | `python src/make_figures.py` | `report/figs/*.pdf` |
| Tables 1 and 3 (data / failure analysis, sensitivity) | `python src/make_tables.py` | `report/tab_data.tex`, `report/tab_sens.tex` |
| HomoGPR hyper-parameter selection | `python src/homogpr.py --lam {0,0.3,1,3} --mask_rate {0.2,0.5} --tag ...` | `results/hg_*.{log,json}` |
| Baselines alone | `python src/baselines.py` | `results/baselines.log` |

Data loading and the split follow the Keras example exactly (`src/common.py`). Papers and classes are indexed by
sorted ID, the split is stratified per class into 50/15/35 with `np.random.default_rng(42)`, and the bag-of-words
features are used raw. In Citeseer, 17 citations point to papers that are missing from the content file and are dropped.

## Code map

| File | Content |
|---|---|
| `src/common.py` | data loader + split (Keras protocol), metrics |
| `src/baselines.py` | Keras-style MLP, DeepWalk + logistic regression, GCN |
| `src/homogpr.py` | **HomoGPR** (model, label statistics, masking, auxiliary loss) |
| `src/final_config.py` | selected HomoGPR hyper-parameters per dataset |
| `src/final_main.py`, `src/final_low_label.py`, `src/analysis.py`, `src/make_figures.py`, `src/make_tables.py` | final experiments, figures, tables |
| `src/screen.py` | screening of GNN variants (APPNP, GPRGNN, GCNII, GAT, SGC, DropEdge, kNN word graph, …) |
| `src/nodegpr.py` | per-hop node-adaptive GPR (earlier variant, gate without supervision) |
| `src/label_gcn.py` | GCN with masked labels as input + prediction recycling |
| `src/labelwalk.py`, `src/iter_labelwalk.py`, `src/lw_gcn.py`, `src/main_table.py`, `src/low_label.py` | early exploration: random walks on a paper–word–label graph, iterative pseudo-labelling, LabelWalk prior for GCN |

The exploration scripts are kept for transparency. Their logs are in `results/`, and the report summarises them under
"Other things we tried".
