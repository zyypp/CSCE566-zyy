"""LaTeX tables for the report, generated from result files (no hand-copied numbers).
  report/tab_data.tex : dataset statistics + where GCN fails   (results/analysis.json)
  report/tab_sens.tex : HomoGPR lambda / mask-rate sensitivity  (results/hg_l*_m*.json)
"""
import json
import os
import numpy as np

from common import RESULTS_DIR, ROOT
from final_config import HOMOGPR_CFG

A = json.load(open(f"{RESULTS_DIR}/analysis.json"))
pc = lambda v: f"{100 * v:.1f}"
rows = [
    ("Nodes / features / classes", lambda r: f"{r['nodes']} / {r['features']} / {r['classes']}"),
    ("Edges (undirected)", lambda r: f"{r['edges_undirected']}"),
    ("Train / val / test", lambda r: "/".join(map(str, r["split"]))),
    ("Edge homophily", lambda r: f"{r['edge_homophily']:.2f}"),
    ("Isolated nodes (\\%)", lambda r: pc(r["isolated"])),
    ("Val nodes w/ labelled nbr (\\%)", lambda r: pc(r["val_with_labelled_nbr"])),
    ("Label propagation, val acc", lambda r: pc(r["val_label_propagation_acc"])),
    ("\\midrule GCN test errors", lambda r: f"{r['gcn_errors']['n_wrong']} / {r['gcn_errors']['n_test']}"),
    ("\\quad node homophily, wrong / right", lambda r: f"{r['gcn_errors']['hom_wrong']:.2f} / {r['gcn_errors']['hom_right']:.2f}"),
    ("\\quad errors with homophily $<0.5$ (\\%)", lambda r: pc(r["gcn_errors"]["frac_wrong_hom_lt_half"])),
    ("GCN $\\neq$ MLP: GCN / MLP right (\\%)", lambda r: f"{pc(r['gcn_vs_mlp']['gcn_right_on_disagree'])} / {pc(r['gcn_vs_mlp']['mlp_right_on_disagree'])}"),
    ("Oracle GCN $\\lor$ MLP, test acc", lambda r: pc(r["gcn_vs_mlp"]["oracle_either"])),
]
t = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule", " & Cora & Citeseer\\\\", "\\midrule"]
for lab, f in rows:
    t.append(f"{lab} & {f(A['cora'])} & {f(A['citeseer'])}\\\\")
t += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(ROOT, "report", "tab_data.tex"), "w").write("\n".join(t) + "\n")

t = ["\\begin{tabular}{@{}cc ccc ccc@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Cora} & \\multicolumn{3}{c}{Citeseer}\\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
     "$\\lambda$ & $r$ & val & test & $\\rho$ & val & test & $\\rho$\\\\", "\\midrule"]
for lam in ["0", "0.3", "1", "3"]:
    for m in ["0.2", "0.5"]:
        cells = []
        for name in ["cora", "citeseer"]:
            r = json.load(open(f"{RESULTS_DIR}/hg_l{lam}_m{m}.json"))[name]
            sel = HOMOGPR_CFG[name]["lam"] == float(lam) and HOMOGPR_CFG[name]["mask_rate"] == float(m)
            v = f"{100 * r['mean_val']:.2f}"
            cells += [f"\\textbf{{{v}}}" if sel else v, f"{100 * r['mean_acc']:.2f}", f"{abs(np.mean(r['spearman'])) if abs(np.mean(r['spearman'])) < 0.005 else np.mean(r['spearman']):.2f}"]
        t.append(f"{lam} & {m} & " + " & ".join(cells) + "\\\\")
    if lam == "0":
        t.append("\\midrule")
t += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(ROOT, "report", "tab_sens.tex"), "w").write("\n".join(t) + "\n")
print(open(os.path.join(ROOT, "report", "tab_data.tex")).read()); print(open(os.path.join(ROOT, "report", "tab_sens.tex")).read())
