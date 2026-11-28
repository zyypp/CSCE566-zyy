"""Final HomoGPR configuration per dataset, selected by mean validation accuracy over model seeds 0-4
among supervised-gate configs (lambda in {0.3,1,3} x mask_rate in {0.2,0.5}); see results/hg_*.log."""
HOMOGPR_CFG = {"cora": dict(lam=0.3, mask_rate=0.2), "citeseer": dict(lam=3.0, mask_rate=0.5)}
