# Reproducing sub-21 to sub-30

From sub-21 on, every submission is an average of several runs of `wildlife_reid.py`, combined with `ensemble.py`.
A run is one full execution of the notebook with the settings below given as environment variables. Each run writes
**`test_probs.pkl`** (test probabilities) to its output folder, so run each one in its own folder.

| Runs | Settings (environment variables) | Seeds (`SEED_OFFSET`) |
|---|---|---|
| A0, A24, A48 | defaults: `LDA_BLEND=0.4`, `PCA_DIM=384`, `LDA_SHRINK=auto`, `NAP_K=40` | 0, 24, 48 |
| B0, B24, B48 | `PCA_DIM=512 LDA_SHRINK=0.2` | 0, 24, 48 |
| C0, C24, C48 | `PCA_DIM=768 LDA_SHRINK=0.1` | 0, 24, 48 |
| D0, D24, D48 | `LDA_BLEND=0.3 NAP_K=60` | 0, 24, 48 |
| E0 | `PCA_DIM=512 LDA_SHRINK=0.2 DESC_POW=0.4` | 0 |
| F0 | `RERANKER=lgbm` (LightGBM instead of scikit-learn gradient boosting) | 0 |
| G0, G24, G48 | `LDA_BLEND=0.7 XVIEW_PLAIN=0` (the sub-15 setting) | 0, 24, 48 |
| H0 | `LDA_BLEND=0.7` | 0 |

Example (locally): `mkdir B24 && cd B24 && DATA_DIR=/path/to/data SEED_OFFSET=24 PCA_DIM=512 LDA_SHRINK=0.2 python ../wildlife_reid.py`.
On Kaggle: `import os; os.environ.update(SEED_OFFSET='24', PCA_DIM='512', LDA_SHRINK='0.2')` in the first cell, then Run All.

## Averaging
`python ensemble.py OUT.csv SHARE_HYENA SHARE_LEOPARD run/test_probs.pkl:weight ...`
The two shares are the fractions of hyena / leopard test images that get `new_individual` as first guess.
Below, `X:w` stands for `X/test_probs.pkl:w`; `A*:1` means A0, A24 and A48 each with weight 1.

| Sub | Command | Public LB |
|---|---|---|
| sub-21 | `ensemble.py sub-21.csv 0.3805 0.3865 A*:1 B*:1` | 0.87019 |
| sub-22 | `ensemble.py sub-22.csv 0.3805 0.3865 B*:1` | 0.86133 |
| sub-23 | `ensemble.py sub-23.csv 0.3805 0.3865 A*:1` | 0.86618 |
| sub-24 | `ensemble.py sub-24.csv 0.3805 0.3865 A*:1 B*:1 G*:1 H0:1` | 0.86850 |
| sub-25 | `ensemble.py sub-25.csv 0.3805 0.3865 A*:1 B*:1 G*:0.5 H0:0.5` | 0.87013 |
| sub-26 | `ensemble.py sub-26.csv 0.3805 0.3865 A*:0.3333 B*:0.3333 C*:0.3333 D*:0.3333` | 0.86826 |
| sub-27 | `ensemble.py sub-27.csv 0.3805 0.3865 A*:0.3333 B*:0.3333 C*:0.3333 D*:0.3333 E0:1 F0:1` | 0.86753 |
| sub-28 | `POOL_HYENA=0.5 ensemble.py sub-28.csv 0.3805 0.3865 A*:0.3333 B*:0.3333 C*:0.3333 D*:0.3333` | 0.86846 |
| sub-29 | `ensemble.py sub-29.csv 0.3805 0.405 A*:1 B*:1` | 0.87080 |
| sub-30 | `ensemble.py sub-30.csv 0.3805 0.425 A*:1 B*:1` | 0.86817 |

With the runs' `test_probs.pkl` files, every command above reproduces the submitted file exactly.
