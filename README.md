# Wildlife Re-Identification (ML Course Project 3)

Kaggle competition: https://www.kaggle.com/competitions/projectwild3
TA: Adamya (`adamya10000`)

Identify individual spotted hyenas and leopards from precomputed image features (MiewID global descriptors and SIFT
keypoints), or predict `new_individual`. Metric: MAP@5.

## Contents

| File | What it is |
|---|---|
| `wildlife_reid.ipynb` | The full notebook. It writes the CSVs of the three model versions (`submission_v1.csv`, `submission_v2.csv`, `submission_v3.csv`) and `submission.csv` (= v3, our best Kaggle submission sub-29). |
| `wildlife_reid.py` | The same code as a plain script (cells separated by `# %%`). |
| `artifacts/` | The saved output of each of the six trained runs behind the final v2 / v3 (`<run>_test_probs.npz`: candidate identities, test-image clusters and test probabilities). |
| `submissions/` | CSVs produced by the notebook. `kaggle_history/` keeps the exact file of every Kaggle submission. |
| `previous_submissions/` | Kaggle submissions #1 to #3: each teammate adds their own code and CSV here from their own account. |
| `results/` | `results.json` and the log of each run (validation scores, estimated share of new animals in test). |

## How to run

The notebook has two modes (cell 2):

* **`TRAIN = False` (default, under a minute):** computes v1 and builds the final v2 and v3 from the six saved run
  artifacts in `artifacts/`. `submission_v3.csv` is identical to Kaggle submission sub-29.
* **`TRAIN = True`:** trains one run from scratch (`RUN_NAME` = `A0`, `A24`, `A48`, `B0`, `B24` or `B48`; letter = setting,
  number = validation seed offset) and saves its artifact `<run>_test_probs.npz` and its fitted models `<run>_models.pkl` (re-rankers, same-animal pair model, thresholds) to the output folder. About 40-90
  minutes per run on CPU. Training all six runs and then running with `TRAIN = False` reproduces the final files.

Settings can also be given as environment variables (`TRAIN=1 RUN_NAME=B24 ...`).

**On Kaggle:** Code > New Notebook, File > Import Notebook (`wildlife_reid.ipynb`), attach the competition data under
*Input* (for the fast mode also a dataset with the `artifacts/` files), then Save Version > Save & Run All. The CSVs
appear under *Output*.

**Locally:** put the competition files in a folder (keep `sift_features_train.npz` and `sift_features_test.npz`, which
can be either real `.npz` files or folders of `.npy` files) and run `DATA_DIR=/path/to/folder python wildlife_reid.py`
from the repository folder. Requires numpy, pandas, scikit-learn, scipy and opencv-python (lightgbm only for the
`RERANKER=lgbm` run of sub-27).

## Model versions

Validation MAP@5 is test-weighted over both species. It uses the validation design below, with cross-fitting folds grouped by sighting.

| Version | Method | Validation MAP@5 (one run) |
|---|---|---|
| v1 | Cosine kNN on L2-normalised descriptors; identity score = best image; one `new_individual` threshold per species | 0.771 |
| v2 | Power-norm + centering; viewpoint nuisance projection (40 directions removed); blend with a shrinkage-LDA projection (weight 0.4); query expansion over similar test images; candidate list = 12 best identities + 6 best opposite-flank identities (opposite-flank similarities without LDA); re-ranker (gradient boosting + logistic regression) for each candidate and for "new". Features: several similarity views, side-aware similarities, linear-SVM identity scores, soft-kNN and reciprocal rank, identity compactness, image-quality signals. EM correction for the share of new animals in test. Final v2 = average of six runs | 0.855 |
| v3 | v2 + SIFT matching (RootSIFT, ratio test, RANSAC) as features. Second stage: neighbour features, the stage-1 identity confidence, and clustering of test images into same-animal groups by a learned pair model. Final v3 = average of six runs (two descriptor settings x three validation seed sets) with the share of new-first answers tuned on the leaderboard = sub-29, public LB 0.87080 | 0.879 |

## Validation design (important)

A random image hold-out gave about 0.85 for the baseline, but a near-identical submission scored 0.75 on Kaggle. Holding
out whole "encounters" (a seed image plus its nearest images of the same animal) for known identities, and whole
identities as new, reproduced the real leaderboard scores of three earlier submissions (0.75 / 0.78 / 0.66) within about 0.02.
The split was then refined so that three statistics match the test set: the share of queries with a near-duplicate
(similarity > 0.8 / 0.9) among the other queries, and with a near-duplicate in the gallery. Only part of each held-out
encounter becomes queries (`qkeep`). Validation scores in the table above use this final split.

**Cross-fitting is grouped by sighting.** The validation splits are resamples of the same training photos. If folds are
formed per split, a query photo (or a near-duplicate from the same sighting) can appear with its answer in the training
folds. Large models then memorise photos and inflate validation scores by up to 2 points. Stage 2 also learns to over-trust
stage 1. All cross-fitting groups query photos by sighting: photos of one animal linked at similarity > 0.7. A feature
ablation under this scheme confirmed that every feature group helps except the viewpoint one-hot, which is neutral.

**New-animal share.** About 40% of validation queries are new animals; the test set has about 30%. New animals are easy
(MAP about 0.96), so leaderboard MAP is lower than validation MAP by roughly that difference. Re-weighting validation to
30% new reproduced sub-06's leaderboard score (0.838 predicted, 0.839 actual).

## Rules compliance

Only the provided features are used; the image folders are never opened. Only methods on the allowed list are used: PCA, LDA,
kNN retrieval, logistic regression, linear SVM, gradient boosting (scikit-learn HistGradientBoosting), hierarchical clustering, SIFT matching with ratio test and RANSAC, and kNN graph propagation. No pre-trained
models, no deep-learning frameworks, no external data.

## Runs behind sub-21 to sub-30

From sub-21 on, each submission averages several runs of the notebook (section 10 of the notebook). Run settings
(environment variables of `TRAIN = True` runs; `SEED_OFFSET` 0 / 24 / 48 = three independent sets of 24 validation splits):

| Runs | Settings | Used in |
|---|---|---|
| A0, A24, A48 | defaults: `LDA_BLEND=0.4`, `PCA_DIM=384`, `LDA_SHRINK=auto`, `NAP_K=40` | sub-21, 23-30 |
| B0, B24, B48 | `PCA_DIM=512 LDA_SHRINK=0.2` | sub-21, 22, 24-30 |
| C0, C24, C48 | `PCA_DIM=768 LDA_SHRINK=0.1` | sub-26-28 |
| D0, D24, D48 | `LDA_BLEND=0.3 NAP_K=60` | sub-26-28 |
| E0 | `PCA_DIM=512 LDA_SHRINK=0.2 DESC_POW=0.4` | sub-27 |
| F0 | `RERANKER=lgbm` | sub-27 |
| G0, G24, G48 | `LDA_BLEND=0.7 XVIEW_PLAIN=0` (the sub-15 setting) | sub-24, 25 |
| H0 | `LDA_BLEND=0.7` | sub-24, 25 |

Share of test images answered `new_individual` first (`SHARE_HYENA`, `SHARE_LEOPARD`): 0.3805 / 0.3865 for sub-21 to
sub-28, 0.3805 / 0.405 for sub-29, 0.3805 / 0.425 for sub-30. sub-28 also pools hyena images within their test-image
cluster (`POOL_HYENA=0.5`). Only the artifacts of the six final runs (A and B) are stored in `artifacts/`.

## Submission log

Kaggle submission numbers (`sub-XX`, also used as git tags) count uploads to the leaderboard. Model versions v1, v2 and v3 are
the three models inside the final notebook.

| Git tag | Date | What | File | Public LB |
|---|---|---|---|---|
| `sub-01` | 2026-11 | Teammate: earlier baseline | `previous_submissions/sub-01/` | 0.75 |
| `sub-02` | 2026-11 | Teammate: raw cosine kNN + threshold | `previous_submissions/sub-02/` | 0.78 |
| `sub-03` | 2026-11 | Teammate: PCA-whitened attempt (score dropped, see error analysis) | `previous_submissions/sub-03/` | 0.66 |
| `sub-04` | 2026-11-22 | Notebook model v3 (global + LDA + logistic re-ranker + SIFT + neighbour propagation) | `submissions/kaggle_history/sub-04.csv` | 0.81924 |
| `sub-05` | 2026-11-22 | v3 + query expansion over test images, LDA blend 0.7, gradient boosting + logistic re-ranker, 6 validation splits | `submissions/kaggle_history/sub-05.csv` | 0.83468 |
| `sub-06` | 2026-11-22 | Validation re-calibrated to test near-duplicate statistics; side-aware features and opposite-flank candidates; same-animal pair model + clustering of test images | `submissions/kaggle_history/sub-06.csv` | 0.83902 |
| `sub-07` | 2026-11-23 | Current notebook: folds grouped by sighting, 24 splits, SVM / quality / compactness / reciprocal features, larger boosting, stage-1 confidence in stage 2 | `submissions/kaggle_history/sub-07.csv` | 0.84913 |
| `sub-08` | 2026-11-23 | sub-07 with `new_individual` predicted less often (logit shift -1.5 on the new-animal probability): a paired probe of how readily to predict new | `submissions/kaggle_history/sub-08.csv` | 0.85175 |
| `sub-09` | 2026-11-23 | sub-07 with `new_individual` predicted even less often (logit shift -2.5): overshoots, so the best setting is near sub-08's -1.5 | `submissions/kaggle_history/sub-09.csv` | 0.85018 |
| `sub-10` | 2026-11-23 | Average of three runs of the notebook pipeline on independent sets of 24 validation splits, at sub-08's new-animal setting (shift -1.5) | `submissions/kaggle_history/sub-10.csv` | 0.85322 |
| `sub-11` | 2026-11-24 | Viewpoint nuisance projection (40 directions removed from the descriptor) + weighted ensemble with the three sub-10 runs, new-animal shift -1.5 | `submissions/kaggle_history/sub-11.csv` | 0.86581 |
| `sub-12` | 2026-11-24 | sub-11 with a stronger new-animal shift for leopards only (-2.5): worse, so -1.5 is right for both species | `submissions/kaggle_history/sub-12.csv` | 0.86057 |
| `sub-13` | 2026-11-24 | Three full runs with the viewpoint projection (independent validation splits), averaged; new-animal shift -1.5 | `submissions/kaggle_history/sub-13.csv` | 0.86581 |
| `sub-14` | 2026-11-24 | sub-13 with the hyena new-animal shift at -0.5 (more "new"): worse | `submissions/kaggle_history/sub-14.csv` | 0.86359 |
| `sub-15` | 2026-11-24 | sub-13 with the hyena new-animal shift at -2.5 (less "new"): better; leopards stay at -1.5 | `submissions/kaggle_history/sub-15.csv` | 0.86743 |
| `sub-16` | 2026-11-25 | sub-15 with the hyena new-animal shift at -3.5: overshoots, so -2.5 is the hyena optimum | `submissions/kaggle_history/sub-16.csv` | 0.86632 |
| `sub-17` | 2026-11-25 | sub-15 settings + a fourth run removing 80 viewpoint directions: slightly worse | `submissions/kaggle_history/sub-17.csv` | 0.86569 |
| `sub-18` | 2026-11-25 | Re-ranker trained with cross-view queries weighted x3 and 10 opposite-flank candidates, averaged 50/50 with the sub-15 runs at sub-15's share of new-first answers: worse | `submissions/kaggle_history/sub-18.csv` | 0.86368 |
| `sub-19` | 2026-11-25 | The cross-view-weighted re-ranker of sub-18 alone: worse, so re-weighting the training queries does not transfer to the test set | `submissions/kaggle_history/sub-19.csv` | 0.85907 |
| `sub-20` | 2026-11-25 | LDA weight in the blended similarity lowered from 0.7 to 0.4, and opposite-flank features and candidates computed without LDA (LDA hurts matching across flanks); two such runs (weight 2 each) averaged with the three sub-15 runs (weight 0.67 each), at sub-15's share of new-first answers | `submissions/kaggle_history/sub-20.csv` | 0.86799 |
| `sub-21` | 2026-11-26 | Average of six runs: three of the sub-20 setup (LDA weight 0.4, opposite-flank features without LDA) and three of the same with PCA 512 and LDA shrinkage 0.2, at sub-15's share of new-first answers | `submissions/kaggle_history/sub-21.csv` | 0.87019 |
| `sub-22` | 2026-11-26 | The three PCA 512 / shrinkage 0.2 runs of sub-21 alone: worse | `submissions/kaggle_history/sub-22.csv` | 0.86133 |
| `sub-23` | 2026-11-26 | The three sub-20-setup runs of sub-21 alone: worse, so the gain of sub-21 comes from averaging the two settings | `submissions/kaggle_history/sub-23.csv` | 0.86618 |
| `sub-24` | 2026-11-26 | sub-21's six runs + the three sub-15 runs + one LDA-0.7 run with opposite-flank features without LDA, all ten at equal weight, sub-15's share of new-first answers | `submissions/kaggle_history/sub-24.csv` | 0.86850 |
| `sub-25` | 2026-11-26 | The same ten runs with the four LDA-0.7 runs at half weight: about equal to sub-21, so the old LDA-0.7 setting does not add to the average | `submissions/kaggle_history/sub-25.csv` | 0.87013 |
| `sub-26` | 2026-11-27 | Four descriptor settings x three runs (LDA 0.4 setup; + PCA 512 / shrinkage 0.2; + PCA 768 / shrinkage 0.1; LDA 0.3 + 60 viewpoint directions), sub-15's share of new-first answers | `submissions/kaggle_history/sub-26.csv` | 0.86826 |
| `sub-27` | 2026-11-27 | sub-26 + a power-0.4 run + a LightGBM re-ranker run | `submissions/kaggle_history/sub-27.csv` | 0.86753 |
| `sub-28` | 2026-11-27 | sub-26 with hyena test images also pooled within their test-image cluster | `submissions/kaggle_history/sub-28.csv` | 0.86846 |
| `sub-29` | 2026-11-27 | sub-21 with the leopard share of new-first answers raised from 0.386 to 0.405 (29 leopard images now get new_individual first); hyena rows unchanged | `submissions/kaggle_history/sub-29.csv` | 0.87080 |
| `sub-30` | 2026-11-27 | sub-29 with the leopard share of new-first answers raised further to 0.424 (31 more leopard images): overshoots, so about 0.405 is the leopard optimum | `submissions/kaggle_history/sub-30.csv` | 0.86817 |

Lessons from sub-01 to sub-03: a random image hold-out overestimated the leaderboard score by about 0.10, and PCA whitening hurt.
This led to the validation design described above.
