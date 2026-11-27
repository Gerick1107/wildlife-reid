# %% [markdown]
# # Wildlife Re-Identification (Project 3): hyenas and leopards
#
# This notebook builds **three model versions** and writes one Kaggle submission CSV for each:
#
# | Version | What it does |
# |---|---|
# | **v1 (baseline)** | L2-normalised MiewID descriptors, cosine nearest neighbour, identity score = best image, `new_individual` inserted by a single tuned similarity threshold per species. |
# | **v2** | Better embedding (power-norm + centering, blended with a shrinkage-LDA projection), query expansion with similar test images, identity score = max image sim + centroid sim, and a **re-ranker (gradient boosting + logistic regression)**: one model scores each candidate identity, one model scores "new individual", using gallery and test-to-test similarity features. Probabilities are corrected for the different share of new animals in test (EM prior adjustment). |
# | **v3** | v2 + **SIFT keypoint matching** (RootSIFT, ratio test, RANSAC homography) between each test image and the closest gallery images of every candidate identity; inlier counts become extra features for both models. Then a second stage: **neighbour propagation** between test images (photos of the same sighting help each other). |
#
# Validation: there is no validation file, so we hold out data from `train.csv` in a way that mimics the test set
# (some identities fully held out as "new", some images of known identities held out as queries). The split
# settings were picked so that validation similarity statistics match those of the test set (see the analysis cell).
#
# Only the provided features are used (the image folders are never opened). Allowed methods only: PCA, LDA, kNN retrieval, logistic regression, gradient boosting (scikit-learn HistGradientBoosting), SIFT matching with ratio test and RANSAC.
#
# **Final models.** v2 and v3 are each the average of six runs of the training pipeline below: two descriptor settings
# (A: LDA weight 0.4, PCA 384; B: LDA weight 0.4, PCA 512, LDA shrinkage 0.2) x three independent sets of 24 validation
# splits (seed offsets 0, 24, 48). The final v3 is our best Kaggle submission (sub-29, public 0.87080).
#
# **Two modes.**
# * `TRAIN = False` (default, a few minutes): computes v1, then builds v2 and v3 from the six saved run artifacts
#   (`artifacts/<run>_test_probs.npz`, the test probabilities each trained run produced).
# * `TRAIN = True` (40-90 minutes per run): trains one run (`RUN_NAME`, e.g. `B24`) from scratch and saves its artifact and its fitted
#   models to the output folder. Training all six runs and then running with `TRAIN = False` reproduces the final files.

# %%
import os, time, json, warnings
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings('ignore')

SEED = 42
TRAIN = os.environ.get('TRAIN', '0') == '1'   # True: train one run and save its artifact; False: build final files from saved artifacts
RUN_NAME = os.environ.get('RUN_NAME', 'A0')     # run to train: setting letter (A or B) + seed offset (0, 24 or 48)
FINAL_RUNS = os.environ.get('FINAL_RUNS', 'A0,A24,A48,B0,B24,B48').split(',')   # runs averaged into the final v2 / v3
FINAL_SHARE = {'hyena': float(os.environ.get('SHARE_HYENA', 0.3805)), 'leopard': float(os.environ.get('SHARE_LEOPARD', 0.405))}
# share of test images answered new_individual first, tuned on the public leaderboard (hyena: sub-14..16; leopard: sub-12, 29, 30)
_RUN_SETTINGS = {'A': {}, 'B': {'PCA_DIM': '512', 'LDA_SHRINK': '0.2'}}.get(RUN_NAME[0], {})
SEED_OFFSET = int(os.environ.get('SEED_OFFSET', RUN_NAME[1:] or 0))   # runs of the final ensemble use 0, 24 and 48
VAL_SEEDS = list(range(SEED_OFFSET, SEED_OFFSET + 24))   # random validation splits (more = more training data for the re-ranker)
# Validation split settings: fraction of identities held out as "new", fraction of a known identity's images held out,
# cap on images per identity, and `mix` = share of known identities whose held-out images form one "encounter"
# (a seed image plus its nearest images of the same animal) instead of random images. mix=1 reproduced the friends'
# real leaderboard scores (0.75 / 0.66) best, i.e. test photos of known animals come from different sightings.
# `qkeep` = share of a held-out sighting / new animal that becomes queries (the rest is dropped), so that the query set has
# as few near-duplicate siblings as the real test set. Both settings were chosen so that three statistics match the
# test set: share of queries with another query above 0.8 / 0.9 similarity, and with a gallery image above 0.8.
SPLIT_CFG = {
    'hyena':   dict(new_frac=0.20, qfrac=0.30, cap=None, mix=1.0, qkeep=0.55),
    'leopard': dict(new_frac=0.25, qfrac=0.30, cap=20, mix=0.8, qkeep=0.55),
}
LDA_BLEND = float(os.environ.get('LDA_BLEND', 0.4))   # weight of the LDA similarity in the blended similarity (0.7 until sub-19)
NAP_K = int(os.environ.get('NAP_K', 40))   # viewpoint directions removed from the descriptor (nuisance attribute projection); 0 = off
DESC_POW = float(os.environ.get('DESC_POW', 0.5))   # power normalisation of the descriptor (0.5 = signed square root)
NAP_SIGHT_K = {}     # sighting directions removed per species (tested: hurts in the full pipeline, so off)
PCA_DIM = int(os.environ.get('PCA_DIM', _RUN_SETTINGS.get('PCA_DIM', 384)))        # PCA dimension before LDA
LDA_SHRINK = os.environ.get('LDA_SHRINK', _RUN_SETTINGS.get('LDA_SHRINK', 'auto'))   # LDA covariance shrinkage ('auto' = Ledoit-Wolf, or a number)
LDA_SHRINK = LDA_SHRINK if LDA_SHRINK == 'auto' else float(LDA_SHRINK)
CENTROID_W = 0.15    # weight of identity-centroid similarity
KC = 12              # candidate identities per query passed to the re-ranker (by similarity)
KX = 6               # extra candidates from the side-normalised opposite-flank ranking
XVIEW_PLAIN = os.environ.get('XVIEW_PLAIN', '1') == '1'   # opposite-flank similarities from the viewpoint-projected descriptor without LDA (LDA hurts cross-flank matching; off until sub-19)
RERANKER = os.environ.get('RERANKER', 'hgb')   # gradient boosting inside the re-ranker: 'hgb' (scikit-learn) or 'lgbm' (LightGBM, used in one run of sub-27)
RICH_FEATS = True    # extra similarity views and relative-to-best features for the re-ranker
CLF_FEATS = True     # identity classifier (linear SVM) scores as re-ranker features
RECIP_FEATS = True   # soft-kNN identity probabilities and reciprocal-rank features
COMPACT_FEATS = True # similarity relative to how alike each animal's own photos are
VP_ONEHOT = True     # query viewpoint category as re-ranker input
QUALITY_FEATS = True # image-quality signals (descriptor norm, keypoint count, cut-out size) as re-ranker input
TOPCAND_QF = False   # facts about the 3 best candidates as inputs of the "new animal" model (tested: no gain)
TOPCAND_COLS = lambda nf: [2, 4, 5] + list(range(nf - 13, nf))   # max sim, same-view sim, #photos, side features
QE_TAU, QE_W = 0.4, 0.5   # query expansion: average each query with its similar (> QE_TAU) query images
HGB_W = 0.7          # re-ranker = HGB_W * gradient boosting + (1 - HGB_W) * logistic regression
N_FOLDS = 4          # cross-fitting folds (grouped by sighting)
GB_ITERS, GB_LEAVES = 600, 63   # gradient boosting size (more helps once there are 16 validation splits of training data)
USE_SIFT = True      # v3; set False to skip SIFT (v3 is then not produced)
SIFT_IMGS_PER_ID = 3 # gallery images per candidate identity that are SIFT-matched
SIFT_RATIO = 0.8
N_JOBS = os.cpu_count() or 4
OUT_DIR = '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'
SEARCH_ROOTS = [os.environ.get('DATA_DIR', ''), '/kaggle/input', '.']

def find(name, required=True):
    """Find a data file (or a folder of that name: Kaggle unpacks .npz archives into folders of .npy files)."""
    for root0 in SEARCH_ROOTS:
        if root0 and os.path.isdir(root0):
            for root, dirs, files in os.walk(root0, followlinks=True):
                if name in files or name in dirs:
                    return os.path.join(root, name)
                dirs[:] = [d for d in dirs if 'images' not in d and not d.endswith('.npz')]   # never descend into image folders
    if required:
        raise FileNotFoundError(name)
    return None

t0 = time.time()
print('cpus', N_JOBS, '| output dir', OUT_DIR)

# %% [markdown]
# ## 1. Load data

# %%
train = pd.read_csv(find('train.csv'))
test = pd.read_csv(find('test.csv'))
F = np.load(find('miewid_features.npy')).astype(np.float32)
ids_df = pd.read_csv(find('miewid_ids.csv'))
row_of = {k: i for i, k in enumerate(ids_df.iloc[:, 0].astype(str))}
for d in (train, test):
    d['viewpoint'] = d['viewpoint'].fillna('unknown').astype(str)
Xtr = F[[row_of[i] for i in train['id']]]
Xte = F[[row_of[i] for i in test['id']]]
print('train', train.shape, 'test', test.shape, 'features', F.shape)
print(train.groupby('species').identity.agg(['count', 'nunique']))

# Image-quality signals derived from the provided features: raw descriptor norm, number of SIFT keypoints and the
# extent of the keypoints (cut-out size). Low-quality photos have lower similarity to everything, which should not be
# read as "new animal".
def quality_table():
    qt = {}
    norms = np.linalg.norm(F, axis=1)
    for path, ids_ in [(find('sift_features_train.npz', False), train['id']), (find('sift_features_test.npz', False), test['id'])]:
        if path is None:
            continue
        if os.path.isdir(path):
            get = lambda k: np.load(os.path.join(path, k + '.npy')); keys = None
        else:
            z = np.load(path); keys = set(z.files); get = lambda k: z[k]
        for i in ids_:
            try:
                xy = np.asarray(get(f'{i}_xy'), np.float32).reshape(-1, 2)
            except (KeyError, FileNotFoundError):
                xy = np.zeros((0, 2), np.float32)
            w_, h_ = (xy.max(0) if len(xy) else (0.0, 0.0))
            qt[i] = (np.log1p(len(xy)), np.log1p(w_), np.log1p(h_), np.log((w_ + 1) / (h_ + 1)))
    out = {i: (np.log(norms[row_of[i]]),) + qt.get(i, (0.0, 0.0, 0.0, 0.0)) for i in row_of}
    return out
QUAL = quality_table() if QUALITY_FEATS else {}
print('quality features for', len(QUAL), 'images')

# %% [markdown]
# ## 2. SIFT keypoints (v3 only)
# RootSIFT (L1-normalise, then square root) usually matches better than raw SIFT. All arrays are loaded once into memory
# (about 2.5 GB), because reading an `.npz` from several threads is not safe.

# %%
SIFT = {}
p_tr = find('sift_features_train.npz', False)
p_te = find('sift_features_test.npz', False)
if TRAIN and USE_SIFT and p_tr and p_te:
    import cv2
    cv2.setNumThreads(1)
    def load_sift(path, id_list):
        if os.path.isdir(path):                       # folder of <id>_xy.npy / <id>_desc.npy
            keys = {f[:-4] for f in os.listdir(path) if f.endswith('.npy')}
            get = lambda k: np.load(os.path.join(path, k + '.npy'))
        else:                                         # a real .npz file
            z = np.load(path); keys = set(z.files); get = lambda k: z[k]
        for i in id_list:
            if f'{i}_desc' in keys:
                xy = np.asarray(get(f'{i}_xy'), np.float32).reshape(-1, 2)
                d = np.asarray(get(f'{i}_desc'), np.float32).reshape(-1, 128)
            else:
                xy, d = np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
            if len(d):
                d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7))
            SIFT[i] = (np.ascontiguousarray(xy), np.ascontiguousarray(d, dtype=np.float32))
    load_sift(p_tr, train['id']); load_sift(p_te, test['id'])
    print('SIFT loaded for', len(SIFT), 'images in', round(time.time() - t0), 's')
else:
    USE_SIFT = False
    print('SIFT not loaded (only needed when TRAIN = True)' if not TRAIN else 'SIFT files not found or disabled: v3 will be skipped')

PAIR_CACHE = {}
def match_pair(a, b):
    """Return (#ratio-test matches, #RANSAC homography inliers) between two images."""
    (xa, da), (xb, db) = SIFT[a], SIFT[b]
    if len(da) < 2 or len(db) < 2:
        return 0, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < SIFT_RATIO * m[1].distance]
    if len(good) < 6:
        return len(good), 0
    src = xa[[m.queryIdx for m in good]]
    dst = xb[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 10.0)
    return len(good), (int(mask.sum()) if mask is not None else 0)

def match_pairs(pairs):
    from concurrent.futures import ThreadPoolExecutor   # Python standard library
    todo = list({p for p in pairs if p not in PAIR_CACHE})
    if todo:
        chunks = [todo[i:i + 400] for i in range(0, len(todo), 400)]
        with ThreadPoolExecutor(max_workers=N_JOBS) as ex:
            res = list(ex.map(lambda c: [match_pair(*p) for p in c], chunks))
        for c, r in zip(chunks, res):
            PAIR_CACHE.update(zip(c, r))
    return np.array([PAIR_CACHE[p] for p in pairs], np.float32).reshape(-1, 2)

# %% [markdown]
# ## 3. Retrieval and features
# For every query we compute a blended similarity to every gallery image, aggregate it per identity, keep the top
# `KC` identities as candidates, and compute features for (a) each candidate identity and (b) the "new individual" option.

# %%
def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def pw(x):
    return np.sign(x) * np.sqrt(np.abs(x))

def id_layout(yg):
    order = np.argsort(yg, kind='stable'); ys = yg[order]
    starts = np.r_[0, np.flatnonzero(ys[1:] != ys[:-1]) + 1]
    col = np.empty(len(yg), int)
    col[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(yg)]))
    return order, starts, ys[starts], col

SIDE = {'left': 1, 'frontleft': 1, 'backleft': 1, 'right': -1, 'frontright': -1, 'backright': -1}
def side_of(v):
    return np.array([SIDE.get(x, 0) for x in v], np.int8)

NAP_GROUPS = {'left': 'L', 'frontleft': 'L', 'backleft': 'L', 'right': 'R', 'frontright': 'R', 'backright': 'R',
              'front': 'F', 'back': 'B'}
def nap_directions(C, y, v, k):
    """Nuisance attribute projection: directions along which the SAME animal's descriptor moves when only the
    viewpoint changes (differences between an animal's per-viewpoint mean descriptors), estimated on gallery animals."""
    g = np.array([NAP_GROUPS.get(x, '') for x in v], object)
    diffs = []
    for ident, idx in pd.Series(np.arange(len(y))).groupby(y).indices.items():
        means = [C[idx[g[idx] == gg]].mean(0) for gg in sorted(set(g[idx])) if gg]
        diffs += [means[a] - means[b] for a in range(len(means)) for b in range(a + 1, len(means))]
    if len(diffs) < 2:
        return None
    return np.linalg.svd(np.array(diffs), full_matrices=False)[2][:min(k, len(diffs))]

def sighting_directions(C, y, v, sights, k):
    """Directions along which the SAME animal's descriptor moves between sightings of the same flank
    (light, season, background), estimated on gallery animals."""
    g = np.array([NAP_GROUPS.get(x, '') for x in v], object)
    diffs = []
    for ident, idx in pd.Series(np.arange(len(y))).groupby(y).indices.items():
        for gg in set(g[idx]):
            if not gg:
                continue
            sub = idx[g[idx] == gg]
            means = [C[sub[sights[sub] == s_]].mean(0) for s_ in sorted(set(sights[sub]))]
            diffs += [means[a] - means[b] for a in range(len(means)) for b in range(a + 1, len(means))]
    if len(diffs) < 2:
        return None
    return np.linalg.svd(np.array(diffs), full_matrices=False)[2][:min(k, len(diffs))]

def embed(Xg, yg, Xq, vg=None, gids=None, species=None):
    pg, pq = np.sign(Xg) * np.abs(Xg) ** DESC_POW, np.sign(Xq) * np.abs(Xq) ** DESC_POW; mu = pg.mean(0)
    cg, cq = l2n(pg - mu), l2n(pq - mu)
    if NAP_K and vg is not None:
        dirs = [nap_directions(cg, yg, vg, NAP_K)]
        ks = NAP_SIGHT_K.get(species, 0)
        if ks and gids is not None:
            dirs.append(sighting_directions(cg, yg, vg, np.array([SIGHT[i] for i in gids], object), ks))
        dirs = [d for d in dirs if d is not None]
        if dirs:   # remove viewpoint and sighting directions, so the same animal matches across flanks and sightings
            Pn = np.linalg.qr(np.vstack(dirs).T)[0].T
            cg, cq = l2n(cg - (cg @ Pn.T) @ Pn), l2n(cq - (cq @ Pn.T) @ Pn)
    cnt = pd.Series(yg).value_counts(); keep = np.isin(yg, cnt[cnt >= 2].index)
    pca = PCA(min(PCA_DIM, len(cg) - 1), random_state=SEED).fit(cg)
    lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=LDA_SHRINK).fit(pca.transform(cg[keep]), yg[keep])
    lg, lq = l2n(lda.transform(pca.transform(cg))), l2n(lda.transform(pca.transform(cq)))
    b = LDA_BLEND
    parts = dict(c=(cg, cq), l=(lg, lq))
    return np.c_[cg * np.sqrt(1 - b), lg * np.sqrt(b)], np.c_[cq * np.sqrt(1 - b), lq * np.sqrt(b)], parts

def retrieve(gal, Xg, qry, Xq, sift=False):
    """gal/qry: DataFrames (id, viewpoint, [identity]). Returns dict with candidates and features."""
    yg = gal['identity'].to_numpy(object); vg = gal['viewpoint'].to_numpy(object); vq = qry['viewpoint'].to_numpy(object)
    G, Q, parts = embed(Xg, yg, Xq, vg, gal['id'].to_numpy(object), gal['species'].iloc[0])
    # query expansion: photos from the same sighting are pooled, so a poor photo borrows from better ones
    A = Q @ Q.T; np.fill_diagonal(A, 0); A = np.where(A > QE_TAU, A, 0); deg = A.sum(1, keepdims=True)
    Q = l2n(Q + QE_W * (A @ Q) / (deg + 1e-6) * (deg > 0))
    S = Q @ G.T
    if XVIEW_PLAIN:   # same query expansion applied to the plain projected descriptor, used for opposite-flank matching
        cq_ = parts['c'][1]; cq_ = l2n(cq_ + QE_W * (A @ cq_) / (deg + 1e-6) * (deg > 0))
        Sx = cq_ @ parts['c'][0].T
    else:
        Sx = S
    Sqq = Q @ Q.T; np.fill_diagonal(Sqq, -9)
    order, starts, names, col = id_layout(yg)
    Smax = np.maximum.reduceat(S[:, order], starts, axis=1)
    C = np.zeros((len(names), G.shape[1]), np.float32); np.add.at(C, col, G)
    Scen = Q @ l2n(C).T
    Ssv = np.where(vq[:, None] == vg[None, :], S, -1.0)
    Smax_sv = np.maximum.reduceat(Ssv[:, order], starts, axis=1)
    # side awareness: a flank pattern can only be compared with the same flank, so similarity to an animal photographed
    # only from the other side is naturally lower. Give the re-ranker side coverage and side-normalised similarities.
    sq, sg = side_of(vq), side_of(vg)
    same = ((sq[:, None] == sg[None, :]) & (sq[:, None] != 0)) | ((vq[:, None] == vg[None, :]) & (sq[:, None] == 0) & (vq[:, None] != 'unknown'))
    opp = (sq[:, None] * sg[None, :]) == -1
    n_same = np.add.reduceat(same[:, order].astype(np.float32), starts, axis=1)
    Smax_same = np.maximum.reduceat(np.where(same, S, -1.0)[:, order], starts, axis=1)
    Smax_opp = np.maximum.reduceat(np.where(opp, Sx, -1.0)[:, order], starts, axis=1)
    def zrow(Sm, mask, S=S):     # z-score of an identity's best similarity among the query's similarities in that side group
        cnt = mask.sum(1, keepdims=True) + 1e-6; mu = (S * mask).sum(1, keepdims=True) / cnt
        sd = np.sqrt(((S - mu) ** 2 * mask).sum(1, keepdims=True) / cnt) + 1e-6
        return np.where(Sm > -1, (Sm - mu) / sd, -5.0)
    Z_same, Z_opp = zrow(Smax_same, same), zrow(Smax_opp, opp, Sx)
    # cross-flank evidence only matters for animals that have no photo of the query's flank
    Z_opp_ns = np.where(n_same == 0, Z_opp, -5.0)
    nimg = np.bincount(col, minlength=len(names))
    Sid = (Smax + CENTROID_W * Scen) / (1 + CENTROID_W)
    # candidates: the KC best identities by similarity, plus up to KX more from the side-normalised opposite-flank ranking
    # (an animal photographed only from the other side is otherwise crowded out by same-side photos of other animals)
    top = np.argsort(-Sid, 1)[:, :KC]
    order_opp = np.argsort(-Z_opp_ns, 1)
    extra = np.zeros((len(Q), KX), int)
    for i in range(len(Q)):
        have = set(top[i]); add = []
        for c in order_opp[i]:
            if c not in have: add.append(c)
            if len(add) == KX: break
        extra[i] = add
    from_opp = np.c_[np.zeros_like(top), np.ones_like(extra)].astype(np.float32)
    top = np.c_[top, extra]
    rank_opp = np.argsort(order_opp, 1)
    sc = np.take_along_axis(Sid, top, 1)
    tk = lambda A: np.take_along_axis(A, top, 1)
    qq = np.sort(Sqq, 1)[:, ::-1][:, :3]
    s1 = sc[:, 0]
    side = np.isin(vq, ['left', 'right']).astype(np.float32)
    qf = [s1, s1 - sc[:, 1], sc[:, 1] - sc[:, 2], qq[:, 0], qq[:, 0] - s1, qq[:, 1], qq[:, 2], tk(Smax)[:, 0], side]
    cf = [sc, s1[:, None] - sc, tk(Smax), tk(Scen), tk(Smax_sv), np.log1p(nimg[top]),
          np.broadcast_to(np.arange(top.shape[1]), top.shape).astype(np.float32), np.c_[sc[:, :-1] - sc[:, 1:], np.zeros(len(sc))]]
    cuts = []   # (feature group, #candidate columns, #query columns) at each group start, for ablation studies
    cuts.append(('rich', len(cf), len(qf)))
    if RICH_FEATS:
        # separate views of similarity (raw cosine, power-normalised, LDA) and top-3 mean per identity, plus each
        # feature relative to the best candidate of the same query (pointwise models need the comparison spelled out)
        mx = lambda A: np.maximum.reduceat(A[:, order], starts, axis=1)
        S_raw = l2n(Xq) @ l2n(Xg).T
        S_c = parts['c'][1] @ parts['c'][0].T; S_l = parts['l'][1] @ parts['l'][0].T
        M_raw, M_c, M_l = tk(mx(S_raw)), tk(mx(S_c)), tk(mx(S_l))
        members = np.split(order, starts[1:])
        top3 = np.zeros(top.shape, np.float32)
        for i in range(len(Q)):
            for k, c in enumerate(top[i]):
                v = S[i, members[c]]; top3[i, k] = np.sort(v)[-3:].mean() if len(v) >= 3 else v.mean()
        rel = lambda A: A - A.max(1, keepdims=True)
        cf += [M_raw, M_c, M_l, top3, rel(M_raw), rel(M_c), rel(M_l), rel(top3), rel(tk(Smax_same)), rel(tk(Z_opp))]
        qf += [M_raw.max(1), M_l.max(1), np.sort(M_l, 1)[:, -1] - np.sort(M_l, 1)[:, -2], top3.max(1)]
    cuts.append(('recip', len(cf), len(qf)))
    if RECIP_FEATS:
        # soft kNN: softmax over all gallery photos, summed per identity
        E = np.exp((S - S.max(1, keepdims=True)) / 0.05)
        Psoft = np.add.reduceat(E[:, order], starts, axis=1); Psoft /= Psoft.sum(1, keepdims=True)
        # reciprocal rank: rank of this query among all queries, seen from each gallery photo (best over the identity's photos)
        rq = np.argsort(np.argsort(-S, 0), 0).astype(np.float32)          # rank of query i for gallery photo j
        Rrec = -np.maximum.reduceat(-rq[:, order], starts, axis=1)        # min rank over the identity's photos
        lps = np.log(tk(Psoft) + 1e-9)
        cf += [lps, lps - lps.max(1, keepdims=True), np.log1p(tk(Rrec))]
        qf += [np.log(Psoft.max(1) + 1e-9), -(Psoft * np.log(Psoft + 1e-12)).sum(1), np.log1p(tk(Rrec)[:, 0])]
    cuts.append(('vp', len(cf), len(qf)))
    if VP_ONEHOT:
        vp_cats = ['left', 'right', 'front', 'back', 'frontleft', 'frontright', 'backleft', 'backright', 'up', 'down', 'unknown']
        oh = np.stack([(vq == v).astype(np.float32) for v in vp_cats], 1)
        qf += [oh[:, k] for k in range(oh.shape[1])]
    cuts.append(('compact', len(cf), len(qf)))
    if COMPACT_FEATS:
        # how similar an animal's own gallery photos are to each other (best match of each photo inside the identity)
        GGi = G @ G.T; np.fill_diagonal(GGi, -9); same_id = yg[:, None] == yg[None, :]
        nn_in = np.where(same_id, GGi, -9).max(1)                       # each photo's best same-animal match
        nn_in = np.where(nn_in > -9, nn_in, np.nan)
        mu_in = pd.Series(nn_in).groupby(col).mean().reindex(range(len(names))).fillna(np.nanmean(nn_in)).values
        sd_in = pd.Series(nn_in).groupby(col).std().reindex(range(len(names))).fillna(np.nanstd(nn_in)).values + 0.02
        zin = (tk(Smax) - mu_in[top]) / sd_in[top]
        cf += [mu_in[top].astype(np.float32), zin.astype(np.float32), (zin - zin.max(1, keepdims=True)).astype(np.float32)]
        qf += [zin.max(1)]
    cuts.append(('quality', len(cf), len(qf)))
    if QUALITY_FEATS:
        qq_ = np.array([QUAL[i] for i in qry['id']], np.float32); gq_ = np.array([QUAL[i] for i in gal['id']], np.float32)
        best_img = np.zeros(top.shape, int)                      # best-matching gallery photo of each candidate
        members_ = np.split(order, starts[1:])
        for i in range(len(Q)):
            for k, c in enumerate(top[i]):
                m_ = members_[c]; best_img[i, k] = m_[np.argmax(S[i, m_])]
        bq = gq_[best_img]                                       # n x K x 5
        cf += [bq[:, :, 0], bq[:, :, 1], np.abs(bq[:, :, 2] - qq_[:, None, 2]) + np.abs(bq[:, :, 3] - qq_[:, None, 3]),
               np.abs(bq[:, :, 4] - qq_[:, None, 4])]
        qf += [qq_[:, k] for k in range(qq_.shape[1])]
    cuts.append(('clf', len(cf), len(qf)))
    if CLF_FEATS:
        # an identity classifier (linear SVM, one-vs-rest) trained on all gallery photos of each animal
        from sklearn.svm import LinearSVC
        pca_c = PCA(min(256, len(G) - 1), random_state=SEED).fit(G)
        gz, qz = l2n(pca_c.transform(G)), l2n(pca_c.transform(Q))
        svm = LinearSVC(C=1.0, max_iter=3000).fit(gz, yg)
        D = svm.decision_function(qz)
        if D.ndim == 1: D = np.c_[-D, D]
        pos = {c: k for k, c in enumerate(svm.classes_)}
        D = D[:, [pos[n] for n in names]]                       # align columns with identity order
        Dt = tk(D); Dsort = np.sort(D, 1)
        rank_svm = (D[:, None, :] > Dt[:, :, None]).sum(2).astype(np.float32)
        cf += [Dt, Dt - Dsort[:, -1:], np.minimum(rank_svm, 50)]
        qf += [Dsort[:, -1], Dsort[:, -1] - Dsort[:, -2]]
    cuts.append(('side', len(cf), len(qf)))
    zns_sorted = np.sort(Z_opp_ns, 1)
    qf += [zns_sorted[:, -1], zns_sorted[:, -1] - zns_sorted[:, -2], (Z_opp_ns > 2.0).sum(1).astype(np.float32)]
    side_cf = [tk(Z_opp_ns), tk(Z_opp_ns) - zns_sorted[:, -1:], from_opp, np.minimum(tk(rank_opp), 50).astype(np.float32), np.log1p(tk(n_same)), tk(Smax_same), tk(Smax_opp), tk(Z_same), tk(Z_opp), np.broadcast_to((sq != 0)[:, None], top.shape).astype(np.float32), np.broadcast_to(np.isin(vq, ['front', 'back'])[:, None], top.shape).astype(np.float32)]
    qf += [(tk(n_same) > 0).mean(1), tk(Z_same).max(1), tk(Z_opp).max(1), tk(Z_same)[:, 0], tk(Z_opp)[:, 0], (tk(n_same)[:, 0] > 0).astype(np.float32)]
    cuts.append(('sift', len(cf), len(qf)))
    if sift:
        # closest SIFT_IMGS_PER_ID gallery images of each candidate identity
        gid = gal['id'].to_numpy(object); qid = qry['id'].to_numpy(object)
        Sord = np.argsort(-S, 1)
        pairs, owner = [], []
        for i in range(len(qid)):
            want = {c: [] for c in top[i]}
            for j in Sord[i]:
                c = col[j]
                if c in want and len(want[c]) < SIFT_IMGS_PER_ID:
                    want[c].append(j)
                    if all(len(v) >= min(SIFT_IMGS_PER_ID, nimg[k]) for k, v in want.items()):
                        break
            for k, c in enumerate(top[i]):
                for j in want[c]:
                    pairs.append((qid[i], gid[j])); owner.append((i, k))
        M = match_pairs(pairs)
        good = np.zeros(top.shape, np.float32); inl = np.zeros(top.shape, np.float32)
        ow = np.array(owner)
        np.maximum.at(good, (ow[:, 0], ow[:, 1]), M[:, 0]); np.maximum.at(inl, (ow[:, 0], ow[:, 1]), M[:, 1])
        li, lg_ = np.log1p(inl), np.log1p(good)
        srt = np.sort(li, 1)[:, ::-1]
        others = np.where(li == srt[:, :1], srt[:, 1:2], srt[:, :1])
        cf += [li, lg_, li - others]
        sift_inl = li
        qf += [li[:, 0], srt[:, 0], srt[:, 0] - srt[:, 1], lg_.max(1)]
    cuts.append(('side_cf', len(cf), len(qf)))
    cf += side_cf
    cuts.append(('end', len(cf), len(qf)))
    if TOPCAND_QF:
        # the "new animal" model only sees query-level inputs: give it the key facts about the 3 best candidates
        cfa = np.stack(cf, -1)                                   # n x K x F
        o3 = np.argsort(-sc, 1)[:, :3]
        qf += [np.take_along_axis(cfa[:, :, f], o3, 1)[:, r] for f in TOPCAND_COLS(cfa.shape[2]) for r in range(3)]
    extra_out = dict(inl=sift_inl) if sift else {}
    return dict(names=np.asarray(names, object), top=top, sc=sc, Q=Q, cuts=cuts, **extra_out,
                qf=np.column_stack(qf).astype(np.float32), cf=np.stack(cf, -1).astype(np.float32))

def cand_X(R):
    n, k, f = R['cf'].shape
    return np.c_[R['cf'].reshape(n * k, f), np.repeat(R['qf'], k, 0)]

def rank_labels(R, p_id, p_new):
    P = np.c_[p_id, p_new]
    labs = np.c_[R['names'][R['top']], np.full((len(p_new), 1), 'new_individual', object)]
    return np.take_along_axis(labs, np.argsort(-P, 1)[:, :5], 1)

def map5(pred, y):
    hit = pred == np.asarray(y, object)[:, None]
    return float(np.where(hit.any(1), 1.0 / (hit.argmax(1) + 1), 0.0).mean())

def make_split(df, X, seed, new_frac, qfrac, cap, mix, qkeep=1.0):
    rng = np.random.default_rng(seed)
    uid = df['identity'].unique()
    new = set(rng.choice(uid, int(round(new_frac * len(uid))), replace=False))
    isq = np.zeros(len(df), bool); drop = np.zeros(len(df), bool)
    for ident, idx in df.groupby('identity').indices.items():
        idx = rng.permutation(idx)
        if ident in new:
            k = len(idx) if cap is None else min(len(idx), cap)
            k = max(1, int(round(qkeep * k)))
            isq[idx[:k]] = True; drop[idx[k:]] = True
        elif len(idx) >= 2:
            n = min(len(idx) - 1, max(1, int(round(qfrac * len(idx)))))
            if cap is not None: n = min(n, cap)
            if len(idx) >= 3 and rng.random() < mix:   # one "encounter": a seed image and its nearest same-animal images
                V = l2n(X[idx]); take = idx[np.argsort(-(V @ V[0]))[:n]]
            else:
                take = idx[:n]
            keep = max(1, int(round(qkeep * len(take))))   # only part of a held-out sighting becomes queries, the rest is dropped
            take = rng.permutation(take)
            isq[take[:keep]] = True; drop[take[keep:]] = True
    return isq, drop, new

# %% [markdown]
# ## 4. Validation splits
# For each species and each seed: gallery = remaining training images; queries = held-out images; true label =
# identity, or `new_individual` for held-out identities.

# %%
# Cross-fitting folds are grouped by "sighting" (photos of one animal linked at similarity > 0.7), so that a query's
# near-duplicate siblings are never used to train the model that scores it. Real test photos never have siblings in the
# training data; grouping only by validation split let large models memorise photos and inflated validation scores.
from scipy.cluster.hierarchy import linkage as _linkage, fcluster as _fcluster
import hashlib
SIGHT = {}
for sp in ['hyena', 'leopard']:
    m = (train['species'] == sp).values; t_ = train[m].reset_index(drop=True); Z_ = l2n(pw(Xtr[m]) - pw(Xtr[m]).mean(0))
    for ident, idx in t_.groupby('identity').indices.items():
        lab = np.ones(len(idx), int) if len(idx) == 1 else _fcluster(_linkage(Z_[idx], 'average', metric='cosine'), 0.3, 'distance')
        for k, l in zip(idx, lab):
            SIGHT[t_['id'].iloc[k]] = f'{ident}_{l}'
def row_folds(qry):
    return np.array([int(hashlib.md5(SIGHT[i].encode()).hexdigest(), 16) % N_FOLDS for i in qry['id']])
print('sightings:', len(set(SIGHT.values())), 'for', len(SIGHT), 'training photos')

VAL = {}
for sp in ['hyena', 'leopard']:
    m = (train['species'] == sp).values
    df, X = train[m].reset_index(drop=True), Xtr[m]
    for seed in VAL_SEEDS:
        isq, drop, new = make_split(df, X, seed, **SPLIT_CFG[sp])
        g = ~isq & ~drop
        yq = np.where(df['identity'].isin(new).values[isq], 'new_individual', df['identity'].to_numpy(object)[isq]).astype(object)
        VAL[(sp, seed)] = dict(gal=df[g].reset_index(drop=True), Xg=X[g], qry=df[isq].reset_index(drop=True), Xq=X[isq], y=yq)
    print(sp, 'queries per split ~', isq.sum(), '| new fraction', round(float((yq == 'new_individual').mean()), 3))

# %% [markdown]
# ## 5. Version 1: baseline (cosine kNN + one threshold)

# %%
def v1_scores(gal, Xg, Xq):
    S = l2n(Xq) @ l2n(Xg).T
    order, starts, names, col = id_layout(gal['identity'].to_numpy(object))
    Sid = np.maximum.reduceat(S[:, order], starts, axis=1)
    top = np.argsort(-Sid, 1)[:, :5]
    return np.asarray(names, object)[top], np.take_along_axis(Sid, top, 1)

def v1_predict(labs, sc, t):
    out = []
    for L, s in zip(labs, sc):
        pos = min(int((s >= t).sum()), 4)
        out.append(list(L[:pos]) + ['new_individual'] + list(L[pos:4]))
    return np.array(out, object)

V1_T, results = {}, {}
for sp in ['hyena', 'leopard']:
    runs = [(v1_scores(VAL[(sp, s)]['gal'], VAL[(sp, s)]['Xg'], VAL[(sp, s)]['Xq']), VAL[(sp, s)]['y']) for s in VAL_SEEDS]
    allsc = np.concatenate([r[0][1][:, 0] for r in runs])
    grid = np.unique(np.quantile(allsc, np.linspace(0.01, 0.99, 197)))
    vals = [np.mean([map5(v1_predict(L, sc, t), y) for (L, sc), y in runs]) for t in grid]
    V1_T[sp] = float(grid[int(np.argmax(vals))]); results[('v1', sp)] = float(max(vals))
    print(f'v1 {sp}: threshold {V1_T[sp]:.3f}  val MAP@5 {max(vals):.4f}')

# %% [markdown]
# ## 6. Versions 2 and 3: learned re-ranker
# Query photos are grouped into 4 folds by sighting. Every query is scored by models trained on the other folds
# (out-of-fold), which is also how the second stage of v3 gets its training inputs (stacking).

# %%
def fit_models(Rs, ys):
    Xi = np.vstack([cand_X(R) for R in Rs])
    yi = np.concatenate([(R['names'][R['top']] == y[:, None]).ravel() for R, y in zip(Rs, ys)])
    Xn = np.vstack([R['qf'] for R in Rs]); yn = np.concatenate([y == 'new_individual' for y in ys])
    return Blend().fit(Xi, yi), Blend().fit(Xn, yn), float(yn.mean())

class Blend:
    """Average of gradient boosting and logistic regression probabilities."""
    def fit(self, X, y):
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)
        if RERANKER == 'lgbm':
            from lightgbm import LGBMClassifier
            self.gb = LGBMClassifier(n_estimators=GB_ITERS, learning_rate=0.05, num_leaves=GB_LEAVES, min_child_samples=40, reg_lambda=1.0,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=N_JOBS, verbose=-1).fit(X, y)
        else:
            self.gb = HistGradientBoostingClassifier(max_iter=GB_ITERS, learning_rate=0.05, max_leaf_nodes=GB_LEAVES, min_samples_leaf=40,
                                                     l2_regularization=1.0, random_state=SEED).fit(X, y)
        return self
    def predict_proba(self, X):
        return HGB_W * self.gb.predict_proba(X) + (1 - HGB_W) * self.lr.predict_proba(X)

def predict_models(R, mi, mn, prior_shift=0.0):
    p_id = mi.predict_proba(cand_X(R))[:, 1].reshape(R['top'].shape)
    p_new = np.clip(mn.predict_proba(R['qf'])[:, 1], 1e-5, 1 - 1e-5)
    if prior_shift:
        lo = np.log(p_new / (1 - p_new)) + prior_shift
        p_new = 1 / (1 + np.exp(-lo))
    return p_id, p_new

def em_prior(p, pv, iters=200):
    """Saerens et al. (2002) EM: estimate the share of new individuals in an unlabeled set."""
    pi = pv
    for _ in range(iters):
        a = p * pi / pv; b = (1 - p) * (1 - pi) / (1 - pv)
        pi = float((a / (a + b)).mean())
    return float(np.clip(pi, 0.02, 0.9))

# ---- v3 stage 2: neighbour propagation between query images ----
# Photos from the same sighting tend to sit in the query set together. For each query we look at its NB_K most similar
# *other* query images and add their stage-1 beliefs as features ("my neighbours think this is HYE0042 / a new animal").
NB_K = 5
def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5); return np.log(p / (1 - p))

def add_neighbour_feats(R, p_id, p_new):
    Q = R['Q']; Sqq = Q @ Q.T; np.fill_diagonal(Sqq, -9)
    nb = np.argsort(-Sqq, 1)[:, :NB_K]; ws = np.clip(np.take_along_axis(Sqq, nb, 1), 0, None)
    P = np.zeros((len(Q), len(R['names'])), np.float32); np.put_along_axis(P, R['top'], p_id, 1)
    Pc = np.take_along_axis(P[nb], np.repeat(R['top'][:, None, :], NB_K, 1), 2) * ws[:, :, None]
    nbmax, nbw = Pc.max(1), Pc.sum(1) / (ws.sum(1, keepdims=True) + 1e-6)
    pn = p_new[nb] * ws
    cf2 = np.stack([logit(p_id), nbmax, nbw], -1)
    # also tell the "new animal" model how confident the identity model is
    srt = np.sort(p_id, 1); pnorm = p_id / np.maximum(p_id.sum(1, keepdims=True), 1e-9)
    ent = -(pnorm * np.log(pnorm + 1e-12)).sum(1)
    qf2 = np.c_[logit(p_new), pn.max(1), pn.sum(1) / (ws.sum(1) + 1e-6), ws[:, 0],
                srt[:, -1], srt[:, -2], srt[:, -1] - srt[:, -2], p_id.sum(1), ent]
    return dict(R, qf=np.c_[R['qf'], qf2].astype(np.float32), cf=np.concatenate([R['cf'], cf2], -1).astype(np.float32))

# ---- v3 stage 2b: cluster the query images into "same animal" groups ----
# A pairwise model (gradient boosting) predicts whether two query images show the same animal, from their similarity,
# mutual rank, agreement of their stage-1 predictions, viewpoints and SIFT matches between the two images.
# Average-linkage clustering on these probabilities gives groups; group-level evidence becomes extra features.
PAIR_M = 15        # nearest query neighbours per query considered as candidate pairs
CLU_THR = 0.3      # merge clusters while average same-animal probability > CLU_THR
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def full_matrix(R, vals):
    M_ = np.zeros((len(R['top']), len(R['names'])), np.float32); np.put_along_axis(M_, R['top'], vals, 1); return M_

def pair_feats(R, p_id, p_new, qry, sift=False):
    Q = R['Q']; n = len(Q); Sq = Q @ Q.T; np.fill_diagonal(Sq, -9)
    nb = np.argsort(-Sq, 1)[:, :PAIR_M]; i = np.repeat(np.arange(n), PAIR_M); j = nb.ravel()
    rank = np.full((n, n), 99, np.int16); rank[i, j] = np.tile(np.arange(PAIR_M), n)
    P = full_matrix(R, p_id); Pa = np.c_[P, p_new[:, None]]; Pn = Pa / (np.linalg.norm(Pa, axis=1, keepdims=True) + 1e-9)
    t1 = R['names'][R['top'][:, 0]]; vp = qry['viewpoint'].to_numpy(object); side = np.isin(vp, ['left', 'right'])
    X = [Sq[i, j], rank[i, j], rank[j, i], (Pn[i] * Pn[j]).sum(1), (t1[i] == t1[j]).astype(float), np.minimum(P[i], P[j]).max(1),
         p_new[i], p_new[j], np.minimum(p_new[i], p_new[j]), (vp[i] == vp[j]).astype(float), (side[i] & side[j]).astype(float),
         Sq[i, nb[:, 0].repeat(PAIR_M)]]
    if sift:
        qid = qry['id'].to_numpy(object)
        prs = [(a, b) if a <= b else (b, a) for a, b in zip(qid[i], qid[j])]
        Mp = np.log1p(match_pairs(prs)); X += [Mp[:, 0], Mp[:, 1]]
    return i, j, np.column_stack(X).astype(np.float32)

def pair_labels(qry, i, j):
    g = qry['identity'].to_numpy(object); return g[i] == g[j]

def fit_pair_model(datas):
    X = np.vstack([d[2] for d in datas]); y = np.concatenate([d[3] for d in datas])
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          random_state=SEED).fit(X, y)

def clusters(i, j, w, n):
    Dm = np.ones((n, n), np.float32); Dm[i, j] = np.minimum(Dm[i, j], 1 - w); Dm = np.minimum(Dm, Dm.T); np.fill_diagonal(Dm, 0)
    return fcluster(linkage(squareform(Dm, checks=False), 'average'), 1 - CLU_THR, 'distance')

def add_cluster_feats(R, p_id, p_new, lab):
    P = full_matrix(R, p_id); g = pd.DataFrame(P).groupby(lab)
    Pm, Pmax = g.transform('mean').values, g.transform('max').values
    S1 = pd.DataFrame(full_matrix(R, R['sc'])).groupby(lab).transform('max').values
    tk = lambda A: np.take_along_axis(A, R['top'], 1)
    size = pd.Series(lab).map(pd.Series(lab).value_counts()).values.astype(np.float32)
    pn, s1 = pd.Series(p_new).groupby(lab), pd.Series(R['sc'][:, 0]).groupby(lab)
    cf = [tk(Pm), tk(Pmax), tk(S1), np.repeat(np.log(size)[:, None], R['top'].shape[1], 1)]
    if 'inl' in R:   # best SIFT inlier count with this identity anywhere in the cluster
        cf.append(tk(pd.DataFrame(full_matrix(R, R['inl'])).groupby(lab).transform('max').values))
    qf = np.c_[np.log(size), pn.transform('mean').values, pn.transform('min').values, s1.transform('max').values, s1.transform('mean').values]
    return dict(R, cf=np.concatenate([R['cf'], np.stack(cf, -1)], -1).astype(np.float32), qf=np.c_[R['qf'], qf].astype(np.float32), lab=lab)

def pool(R, p_id, p_new, alpha):
    """Final step: blend each query's probabilities with its cluster's mean (alpha = weight on own prediction)."""
    lab = R['lab']; P = full_matrix(R, p_id)
    Pm = pd.DataFrame(P).groupby(lab).transform('mean').values; pm = pd.Series(p_new).groupby(lab).transform('mean').values
    PP = alpha * P + (1 - alpha) * Pm; top = np.argsort(-PP, 1)[:, :KC + KX]
    return dict(R, top=top), np.take_along_axis(PP, top, 1), alpha * p_new + (1 - alpha) * pm

ROW_KEYS = ('top', 'sc', 'qf', 'cf')
def subR(R, m):
    """The rows m of a retrieval result (for fitting / predicting a subset of queries)."""
    return dict(R, **{k: R[k][m] for k in ROW_KEYS if k in R})

def oof_predict(Rs, Ys, Fs):
    """Out-of-fold predictions: every query row is scored by models trained on rows of the other (sighting) folds."""
    out = {s: [np.zeros(Rs[s]['top'].shape, np.float32), np.zeros(len(Ys[s]), np.float32)] for s in Rs}
    for f in range(N_FOLDS):
        mi, mn, _ = fit_models([subR(Rs[s], Fs[s] != f) for s in Rs], [Ys[s][Fs[s] != f] for s in Rs])
        for s in Rs:
            m = Fs[s] == f
            if m.any():
                pid, pn = predict_models(subR(Rs[s], m), mi, mn); out[s][0][m] = pid; out[s][1][m] = pn
    return {s: (v[0], v[1]) for s, v in out.items()}

def oof_pair_weights(PAIRS_sp, Fs):
    """Out-of-fold same-animal probabilities for the candidate pairs of every split (fold of a pair = fold of its first photo)."""
    W = {s: np.zeros(len(PAIRS_sp[s][0]), np.float32) for s in PAIRS_sp}
    for f in range(N_FOLDS):
        X = np.vstack([PAIRS_sp[s][2][Fs[s][PAIRS_sp[s][0]] != f] for s in PAIRS_sp])
        y = np.concatenate([PAIRS_sp[s][3][Fs[s][PAIRS_sp[s][0]] != f] for s in PAIRS_sp])
        pm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                            random_state=SEED).fit(X, y)
        for s in PAIRS_sp:
            m = Fs[s][PAIRS_sp[s][0]] == f
            if m.any():
                W[s][m] = pm.predict_proba(PAIRS_sp[s][2][m])[:, 1]
    return W

def stage2_from(R, p_id, p_new, i, j, w):
    lab = clusters(i, j, w, len(p_new))
    return add_cluster_feats(add_neighbour_feats(R, p_id, p_new), p_id, p_new, lab)

if TRAIN:
    versions = ['v2'] + (['v3'] if USE_SIFT else [])
    VALR, PAIRS, POOL, AUGS, OOF, FOLDS = {}, {}, {}, {}, {}, {}
    POOL_ALPHAS = [1.0, 0.5, 0.25, 0.0]   # 1.0 = no pooling
    for ver in versions:
        for sp in ['hyena', 'leopard']:
            tt = time.time()
            Rs = {s: retrieve(VAL[(sp, s)]['gal'], VAL[(sp, s)]['Xg'], VAL[(sp, s)]['qry'], VAL[(sp, s)]['Xq'], sift=(ver == 'v3')) for s in VAL_SEEDS}
            VALR[(ver, sp)] = Rs
            Ys = {s: VAL[(sp, s)]['y'] for s in VAL_SEEDS}
            Qrys = {s: VAL[(sp, s)]['qry'] for s in VAL_SEEDS}
            Fs = {s: row_folds(Qrys[s]) for s in VAL_SEEDS}; FOLDS[sp] = Fs
            P1 = oof_predict(Rs, Ys, Fs)
            if ver == 'v2':
                for s in VAL_SEEDS:
                    Rs[s].pop('Q', None)          # embeddings are not needed any more (saves memory)
                OOF[(ver, sp)] = {s: (Rs[s], P1[s]) for s in VAL_SEEDS}
                sc = [map5(rank_labels(Rs[s], *P1[s]), Ys[s]) for s in VAL_SEEDS]
            else:
                # same-animal pair data for every split (pair features use the out-of-fold stage-1 predictions)
                PAIRS[sp] = {}
                for s in VAL_SEEDS:
                    i, j, X = pair_feats(Rs[s], *P1[s], Qrys[s], USE_SIFT)
                    PAIRS[sp][s] = (i, j, X, pair_labels(Qrys[s], i, j))
                W = oof_pair_weights(PAIRS[sp], Fs)
                AUG = {s: stage2_from(Rs[s], *P1[s], PAIRS[sp][s][0], PAIRS[sp][s][1], W[s]) for s in VAL_SEEDS}
                for s in VAL_SEEDS:                   # embeddings are not needed any more (saves memory)
                    Rs[s].pop('Q', None); AUG[s].pop('Q', None)
                AUGS[sp] = AUG
                P2 = oof_predict(AUG, Ys, Fs)
                pooled_sc = {a: [map5(rank_labels(*pool(AUG[s], *P2[s], a)), Ys[s]) for s in VAL_SEEDS] for a in POOL_ALPHAS}
                POOL[sp] = max(POOL_ALPHAS, key=lambda a: np.mean(pooled_sc[a]))
                print(f'  cluster pooling: ' + ', '.join(f'alpha {a}: {np.mean(v):.4f}' for a, v in pooled_sc.items()) + f' -> alpha {POOL[sp]}')
                sc = pooled_sc[POOL[sp]]
                OOF[(ver, sp)] = {s: (AUG[s], P2[s]) for s in VAL_SEEDS}
            results[(ver, sp)] = float(np.mean(sc))
            print(f'{ver} {sp}: val MAP@5 {np.mean(sc):.4f}  (per split {np.round(sc, 4)})  [{time.time() - tt:.0f}s]')

# %% [markdown]
# ## 7. Validation summary
# Test-weighted score = species MAP weighted by the number of test images of each species.

# %%
if TRAIN:
    w = test['species'].value_counts(normalize=True)
    summary = pd.DataFrame({v: {sp: results.get((v, sp), np.nan) for sp in ['hyena', 'leopard']} for v in ['v1'] + versions}).T
    summary['test-weighted'] = summary['hyena'] * w['hyena'] + summary['leopard'] * w['leopard']
    print(summary.round(4))

# %% [markdown]
# ## 8. Fit on all training data and predict the test set

# %%
def write_sub(rows, name):
    sub = pd.DataFrame(rows, columns=['id', 'predictions'])
    assert len(sub) == len(test) and sub['id'].is_unique and set(sub['id']) == set(test['id'])
    sub.to_csv(os.path.join(OUT_DIR, name), index=False)
    print('wrote', name, sub.shape)
    return sub

SUBS, PRIORS, TESTP, MODELS = {}, {}, {}, {}

def save_artifact(testp, path):
    """Run artifact as a plain .npz (readable with any numpy / pandas version): per version and species the candidate
    identities, test-image clusters and probabilities."""
    arrays = {}
    for (ver, sp), d in testp.items():
        for f, x in d.items():
            if x is None: continue
            x = np.asarray(x)
            arrays[f'{ver}__{sp}__{f}'] = x.astype(str) if x.dtype == object else x
    np.savez_compressed(path, **arrays)

def read_artifact(path):
    if os.path.isdir(path):   # Kaggle unpacks .npz files of uploaded datasets into folders of .npy files
        items = {f[:-4]: np.load(os.path.join(path, f), allow_pickle=False) for f in os.listdir(path) if f.endswith('.npy')}
    else:
        z = np.load(path, allow_pickle=False); items = {k: z[k] for k in z.files}
    out = {}
    for key, x in items.items():
        ver, sp, f = key.split('__')
        out.setdefault((ver, sp), {'lab': None})[f] = x.astype(object) if x.dtype.kind == 'U' else x
    return out
# v1
rows = []
for sp in ['hyena', 'leopard']:
    m, mt = (train['species'] == sp).values, (test['species'] == sp).values
    L, sc = v1_scores(train[m], Xtr[m], Xte[mt])
    for i, p in zip(test['id'][mt], v1_predict(L, sc, V1_T[sp])):
        rows.append((i, ' '.join(p)))
SUBS['v1'] = write_sub(rows, 'submission_v1.csv')
import pickle

if TRAIN:
    for ver in versions:
        rows = []
        for sp in ['hyena', 'leopard']:
            Rs = VALR[(ver, sp)]; Ys = {s: VAL[(sp, s)]['y'] for s in VAL_SEEDS}
            mi, mn, pv = fit_models([Rs[s] for s in VAL_SEEDS], [Ys[s] for s in VAL_SEEDS])
            MODELS[(ver, sp)] = {'stage1_identity_model': mi, 'stage1_new_model': mn, 'val_new_share': pv}
            m, mt = (train['species'] == sp).values, (test['species'] == sp).values
            Rt = retrieve(train[m].reset_index(drop=True), Xtr[m], test[mt].reset_index(drop=True), Xte[mt], sift=(ver == 'v3'))
            if ver == 'v3':
                p1 = predict_models(Rt, mi, mn)
                i_t, j_t, X_t = pair_feats(Rt, *p1, test[mt].reset_index(drop=True), USE_SIFT)
                pair_model = fit_pair_model([PAIRS[sp][s] for s in VAL_SEEDS])
                w_t = pair_model.predict_proba(X_t)[:, 1]
                Rt = stage2_from(Rt, *p1, i_t, j_t, w_t)
                mi, mn, pv = fit_models([AUGS[sp][s] for s in VAL_SEEDS], [Ys[s] for s in VAL_SEEDS])
                MODELS[(ver, sp)].update({'same_animal_pair_model': pair_model, 'stage2_identity_model': mi, 'stage2_new_model': mn,
                                          'val_new_share': pv, 'cluster_pooling_alpha': POOL[sp]})
                print(f'  test clusters ({sp}): {len(np.unique(Rt["lab"]))} groups for {len(Rt["lab"])} images')
            _, p_raw = predict_models(Rt, mi, mn)
            pi = em_prior(p_raw, pv)
            shift = np.log(pi / (1 - pi)) - np.log(pv / (1 - pv))
            PRIORS[(ver, sp)] = (pv, pi)
            p_id, p_new = predict_models(Rt, mi, mn, prior_shift=shift)
            # artifact: everything the final averaging needs (candidate identities, test-image clusters, probabilities)
            TESTP[(ver, sp)] = dict(names=np.asarray(Rt['names'], object), top=Rt['top'], lab=Rt.get('lab'), p_id=p_id, p_raw=p_raw,
                                ids=np.asarray(test['id'][mt], object))
            print(f'{ver} {sp}: new share in validation {pv:.3f}, estimated in test {pi:.3f}')
            ranked = rank_labels(*pool(Rt, p_id, p_new, POOL[sp])) if ver == 'v3' else rank_labels(Rt, p_id, p_new)
            for i, p in zip(test['id'][mt], ranked):
                rows.append((i, ' '.join(p)))
        SUBS[ver] = write_sub(rows, f'{RUN_NAME}_submission_{ver}.csv')   # this run alone

    save_artifact(TESTP, os.path.join(OUT_DIR, f'{RUN_NAME}_test_probs.npz'))   # the run's artifact
    # the fitted models of this run (gradient boosting + logistic regression re-rankers, pair model) and its settings.
    # The descriptor projection (power-norm, viewpoint projection, PCA, LDA) is refitted on the training gallery by
    # retrieve() with the same code at inference, so it is deterministic and not stored separately.
    MODELS['v1_thresholds'] = V1_T
    MODELS['settings'] = dict(RUN_NAME=RUN_NAME, SEED_OFFSET=SEED_OFFSET, LDA_BLEND=LDA_BLEND, PCA_DIM=PCA_DIM, LDA_SHRINK=LDA_SHRINK,
                              NAP_K=NAP_K, DESC_POW=DESC_POW, XVIEW_PLAIN=XVIEW_PLAIN, RERANKER=RERANKER)
    pickle.dump(MODELS, open(os.path.join(OUT_DIR, f'{RUN_NAME}_models.pkl'), 'wb'))
    print(f'wrote {RUN_NAME}_models.pkl (fitted models of this run)')
    print(f'wrote {RUN_NAME}_test_probs.npz (seed offset', SEED_OFFSET, '| LDA_BLEND', LDA_BLEND, '| PCA_DIM', PCA_DIM, '| LDA_SHRINK', LDA_SHRINK, ')')

    json.dump({'val': {f'{k[0]}_{k[1]}': v for k, v in results.items()},
               'priors': {f'{k[0]}_{k[1]}': v for k, v in PRIORS.items()},
               'v1_thresholds': V1_T, 'runtime_s': round(time.time() - t0)},
              open(os.path.join(OUT_DIR, f'{RUN_NAME}_results.json'), 'w'), indent=2)
    print('total runtime', round(time.time() - t0), 's')

# %% [markdown]
# ## 9. Error analysis (for the report)
# Where does the best model lose points? Split held-out queries into known vs new, and look at the confusion between
# "predicted new first" and "truly new".

# %%
if TRAIN:
    ver = versions[-1]
    for sp in ['hyena', 'leopard']:
        preds, ys_, vps = [], [], []
        for s in VAL_SEEDS:
            R_, (p_id, p_new) = OOF[(ver, sp)][s]
            preds.append(rank_labels(*pool(R_, p_id, p_new, POOL[sp])) if ver == 'v3' else rank_labels(R_, p_id, p_new))
            ys_.append(VAL[(sp, s)]['y']); vps.append(VAL[(sp, s)]['qry']['viewpoint'].values)
        pred, y, vp = np.vstack(preds), np.concatenate(ys_), np.concatenate(vps)
        isnew = y == 'new_individual'; first_new = pred[:, 0] == 'new_individual'
        print(f'--- {sp} ({ver}), all validation splits ---')
        print(f'  MAP known queries {map5(pred[~isnew], y[~isnew]):.4f} | MAP new queries {map5(pred[isnew], y[isnew]):.4f}')
        print(f'  truly new & predicted new first: {np.mean(first_new[isnew]):.3f} | known but predicted new first: {np.mean(first_new[~isnew]):.3f}')
        print(f'  known top-1 acc {np.mean(pred[~isnew, 0] == y[~isnew]):.3f} | known in top-5 {np.mean((pred[~isnew] == y[~isnew, None]).any(1)):.3f}')
        by_vp = pd.Series([map5(pred[i:i+1], y[i:i+1]) for i in range(len(y))]).groupby(vp).agg(['mean', 'count'])
        print('  MAP by viewpoint:\n', by_vp.sort_values('count', ascending=False).round(3).to_string())

# %% [markdown]
# ## 10. Final v2 and v3: average of the six runs
# Each run's artifact (`<run>_test_probs.npz`) holds, per version and species, the candidate identities, the
# test-image clusters (v3) and the probabilities that the trained run produced for the test set. The final models
# average the six runs: identity probabilities on the full identity matrix, p(new) on the logit scale. For v3 each test
# image is then blended with its test-image cluster (pooling weight 0.5 for leopards, none for hyenas), and p(new) is
# shifted so that the share of test images answered `new_individual` first matches `FINAL_SHARE`
# (tuned on the public leaderboard; see the submission log in the README).

# %%
import pickle
POOL_FINAL = {'hyena': float(os.environ.get('POOL_HYENA', 1.0)), 'leopard': 0.5}

def load_artifact(run):
    name = f'{run}_test_probs.npz'
    if os.path.exists(os.path.join(OUT_DIR, name)):          # trained in this session
        return read_artifact(os.path.join(OUT_DIR, name))
    path = find(name, required=False)                        # artifacts/ folder of the repo or an attached Kaggle dataset
    return read_artifact(path) if path else None

def final_ranking(d, P, L, sp, ver, shift):
    alpha = POOL_FINAL[sp] if ver == 'v3' else 1.0
    lab = d['lab'] if d.get('lab') is not None else np.arange(len(L))
    K = d['top'].shape[1]
    top = np.argsort(-P, 1)[:, :K]
    p_new = 1 / (1 + np.exp(-(L + shift)))
    Pt = np.zeros_like(P); np.put_along_axis(Pt, top, np.take_along_axis(P, top, 1), 1)
    Pm = pd.DataFrame(Pt).groupby(lab).transform('mean').values; pm = pd.Series(p_new).groupby(lab).transform('mean').values
    PP = alpha * Pt + (1 - alpha) * Pm; top2 = np.argsort(-PP, 1)[:, :K]; q = alpha * p_new + (1 - alpha) * pm
    PC = np.c_[np.take_along_axis(PP, top2, 1), q]
    labs = np.c_[d['names'][top2], np.full((len(q), 1), 'new_individual', object)]
    return np.take_along_axis(labs, np.argsort(-PC, 1)[:, :5], 1)

arts = {r: load_artifact(r) for r in FINAL_RUNS}
missing = [r for r, a in arts.items() if a is None]
if missing:
    print('artifacts missing for runs', missing, '-> final v2 / v3 not built (train these runs with TRAIN = True first)')
else:
    for ver in ['v2', 'v3']:
        rows = []
        for sp in ['hyena', 'leopard']:
            ds = [arts[r][(ver, sp)] for r in FINAL_RUNS]; d0 = ds[0]
            for d in ds[1:]:   # every run uses the full training set as gallery, so identities and test images line up
                assert (d['names'] == d0['names']).all() and (d['ids'] == d0['ids']).all()
            def full(d):
                M = np.zeros((len(d['top']), len(d['names']))); np.put_along_axis(M, d['top'], d['p_id'], 1); return M
            P = sum(full(d) for d in ds) / len(ds)
            L = sum(np.log(np.clip(d['p_raw'], 1e-5, 1 - 1e-5) / (1 - np.clip(d['p_raw'], 1e-5, 1 - 1e-5))) for d in ds) / len(ds)
            lo, hi = -8.0, 4.0
            for _ in range(40):   # binary search for the shift that gives the chosen share of new-first answers
                mid = (lo + hi) / 2
                if (final_ranking(d0, P, L, sp, ver, mid)[:, 0] == 'new_individual').mean() > FINAL_SHARE[sp]: hi = mid
                else: lo = mid
            pred = final_ranking(d0, P, L, sp, ver, lo)
            print(f'{ver} {sp}: {len(ds)} runs averaged, new-first share {(pred[:, 0] == "new_individual").mean():.3f}')
            rows += [(i, ' '.join(r)) for i, r in zip(d0['ids'], pred)]
        SUBS[ver] = write_sub(rows, f'submission_{ver}.csv')
    SUBS['v3'].to_csv(os.path.join(OUT_DIR, 'submission.csv'), index=False)
    print('submission.csv = v3 (six-run average)')
    ref = 'submissions/kaggle_history/sub-29.csv'
    if os.path.exists(ref):
        same = open(os.path.join(OUT_DIR, 'submission_v3.csv')).read() == open(ref).read()
        print('v3 identical to Kaggle submission sub-29:', same)
print('total runtime', round(time.time() - t0), 's')

# %% [markdown]
# # Report
#
# ## R1. Results of the three model versions
#
# | Version | What it adds | Validation MAP@5 (one run, seeds 0-23) | Public leaderboard |
# |---|---|---|---|
# | v1 | Cosine kNN on the raw descriptor, one `new_individual` threshold per species | 0.771 | 0.78 (same method as sub-02) |
# | v2 | Better embedding (power-norm, viewpoint projection, LDA blend 0.4), query expansion, learned re-ranker for every candidate and for "new" | 0.855 | not submitted alone |
# | v3 | v2 + SIFT geometric matching + second stage over test images, final = average of six runs | 0.879 (one run) | **0.87080** (sub-29) |
#
# Validation is the test-weighted MAP@5 of the design in R3 (about 40% new animals in validation, about 30% in test, so
# leaderboard scores are a little lower than validation scores).
#
# ## R2. How we got from 0.75 to 0.87080
#
# | Step (submission) | Change | Public LB |
# |---|---|---|
# | sub-01 to sub-03 | Teammates' first baselines (cosine kNN + threshold. PCA whitening dropped the score to 0.66) | 0.75 / 0.78 / 0.66 |
# | sub-04 | First full notebook: global similarity + LDA, logistic re-ranker, SIFT inliers, neighbour propagation | 0.81924 |
# | sub-05 | Power-norm + centering, LDA blend, query expansion over test images, gradient boosting + logistic re-ranker | 0.83468 |
# | sub-06 | Validation re-calibrated to the test set, side-aware features and opposite-flank candidates, same-animal clustering of test images | 0.83902 |
# | sub-07 | Leak fix (folds grouped by sighting), 24 validation splits, more re-ranker features, larger boosting | 0.84913 |
# | sub-08 / sub-10 | Predict `new_individual` less often (logit shift on p(new)), then an average of three runs | 0.85175 / 0.85322 |
# | sub-11 / sub-13 | Viewpoint nuisance projection (40 directions) | 0.86581 |
# | sub-15 | Hyena threshold re-tuned | 0.86743 |
# | sub-20 | LDA weight 0.7 -> 0.4, opposite-flank features without LDA | 0.86799 |
# | sub-21 | Average of two descriptor settings x three runs | 0.87019 |
# | **sub-29** | Leopard threshold re-tuned (share of new-first answers 0.386 -> 0.405) | **0.87080** |
#
# The full log of all 30 submissions, including the ones that did not help, is in the repository README.
#
# ## R3. Validation design and the leak we fixed
#
# * There is no validation file. A **random hold-out of training images** scored the baseline at about 0.85, but the same
#   model scored 0.75 on Kaggle: test photos of known animals come from other encounters, not from the same photo bursts.
# * Our split holds out **whole identities as new animals** (20% hyena / 25% leopard) and, for known animals, **one
#   encounter** (a seed photo and its nearest photos of the same animal, 30% of its photos), of which only 55% become
#   queries. These settings reproduced the leaderboard scores of sub-01 to sub-03 within about 0.02 and match three
#   near-duplicate statistics of the test set. Re-weighting validation to 30% new animals predicted sub-06 at 0.838
#   (actual 0.839).
# * **Leak:** the re-ranker is trained out-of-fold on the validation splits. With folds formed per split, near-duplicates
#   of a query (same sighting) sat in the training folds, the models memorised photos and validation was up to 2 points too
#   optimistic. Grouping folds by sighting (photos of one animal linked at similarity > 0.7) fixed it (sub-07, +1.0 on the LB).
#
# ## R4. Matching across flanks: viewpoint projection and LDA weight
#
# * Left and right flanks carry different spot patterns. For known validation queries whose animal has **no gallery photo
#   of the same flank** (about 10% of hyena and 16% of leopard known queries), top-1 accuracy was only 0.18, against 0.83
#   for same-flank queries.
# * **Viewpoint nuisance projection:** for each gallery animal we take its mean descriptor per viewpoint group and remove
#   the 40 strongest directions of these within-animal differences from every descriptor. Other-flank top-1 rose
#   0.18 -> 0.22 (top-12 recall 0.51 -> 0.58), same-flank stayed at 0.83. On the leaderboard this gave +1.26 (sub-10 -> sub-11),
#   much more than the +0.3 on validation.
# * **LDA hurts other-flank matching:** with only the opposite flank in the gallery, top-1 was 0.577 without LDA and
#   0.511 with the LDA blend at 0.7 (hyenas, leopards 0.623 vs 0.590). LDA weight 0.4 keeps same-flank accuracy (0.833)
#   and raises other-flank top-1 to 0.248. Opposite-flank features and candidates are now computed without LDA. Paired
#   validation (same splits) against the old setting: leopard +0.46 / +0.40 / +0.39, hyena +0.03 / +0.19 / +0.26 over
#   three sets of splits.
#
# ## R5. When to answer `new_individual` first
#
# The re-ranker is trained where about 40% of queries are new, so on the test set it predicts new too often. EM prior
# correction helps but is not enough, so the share of test images answered `new_individual` first was tuned per species on
# the leaderboard:
#
# | Species | Share of new-first answers -> public LB |
# |---|---|
# | Hyena | 0.437 -> 0.86359, 0.407 -> 0.86581, **0.380 -> 0.86743**, 0.353 -> 0.86632 |
# | Leopard | 0.339 -> 0.86057, 0.386 -> 0.87019, **0.405 -> 0.87080**, 0.424 -> 0.86817 |
#
# ## R6. Averaging runs and settings
#
# * Three runs on independent validation splits instead of one: +0.15 (sub-08 -> sub-10).
# * Two descriptor settings (PCA 384 / automatic shrinkage and PCA 512 / shrinkage 0.2), three runs each: either setting
#   alone scored 0.86618 / 0.86133, their average 0.87019. Averaging the out-of-fold validation predictions of runs on the
#   same splits showed the same effect (0.8644 / 0.8654 alone, 0.8690 together).
# * Adding more settings (PCA 768, LDA 0.3 with 60 directions, power 0.4, a LightGBM re-ranker) raised validation only
#   slightly (0.8707) and did not beat sub-21 on the public set (sub-26 to sub-28, within public-set noise).
#
# ## R7. Error analysis of the final model
#
# Validation, averaged model, 30% new animals:
# * About three quarters of the lost score comes from **known animals answered `new_individual` first**: 13% of known
#   hyena and 21% of known leopard queries. For these the true animal is the top known candidate in only 39% (hyena) /
#   31% (leopard) of cases and outside the top 5 in 32% / 48%: the evidence for the animal is weak, not just mis-weighted.
# * They are over-represented among leopard **front, back and unknown viewpoints** (front: 17.7% of these errors vs 10.3% of
#   all known leopard queries) and among photos with **no sibling photo in the test set** (alone in their test cluster:
#   58% / 68% vs 41% / 31% overall).
# * A wrong animal ranked first is rare (about 3.5% of known queries). New animals are answered well (about 92% get
#   `new_individual` first).
#
# ## R8. Limitations
#
# * Animals photographed only on the other flank, or only from the front or back, remain hard: the descriptor carries
#   little shared identity information across flanks and SIFT cannot match different flanks.
# * The new-animal threshold was tuned on the public 30% of the test set, so the private score may differ slightly.
# * Differences of about 0.002 on the public leaderboard are within noise (about 837 images), so close candidates could not
#   be ranked reliably there.
# * Training all six runs takes about 4-9 hours on CPU, so the notebook keeps the trained runs' outputs in
#   `artifacts/` and rebuilds the final files in under a minute.
#
# ## R9. Individual contributions
#
# Record from the repository (commits) and Kaggle (who uploaded each submission):
#
# | Member | GitHub commits | Kaggle submissions uploaded | What those submissions covered |
# |---|---|---|---|
# | Gerick Razdan | 7 | sub-04, sub-05, sub-06, sub-10, sub-11, sub-12, sub-20, sub-21, sub-22, sub-23 | First full notebook (v1 to v3), query expansion and boosted re-ranker, test-calibrated validation and side-aware features, averaging three runs, viewpoint projection, LDA weight 0.4 with opposite-flank features without LDA, averaging two descriptor settings and each setting alone, final notebook with saved run outputs |
# | Arnav Gupta | 8 | sub-01, sub-02, sub-03, sub-13, sub-14, sub-15, sub-24, sub-25, sub-29, sub-30 | First baselines (cosine kNN, PCA whitening), three viewpoint-projection runs averaged and hyena threshold tuning, adding the older LDA-0.7 runs to the average, leopard threshold tuning (best submission sub-29) |
# | Varenyam Singh | 6 | sub-07, sub-08, sub-09, sub-16, sub-17, sub-18, sub-19, sub-26, sub-27, sub-28 | Leak fix with sighting-grouped folds and larger re-ranker, new-animal threshold probes, hyena threshold overshoot test, 80-direction projection, cross-view weighted re-ranker, averages of four to six descriptor settings and hyena cluster pooling |
