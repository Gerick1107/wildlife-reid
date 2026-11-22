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
VAL_SEEDS = [0, 1, 2, 3, 4, 5]    # random validation splits (more = more training data for the re-ranker)
# Validation split settings: fraction of identities held out as "new", fraction of a known identity's images held out,
# cap on images per identity, and `mix` = share of known identities whose held-out images form one "encounter"
# (a seed image plus its nearest images of the same animal) instead of random images. mix=1 reproduced the friends'
# real leaderboard scores (0.75 / 0.66) best, i.e. test photos of known animals come from different sightings.
SPLIT_CFG = {
    'hyena':   dict(new_frac=0.20, qfrac=0.30, cap=None, mix=1.0),
    'leopard': dict(new_frac=0.25, qfrac=0.30, cap=20, mix=1.0),
}
LDA_BLEND = 0.7      # weight of the LDA similarity in the blended similarity
PCA_DIM = 384        # PCA dimension before LDA
CENTROID_W = 0.15    # weight of identity-centroid similarity
KC = 8               # candidate identities per query passed to the re-ranker
QE_TAU, QE_W = 0.4, 0.5   # query expansion: average each query with its similar (> QE_TAU) query images
HGB_W = 0.7          # re-ranker = HGB_W * gradient boosting + (1 - HGB_W) * logistic regression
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

# %% [markdown]
# ## 2. SIFT keypoints (v3 only)
# RootSIFT (L1-normalise, then square root) usually matches better than raw SIFT. All arrays are loaded once into memory
# (about 2.5 GB), because reading an `.npz` from several threads is not safe.

# %%
SIFT = {}
p_tr = find('sift_features_train.npz', False)
p_te = find('sift_features_test.npz', False)
if USE_SIFT and p_tr and p_te:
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
    print('SIFT files not found or disabled: v3 will be skipped')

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
    from joblib import Parallel, delayed
    todo = list({p for p in pairs if p not in PAIR_CACHE})
    if todo:
        chunks = [todo[i:i + 400] for i in range(0, len(todo), 400)]
        res = Parallel(n_jobs=N_JOBS, prefer='threads')(delayed(lambda c: [match_pair(*p) for p in c])(c) for c in chunks)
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

def embed(Xg, yg, Xq):
    pg, pq = pw(Xg), pw(Xq); mu = pg.mean(0)
    cg, cq = l2n(pg - mu), l2n(pq - mu)
    cnt = pd.Series(yg).value_counts(); keep = np.isin(yg, cnt[cnt >= 2].index)
    pca = PCA(min(PCA_DIM, len(cg) - 1), random_state=SEED).fit(cg)
    lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto').fit(pca.transform(cg[keep]), yg[keep])
    lg, lq = l2n(lda.transform(pca.transform(cg))), l2n(lda.transform(pca.transform(cq)))
    b = LDA_BLEND
    return np.c_[cg * np.sqrt(1 - b), lg * np.sqrt(b)], np.c_[cq * np.sqrt(1 - b), lq * np.sqrt(b)]

def retrieve(gal, Xg, qry, Xq, sift=False):
    """gal/qry: DataFrames (id, viewpoint, [identity]). Returns dict with candidates and features."""
    yg = gal['identity'].to_numpy(object); vg = gal['viewpoint'].to_numpy(object); vq = qry['viewpoint'].to_numpy(object)
    G, Q = embed(Xg, yg, Xq)
    # query expansion: photos from the same sighting are pooled, so a poor photo borrows from better ones
    A = Q @ Q.T; np.fill_diagonal(A, 0); A = np.where(A > QE_TAU, A, 0); deg = A.sum(1, keepdims=True)
    Q = l2n(Q + QE_W * (A @ Q) / (deg + 1e-6) * (deg > 0))
    S = Q @ G.T
    Sqq = Q @ Q.T; np.fill_diagonal(Sqq, -9)
    order, starts, names, col = id_layout(yg)
    Smax = np.maximum.reduceat(S[:, order], starts, axis=1)
    C = np.zeros((len(names), G.shape[1]), np.float32); np.add.at(C, col, G)
    Scen = Q @ l2n(C).T
    Ssv = np.where(vq[:, None] == vg[None, :], S, -1.0)
    Smax_sv = np.maximum.reduceat(Ssv[:, order], starts, axis=1)
    nimg = np.bincount(col, minlength=len(names))
    Sid = (Smax + CENTROID_W * Scen) / (1 + CENTROID_W)
    top = np.argsort(-Sid, 1)[:, :KC]
    sc = np.take_along_axis(Sid, top, 1)
    tk = lambda A: np.take_along_axis(A, top, 1)
    qq = np.sort(Sqq, 1)[:, ::-1][:, :3]
    s1 = sc[:, 0]
    side = np.isin(vq, ['left', 'right']).astype(np.float32)
    qf = [s1, s1 - sc[:, 1], sc[:, 1] - sc[:, 2], qq[:, 0], qq[:, 0] - s1, qq[:, 1], qq[:, 2], tk(Smax)[:, 0], side]
    cf = [sc, s1[:, None] - sc, tk(Smax), tk(Scen), tk(Smax_sv), np.log1p(nimg[top]),
          np.broadcast_to(np.arange(KC), top.shape).astype(np.float32), np.c_[sc[:, :-1] - sc[:, 1:], np.zeros(len(sc))]]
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
        qf += [li[:, 0], srt[:, 0], srt[:, 0] - srt[:, 1], lg_.max(1)]
    return dict(names=np.asarray(names, object), top=top, sc=sc, Q=Q,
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

def make_split(df, X, seed, new_frac, qfrac, cap, mix):
    rng = np.random.default_rng(seed)
    uid = df['identity'].unique()
    new = set(rng.choice(uid, int(round(new_frac * len(uid))), replace=False))
    isq = np.zeros(len(df), bool); drop = np.zeros(len(df), bool)
    for ident, idx in df.groupby('identity').indices.items():
        idx = rng.permutation(idx)
        if ident in new:
            k = len(idx) if cap is None else min(len(idx), cap)
            isq[idx[:k]] = True; drop[idx[k:]] = True
        elif len(idx) >= 2:
            n = min(len(idx) - 1, max(1, int(round(qfrac * len(idx)))))
            if cap is not None: n = min(n, cap)
            if len(idx) >= 3 and rng.random() < mix:   # one "encounter": a seed image and its nearest same-animal images
                V = l2n(X[idx]); take = idx[np.argsort(-(V @ V[0]))[:n]]
            else:
                take = idx[:n]
            isq[take] = True
    return isq, drop, new

# %% [markdown]
# ## 4. Validation splits
# For each species and each seed: gallery = remaining training images; queries = held-out images; true label =
# identity, or `new_individual` for held-out identities.

# %%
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
# Leave-one-split-out evaluation: train the two re-ranker models on all splits but one, score the held-out split.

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
        self.gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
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
    qf2 = np.c_[logit(p_new), pn.max(1), pn.sum(1) / (ws.sum(1) + 1e-6), ws[:, 0]]
    return dict(R, qf=np.c_[R['qf'], qf2].astype(np.float32), cf=np.concatenate([R['cf'], cf2], -1).astype(np.float32))

def stage1_oof(Rs, Ys, keys):
    """Stage-1 predictions for each split from a model trained on the other given splits, then neighbour features."""
    out = {}
    for k in keys:
        inner = [t for t in keys if t != k]
        mi, mn, _ = fit_models([Rs[t] for t in inner], [Ys[t] for t in inner])
        out[k] = add_neighbour_feats(Rs[k], *predict_models(Rs[k], mi, mn))
    return out

versions = ['v2'] + (['v3'] if USE_SIFT else [])
VALR = {}
for ver in versions:
    for sp in ['hyena', 'leopard']:
        tt = time.time()
        Rs = {s: retrieve(VAL[(sp, s)]['gal'], VAL[(sp, s)]['Xg'], VAL[(sp, s)]['qry'], VAL[(sp, s)]['Xq'], sift=(ver == 'v3')) for s in VAL_SEEDS}
        VALR[(ver, sp)] = Rs
        Ys = {s: VAL[(sp, s)]['y'] for s in VAL_SEEDS}
        sc = []
        for hold in VAL_SEEDS:
            tr_s = [s for s in VAL_SEEDS if s != hold]
            mi, mn, _ = fit_models([Rs[s] for s in tr_s], [Ys[s] for s in tr_s])
            p_id, p_new = predict_models(Rs[hold], mi, mn)
            if ver == 'v3':   # stage 2 (nested: the held-out split's labels are never used for its own features)
                aug = stage1_oof(Rs, Ys, tr_s)
                mi2, mn2, _ = fit_models([aug[s] for s in tr_s], [Ys[s] for s in tr_s])
                Rh = add_neighbour_feats(Rs[hold], p_id, p_new)
                p_id, p_new = predict_models(Rh, mi2, mn2)
                sc.append(map5(rank_labels(Rh, p_id, p_new), Ys[hold]))
            else:
                sc.append(map5(rank_labels(Rs[hold], p_id, p_new), Ys[hold]))
        results[(ver, sp)] = float(np.mean(sc))
        print(f'{ver} {sp}: val MAP@5 {np.mean(sc):.4f}  (per split {np.round(sc, 4)})  [{time.time() - tt:.0f}s]')

# %% [markdown]
# ## 7. Validation summary
# Test-weighted score = species MAP weighted by the number of test images of each species.

# %%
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

SUBS, PRIORS = {}, {}
# v1
rows = []
for sp in ['hyena', 'leopard']:
    m, mt = (train['species'] == sp).values, (test['species'] == sp).values
    L, sc = v1_scores(train[m], Xtr[m], Xte[mt])
    for i, p in zip(test['id'][mt], v1_predict(L, sc, V1_T[sp])):
        rows.append((i, ' '.join(p)))
SUBS['v1'] = write_sub(rows, 'submission_v1.csv')

for ver in versions:
    rows = []
    for sp in ['hyena', 'leopard']:
        Rs = VALR[(ver, sp)]; Ys = {s: VAL[(sp, s)]['y'] for s in VAL_SEEDS}
        mi, mn, pv = fit_models([Rs[s] for s in VAL_SEEDS], [Ys[s] for s in VAL_SEEDS])
        m, mt = (train['species'] == sp).values, (test['species'] == sp).values
        Rt = retrieve(train[m].reset_index(drop=True), Xtr[m], test[mt].reset_index(drop=True), Xte[mt], sift=(ver == 'v3'))
        if ver == 'v3':
            Rt = add_neighbour_feats(Rt, *predict_models(Rt, mi, mn))
            aug = stage1_oof(Rs, Ys, VAL_SEEDS)
            mi, mn, pv = fit_models([aug[s] for s in VAL_SEEDS], [Ys[s] for s in VAL_SEEDS])
        _, p_raw = predict_models(Rt, mi, mn)
        pi = em_prior(p_raw, pv)
        shift = np.log(pi / (1 - pi)) - np.log(pv / (1 - pv))
        PRIORS[(ver, sp)] = (pv, pi)
        p_id, p_new = predict_models(Rt, mi, mn, prior_shift=shift)
        print(f'{ver} {sp}: new share in validation {pv:.3f}, estimated in test {pi:.3f}')
        for i, p in zip(test['id'][mt], rank_labels(Rt, p_id, p_new)):
            rows.append((i, ' '.join(p)))
    SUBS[ver] = write_sub(rows, f'submission_{ver}.csv')

best = max(['v1'] + versions, key=lambda v: summary.loc[v, 'test-weighted'])
SUBS[best].to_csv(os.path.join(OUT_DIR, 'submission.csv'), index=False)
print('submission.csv =', best)

json.dump({'val': {f'{k[0]}_{k[1]}': v for k, v in results.items()},
           'priors': {f'{k[0]}_{k[1]}': v for k, v in PRIORS.items()},
           'v1_thresholds': V1_T, 'best': best, 'runtime_s': round(time.time() - t0)},
          open(os.path.join(OUT_DIR, 'results.json'), 'w'), indent=2)
print('total runtime', round(time.time() - t0), 's')

# %% [markdown]
# ## 9. Error analysis (for the report)
# Where does the best model lose points? Split held-out queries into known vs new, and look at the confusion between
# "predicted new first" and "truly new".

# %%
ver = versions[-1]
for sp in ['hyena', 'leopard']:
    Rs = VALR[(ver, sp)]; hold = VAL_SEEDS[0]; tr_s = [s for s in VAL_SEEDS if s != hold]
    Ys = {s: VAL[(sp, s)]['y'] for s in VAL_SEEDS}
    mi, mn, _ = fit_models([Rs[s] for s in tr_s], [Ys[s] for s in tr_s])
    p_id, p_new = predict_models(Rs[hold], mi, mn); Rh = Rs[hold]
    if ver == 'v3':
        aug = stage1_oof(Rs, Ys, tr_s); mi2, mn2, _ = fit_models([aug[s] for s in tr_s], [Ys[s] for s in tr_s])
        Rh = add_neighbour_feats(Rs[hold], p_id, p_new); p_id, p_new = predict_models(Rh, mi2, mn2)
    pred = rank_labels(Rh, p_id, p_new); y = Ys[hold]
    isnew = y == 'new_individual'; first_new = pred[:, 0] == 'new_individual'
    vp = VAL[(sp, hold)]['qry']['viewpoint'].values
    print(f'--- {sp} ({ver}) ---')
    print(f'  MAP known queries {map5(pred[~isnew], y[~isnew]):.4f} | MAP new queries {map5(pred[isnew], y[isnew]):.4f}')
    print(f'  truly new & predicted new first: {np.mean(first_new[isnew]):.3f} | known but predicted new first: {np.mean(first_new[~isnew]):.3f}')
    print(f'  known top-1 acc {np.mean(pred[~isnew, 0] == y[~isnew]):.3f} | known in top-5 {np.mean((pred[~isnew] == y[~isnew, None]).any(1)):.3f}')
    by_vp = pd.Series([map5(pred[i:i+1], y[i:i+1]) for i in range(len(y))]).groupby(vp).agg(['mean', 'count'])
    print('  MAP by viewpoint:\n', by_vp.sort_values('count', ascending=False).round(3).to_string())
