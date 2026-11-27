# Average several runs of wildlife_reid.py (their test_probs.pkl files) into one submission.
#
# For each species: identity probabilities are averaged over runs on the full identity matrix, the "new individual"
# probability is averaged on the logit scale, each test image is blended with its test-image cluster (pooling weight
# 1.0 for hyenas = no pooling, 0.5 for leopards), and the logit of p(new) is shifted so that a chosen share of test
# images gets new_individual as first guess (shares tuned on the leaderboard: hyena 0.3805; leopard 0.3865, 0.405 in sub-29).
#
# Usage:
#   python ensemble.py OUT.csv SHARE_HYENA SHARE_LEOPARD run1/test_probs.pkl:weight run2/test_probs.pkl:weight ...
# Example (sub-29):
#   python ensemble.py sub-29.csv 0.3805 0.405 a0/test_probs.pkl:1 a24/test_probs.pkl:1 a48/test_probs.pkl:1 \
#                                             b0/test_probs.pkl:1 b24/test_probs.pkl:1 b48/test_probs.pkl:1
import pickle, sys
import numpy as np, pandas as pd

import os
POOL_ALPHA = {'hyena': float(os.environ.get('POOL_HYENA', 1.0)), 'leopard': 0.5}   # POOL_HYENA=0.5 in sub-28


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def full(R, v):
    M = np.zeros((len(R['top']), len(R['names'])))
    np.put_along_axis(M, R['top'], v, 1)
    return M


def ranked(R, p_id, p_new, alpha, K):
    lab = R['lab']; P = full(R, p_id)
    Pm = pd.DataFrame(P).groupby(lab).transform('mean').values
    pm = pd.Series(p_new).groupby(lab).transform('mean').values
    PP = alpha * P + (1 - alpha) * Pm; top = np.argsort(-PP, 1)[:, :K]; q = alpha * p_new + (1 - alpha) * pm
    PC = np.c_[np.take_along_axis(PP, top, 1), q]
    labs = np.c_[R['names'][top], np.full((len(q), 1), 'new_individual', object)]
    return np.take_along_axis(labs, np.argsort(-PC, 1)[:, :5], 1)


def main():
    out, share = sys.argv[1], {'hyena': float(sys.argv[2]), 'leopard': float(sys.argv[3])}
    runs = [(pickle.load(open(a.rsplit(':', 1)[0], 'rb')), float(a.rsplit(':', 1)[1])) for a in sys.argv[4:]]
    rows = []
    for sp in ['hyena', 'leopard']:
        ds = [(r[('v3', sp)], w) for r, w in runs]
        base = ds[0][0]; ids = base['ids']; W = sum(w for _, w in ds)
        for d, _ in ds[1:]:   # all runs use the full training set as gallery, so identities and test images line up
            assert (d['Rt']['names'] == base['Rt']['names']).all() and (d['ids'] == ids).all()
        Pfull = sum(w * full(d['Rt'], d['p_id']) for d, w in ds) / W
        L = sum(w * logit(d['p_raw']) for d, w in ds) / W
        K = max(d['Rt']['top'].shape[1] for d, _ in ds)
        top = np.argsort(-Pfull, 1)[:, :K]; R = dict(base['Rt'], top=top); pid = np.take_along_axis(Pfull, top, 1)
        lo, hi = -8.0, 4.0
        for _ in range(40):   # binary search for the shift that gives the chosen share of new-first answers
            mid = (lo + hi) / 2
            got = (ranked(R, pid, 1 / (1 + np.exp(-(L + mid))), POOL_ALPHA[sp], K)[:, 0] == 'new_individual').mean()
            if got > share[sp]: hi = mid
            else: lo = mid
        pred = ranked(R, pid, 1 / (1 + np.exp(-(L + lo))), POOL_ALPHA[sp], K)
        print(f'{sp}: {len(ds)} runs, new-first share {(pred[:, 0] == "new_individual").mean():.3f} (logit shift {lo:.2f})')
        rows += [(i, ' '.join(r)) for i, r in zip(ids, pred)]
    pd.DataFrame(rows, columns=['id', 'predictions']).to_csv(out, index=False)
    print('wrote', out, len(rows), 'rows')


if __name__ == '__main__':
    main()
