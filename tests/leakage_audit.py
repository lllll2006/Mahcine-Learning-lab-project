"""Leakage audit: exact overlap, near-duplicates (MinHash + exact Jaccard), and accuracy with / without near-duplicates.

Usage:  python tests/leakage_audit.py splits.pkl
splits.pkl holds the notebook's splits. Make it by running the notebook up to section 4 (the train / validation /
test split) and then, in a new cell:
    import pickle
    keep = ['code', 'ingredients_text', 'text_key', 'allergens_from_user', 'split'] + YC + TC
    pickle.dump({'df': df[keep], 'holdout': holdout[[c for c in keep if c != 'split']]}, open('splits.pkl', 'wb'))
"""
import collections, pickle, sys, time
import joblib, numpy as np, pandas as pd
ROOT = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0, ROOT)
import allergen_checker as m
A = m.ALLERGENS; YC = [f'y_{a}' for a in A]; TC = [f't_{a}' for a in A]
d = pickle.load(open(sys.argv[1], 'rb'))
df, hold = d['df'], d['holdout']
new = pd.read_csv(f'{ROOT}/data/off_new_products_2026-10-19.csv.gz', keep_default_na=False, dtype={'code': str})
train, val, old = df[df.split == 'train'], df[df.split == 'val'], df[df.split == 'old_test']
print('1. EXACT OVERLAP (normalised ingredient text / barcode)')
sets = {'train': train, 'val': val, 'old_test': old, 'hold-out': hold, 'new products': new}
for a, b in [('train', 'val'), ('train', 'old_test'), ('train', 'hold-out'), ('val', 'hold-out'), ('train', 'new products'),
             ('val', 'new products'), ('hold-out', 'new products')]:
    t = len(set(sets[a].text_key) & set(sets[b].text_key))
    c = len(set(sets[a].code.astype(str)) & set(sets[b].code.astype(str)))
    print(f'   {a:>9} vs {b:<13}: shared texts {t}, shared barcodes {c}')

# ---- near-duplicates: MinHash LSH on word sets (numbers removed), then exact Jaccard
def wordset(k):
    return frozenset(w for w in k.split() if not w.isdigit())
ref = pd.concat([train, val])                       # everything the model or its thresholds learned from
ref_sets = [wordset(k) for k in ref.text_key]
vocab = {}
def ids(s):
    return np.array([vocab.setdefault(w, len(vocab)) for w in s] or [0], dtype=np.int64)
P = (1 << 31) - 1; rng = np.random.default_rng(0)
Acoef, Bcoef = rng.integers(1, P, 64, dtype=np.int64), rng.integers(0, P, 64, dtype=np.int64)
def sig(s):
    x = ids(s)
    return ((Acoef[:, None] * x[None, :] + Bcoef[:, None]) % P).min(1)
t0 = time.time()
buckets = collections.defaultdict(list)
for i, s in enumerate(ref_sets):
    g = sig(s)
    for band in range(16):
        buckets[(band, g[band * 4:(band + 1) * 4].tobytes())].append(i)
print(f'\n   (indexed {len(ref_sets):,} training + validation texts in {time.time() - t0:.0f}s)')
def best_jaccard(s):
    g = sig(s); cand = collections.Counter()
    for band in range(16):
        for i in buckets.get((band, g[band * 4:(band + 1) * 4].tobytes()), ()):
            cand[i] += 1
    best = 0.0
    for i, _ in cand.most_common(300):
        r = ref_sets[i]; j = len(s & r) / len(s | r) if s | r else 0
        best = max(best, j)
    return best
hold = hold.copy(); new = new.copy()
hold['nearest'] = [best_jaccard(wordset(k)) for k in hold.text_key]
new['nearest'] = [best_jaccard(wordset(k)) for k in new.text_key]
print('\n2. NEAR-DUPLICATES: share of test products whose most similar training/validation product has >= X% word overlap')
for name, t in [('hold-out (103,717)', hold), ('new products (1,364)', new)]:
    print(f'   {name:<22}' + '  '.join(f'>= {int(x*100)}%: {(t.nearest >= x).mean():6.1%}' for x in (0.5, 0.8, 0.9, 1.0)))

# ---- accuracy with and without near-duplicates (the saved model, exactly as the app uses it)
b = joblib.load(f'{ROOT}/allergen_model.joblib'); mt = m.make_matcher(b)
thr = np.array([b['thresholds'][a] for a in A])
def predict(texts):
    X = m.prepare(texts, mt); S = m.model_scores(b['model'], X)
    P_ = (S >= thr) | X[m.LEX_COLS].values.astype(bool)
    return P_, P_ | X[m.LEXT_COLS].values.astype(bool)
def metr(Y, P_):
    t, p = Y.ravel(), P_.ravel(); tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    return f'accuracy {((t == p).mean()):.4f}  recall {tp / (tp + fn):.4f}  precision {tp / (tp + fp):.4f}  ({len(Y):,} products)'
print('\n3. ACCURACY, (a) product x single allergy, normal mode | strict mode (app default)')
for name, t in [('hold-out', hold), ('new products', new)]:
    Pn, Ps = predict(t.ingredients_text.tolist()); Y = t[YC].values.astype(bool)
    for sub, mask in [('all', np.ones(len(t), bool)), ('no near-duplicate (< 80% overlap)', (t.nearest < 0.8).values),
                      ('has a near-duplicate (>= 80%)', (t.nearest >= 0.8).values)]:
        if mask.sum():
            print(f'   {name:<13} {sub:<34} normal: {metr(Y[mask], Pn[mask])}')
            print(f'   {"":<13} {"":<34} strict: {metr(Y[mask], Ps[mask])}')
