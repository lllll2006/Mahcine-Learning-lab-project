"""Test the saved model on products that were added to Open Food Facts AFTER the training snapshot (2026-10-07).

These products did not exist when the model was built, so this is the most honest test: nothing was trained,
tuned or checked on them. Cleaning is exactly the notebook's (sections 2 and 2.1), and any product whose
ingredient text also appears in the snapshot is dropped.

Usage
  1. Build the test set from a newer OFF extract (made like the notebook's section 1.3, e.g. off_en_2026-10-19.csv.gz):
       python tests/evaluate_new_products.py --extract path/to/new_extract.csv.gz
     This writes data/off_new_products_<date>.csv.gz (only the new, cleaned products) and scores it.
  2. Score a test set that was already built:
       python tests/evaluate_new_products.py --new data/off_new_products_2026-10-19.csv.gz
"""
import argparse
import collections
import json
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import allergen_checker as m  # noqa: E402
from allergen_checker import ALLERGENS, OFF_TAG, TAG2KEY, normalize_text, tokens, unaccent  # noqa: E402

SNAPSHOT = os.path.join(ROOT, 'data', 'off_en_products_2026-10-07.csv.xz')
TAX_DIR = os.path.join(ROOT, 'taxonomies')
TAXONOMY_FILES = ['allergens', 'ingredients', 'additives', 'additives_classes', 'vitamins', 'minerals', 'nucleotides',
                  'other_nutritional_substances', 'amino_acids']
YC, TC = [f'y_{a}' for a in ALLERGENS], [f't_{a}' for a in ALLERGENS]


# ----------------------------------------------------------------------------- the notebook's cleaning (sections 1.2, 2, 2.1)
def slugify(s):
    return re.sub(r'[^a-z0-9]+', '-', unaccent(s.lower())).strip('-')


def parse_taxonomy(path):
    entries, cur = [], None
    with open(path, encoding='utf-8') as f:
        for raw in list(f) + ['']:
            line = raw.strip()
            if not line:
                if cur and cur['names']:
                    lang = next(iter(cur['names']))
                    cur['id'] = lang + ':' + slugify(cur['names'][lang][0])
                    entries.append(cur)
                cur = None
                continue
            if line.startswith('#'):
                continue
            cur = cur or {'names': {}, 'parents': [], 'props': {}}
            if line.startswith('<'):
                cur['parents'].append(line[1:].strip())
                continue
            mm = re.match(r'^([a-z_]+):([a-z_]+):\s*(.*)$', line)
            if mm:
                if mm.group(1) not in ('stopwords', 'synonyms'):
                    cur['props'][mm.group(1)] = mm.group(3)
                continue
            mm = re.match(r'^([a-z]{2,3}(?:_[a-z]{2})?):\s*(.*)$', line)
            if mm:
                cur['names'].setdefault(mm.group(1), []).extend(n.strip() for n in mm.group(2).split(',') if n.strip())
    return entries


WORD = re.compile(r'[^\W\d_]{2,}')
EXTRA_EN = """and or of with from contains contain may less than the a an in to for as added natural naturally
artificial flavor flavors flavour flavours flavoring flavouring color colors colour colours preservative preservatives
freshness emulsifier emulsifiers stabilizer stabiliser stabilizers thickener acidity regulator regulators raising agent
agents antioxidant ingredients ingredient made produced facility also processes product products traces trace nuts
organic each following one more not present including include per serving powder dried dry fresh frozen cooked whole
ground concentrate concentrated extract partially hydrogenated enriched bleached unbleached refined modified reduced
vitamin minerals sea juice puree water""".split()


def clean(raw):
    en_vocab, other_vocab = set(EXTRA_EN), set()
    for name in TAXONOMY_FILES:
        for e in parse_taxonomy(f'{TAX_DIR}/{name}.txt'):
            for lang, names in e['names'].items():
                ws = {w for n in names for w in WORD.findall(unaccent(n.lower()))}
                (en_vocab if lang in ('en', 'xx') else other_vocab).update(ws)
    foreign_only = other_vocab - en_vocab

    def english_score(text):
        words = WORD.findall(unaccent(text.lower()))
        en = sum(w in en_vocab for w in words)
        fo = sum((w in foreign_only) or not w.isascii() for w in words)
        return en / (en + fo) if en + fo else 0.0

    def count(d, step):
        print(f'   {step:<62} {len(d):>8,} rows')
        return d

    df = raw.copy()
    for c in ['allergens_tags', 'traces_tags', 'ingredients_text', 'allergens_from_user', 'traces_from_user', 'countries_tags']:
        df[c] = df[c].fillna('').astype(str)
    count(df, '0. new products, ingredients parsed in English')
    df = count(df[df.ingredients_completed.astype(str) == 'True'], '1. ingredient list marked "completed"')
    df = count(df[df.ingredients_text.map(english_score) >= 0.85], '2. text is English')
    df['ingredients_n'] = pd.to_numeric(df.ingredients_n, errors='coerce')
    df['unknown_ingredients_n'] = pd.to_numeric(df.unknown_ingredients_n, errors='coerce')
    df = count(df[df.ingredients_n >= 1], '3a. OFF found at least one ingredient')
    df = count(df[df.unknown_ingredients_n / df.ingredients_n <= 0.2], '3b. OFF recognised >= 80% of the ingredients')
    n_chars = df.ingredients_text.str.len()
    df = count(df[(n_chars >= 3) & (n_chars <= 5000)], '4. text length 3 - 5,000 characters')
    sets = lambda col: col.map(lambda s: set(s.split(',')) if s else set())
    df[YC] = np.array([[OFF_TAG[a] in t for a in ALLERGENS] for t in sets(df.allergens_tags)], dtype=np.int8)
    df[TC] = np.array([[OFF_TAG[a] in t for a in ALLERGENS] for t in sets(df.traces_tags)], dtype=np.int8)
    df['text_key'] = df.ingredients_text.map(lambda t: ' '.join(tokens(normalize_text(t))))
    df = count(df[df.text_key.str.len() > 0], '5. text not empty after normalisation')
    g = df.groupby('text_key')
    agg = {c: 'max' for c in YC + TC}
    agg.update({c: 'first' for c in df.columns if c not in YC + TC + ['text_key']})
    df = count(g.agg(agg).reset_index(), '6. de-duplicated')
    return df


def build(extract_path, out_path):
    print('Building the new-products test set')
    snap = pd.read_csv(SNAPSHOT, dtype={'code': str}, keep_default_na=False, usecols=['code', 'ingredients_text'])
    new = pd.read_csv(extract_path, dtype={'code': str}, keep_default_na=False)
    print(f'   snapshot 2026-10-07: {len(snap):,} products | new extract: {len(new):,} products')
    new = new[~new.code.isin(set(snap.code))]
    df = clean(new.drop(columns=[c for c in ['created_t'] if c in new.columns]))
    seen = set(snap.ingredients_text.map(lambda t: ' '.join(tokens(normalize_text(t)))))
    df = df[~df.text_key.isin(seen)].reset_index(drop=True)
    print(f'   {"7. ingredient text not in the snapshot (no overlap with training)":<62} {len(df):>8,} rows')
    df.to_csv(out_path, index=False, compression='gzip')
    print('   saved', out_path)
    return df


# ----------------------------------------------------------------------------- the notebook's metrics (section 5.1)
USER_WEIGHTS = {'milk': .20, 'eggs': .18, 'peanuts': .17, 'tree_nuts': .14, 'sesame': .09, 'gluten': .08,
                'soybeans': .04, 'fish': .03, 'crustaceans': .03, 'molluscs': .01, 'mustard': .01,
                'sulphites': .01, 'celery': .005, 'lupin': .005}


def make_user_panel(n_users=1000, seed=0):
    rng = np.random.default_rng(seed)
    w = np.array([USER_WEIGHTS[a] for a in ALLERGENS]); w = w / w.sum()
    U = np.zeros((n_users, len(ALLERGENS)), dtype=bool)
    for i, k in enumerate(rng.choice([1, 2, 3], size=n_users, p=[.5, .3, .2])):
        U[i, rng.choice(len(ALLERGENS), size=k, replace=False, p=w)] = True
    return U


def metrics(t, p):
    t, p = np.asarray(t, bool).ravel(), np.asarray(p, bool).ravel()
    tp, tn, fp, fn = int((t & p).sum()), int((~t & ~p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    return {'accuracy': (tp + tn) / len(t), 'recall': tp / (tp + fn) if tp + fn else np.nan,
            'precision': tp / (tp + fp) if tp + fp else np.nan, 'false_SAFE': fn, 'false_NOT_SAFE': fp}


def panel(Y, P, U):
    t = (Y.astype(np.int32) @ U.T.astype(np.int32)) > 0
    p = (P.astype(np.int32) @ U.T.astype(np.int32)) > 0
    return metrics(t, p)


def score(df, bundle):
    matcher = m.make_matcher(bundle)
    X = m.prepare(df.ingredients_text.tolist(), matcher)
    S = m.model_scores(bundle['model'], X)
    LEX, LEXT = X[m.LEX_COLS].values.astype(bool), X[m.LEXT_COLS].values.astype(bool)
    P = (S >= np.array([bundle['thresholds'][a] for a in ALLERGENS])) | (LEX if bundle['lexicon_safety_net'] else False)
    Y, T = df[YC].values.astype(bool), df[TC].values.astype(bool)
    U = make_user_panel()
    rows = []
    for name, y, p in [('always SAFE (baseline)', Y, np.zeros_like(Y)), ('rules-only word list (baseline)', Y, LEX),
                       ('FINAL, normal mode', Y, P), ('FINAL, strict mode (app default), vs contains labels', Y, P | LEXT),
                       ('FINAL, strict mode, vs contains + traces labels', Y | T, P | LEXT)]:
        a, b = metrics(y, p), panel(y, p, U)
        rows.append({'system': name, **{f'{k} (a)': v for k, v in a.items()}, 'accuracy (b)': b['accuracy'],
                     'recall (b)': b['recall']})
    res = pd.DataFrame(rows).set_index('system')
    per = pd.DataFrame({a: {'support': int(Y[:, j].sum()), 'recall': metrics(Y[:, j], P[:, j])['recall'],
                            'precision': metrics(Y[:, j], P[:, j])['precision']} for j, a in enumerate(ALLERGENS)}).T

    # why the misses happen (same causes as notebook section 10)
    multi = {}
    for e in parse_taxonomy(f'{TAX_DIR}/allergens.txt'):
        if e['id'] in TAG2KEY:
            for names in e['names'].values():
                for n in names:
                    multi[' '.join(unaccent(n.lower()).split())] = TAG2KEY[e['id']]

    def user_keys(s):
        keys = set()
        for item in re.sub(r'^\(\w+\)\s*', '', s).split(','):
            item = item.strip()
            if item in TAG2KEY:
                keys.add(TAG2KEY[item]); continue
            item = re.sub(r'^\w\w:', '', item)
            k = multi.get(' '.join(unaccent(item.lower()).split()))
            keys |= {k} if k else matcher.allergens(normalize_text(item))
        return keys
    causes = collections.Counter()
    examples = []
    for i, j in np.argwhere(Y & ~P):
        a = ALLERGENS[j]
        if LEXT[i, j]:
            causes['A. "may contain" allergen labelled as contains (OFF label)'] += 1
        elif a in user_keys(df.allergens_from_user.iloc[i]):
            causes['B. label only from the user-entered allergen field'] += 1
        else:
            causes['C. derived by OFF from the text, missed by us'] += 1
            examples.append((a, df.ingredients_text.iloc[i][:220]))
    fixed = [matcher.fixer.fix(normalize_text(t))[1] for t in df.ingredients_text]
    return res, per, causes, examples, fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extract', help='newer OFF extract (CSV) to build the test set from')
    ap.add_argument('--new', help='an already built new-products test set')
    ap.add_argument('--date', default='2026-10-19')
    ap.add_argument('--build-only', action='store_true', help='only build the test set, do not score it')
    args = ap.parse_args()
    out = args.new or os.path.join(ROOT, 'data', f'off_new_products_{args.date}.csv.gz')
    df = build(args.extract, out) if args.extract else pd.read_csv(out, keep_default_na=False)
    if args.build_only:
        return
    bundle = joblib.load(os.path.join(ROOT, 'allergen_model.joblib'))
    res, per, causes, examples, fixed = score(df, bundle)
    pd.set_option('display.width', 220)
    print(f'\nNEW PRODUCTS (added to Open Food Facts after 2026-10-07): {len(df):,} products, '
          f'{int(df[YC].values.sum()):,} (product, allergen) NOT SAFE pairs')
    print(res.round(4).to_string())
    print('\nPer allergen (final system, normal mode):'); print(per.round(3).to_string())
    print('\nWhy the false SAFE decisions happen:'); [print(f'   {n:>5}  {c}') for c, n in causes.most_common()]
    print('\nC examples (the ones we may own):'); [print(f'   [{a}] {t}') for a, t in examples[:12]]
    changes = collections.Counter(kv for f in fixed for kv in f.items())
    print(f'\nSpelling fixer changed a word in {sum(map(bool, fixed)):,} of {len(df):,} new texts:',
          ', '.join(f'{a}->{b} ({n})' for (a, b), n in changes.most_common(20)))
    json.dump({'n_products': len(df), 'results': res.round(4).reset_index().to_dict('records'),
               'causes': dict(causes)}, open(out.replace('.csv.gz', '_results.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
