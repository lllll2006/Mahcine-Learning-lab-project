"""allergen_checker.py - shared text processing + inference for the allergen checker.

Written by the notebook (allergen_classifier.ipynb) so that training and the app use
exactly the same cleaning code.  Only depends on numpy / pandas / scikit-learn / joblib.
"""
import collections
import html
import re
import unicodedata

import numpy as np
import pandas as pd

# The 14 EU-regulated allergens (Regulation (EU) No 1169/2011, Annex II) and their Open Food Facts tags
ALLERGENS = ['gluten', 'crustaceans', 'eggs', 'fish', 'peanuts', 'soybeans', 'milk',
             'tree_nuts', 'celery', 'mustard', 'sesame', 'sulphites', 'lupin', 'molluscs']
OFF_TAG = {'gluten': 'en:gluten', 'crustaceans': 'en:crustaceans', 'eggs': 'en:eggs', 'fish': 'en:fish',
           'peanuts': 'en:peanuts', 'soybeans': 'en:soybeans', 'milk': 'en:milk', 'tree_nuts': 'en:nuts',
           'celery': 'en:celery', 'mustard': 'en:mustard', 'sesame': 'en:sesame-seeds',
           'sulphites': 'en:sulphur-dioxide-and-sulphites', 'lupin': 'en:lupin', 'molluscs': 'en:molluscs'}
TAG2KEY = {v: k for k, v in OFF_TAG.items()}

# What a user may type  ->  allergen keys.  Ambiguous words map to ALL plausible allergens
# (e.g. "nuts" -> tree nuts AND peanuts, "shellfish" -> crustaceans AND molluscs): a false SAFE is worse.
ALIASES = {
    'gluten': ['gluten'], 'wheat': ['gluten'], 'barley': ['gluten'], 'rye': ['gluten'], 'oats': ['gluten'],
    'oat': ['gluten'], 'spelt': ['gluten'], 'kamut': ['gluten'], 'cereals': ['gluten'], 'coeliac': ['gluten'],
    'celiac': ['gluten'], 'cereals containing gluten': ['gluten'],
    'crustaceans': ['crustaceans'], 'crustacean': ['crustaceans'], 'shrimp': ['crustaceans'],
    'prawn': ['crustaceans'], 'prawns': ['crustaceans'], 'crab': ['crustaceans'], 'lobster': ['crustaceans'],
    'shellfish': ['crustaceans', 'molluscs'], 'seafood': ['fish', 'crustaceans', 'molluscs'],
    'eggs': ['eggs'], 'egg': ['eggs'],
    'fish': ['fish'],
    'peanuts': ['peanuts'], 'peanut': ['peanuts'], 'groundnut': ['peanuts'], 'groundnuts': ['peanuts'],
    'soybeans': ['soybeans'], 'soybean': ['soybeans'], 'soy': ['soybeans'], 'soya': ['soybeans'],
    'soja': ['soybeans'],
    'milk': ['milk'], 'dairy': ['milk'], 'lactose': ['milk'], 'cows milk': ['milk'], 'casein': ['milk'],
    'whey': ['milk'],
    'tree_nuts': ['tree_nuts'], 'tree nuts': ['tree_nuts'], 'tree nut': ['tree_nuts'], 'treenuts': ['tree_nuts'],
    'treenut': ['tree_nuts'], 'nuts': ['tree_nuts', 'peanuts'], 'nut': ['tree_nuts', 'peanuts'],
    'almond': ['tree_nuts'], 'almonds': ['tree_nuts'], 'hazelnut': ['tree_nuts'], 'hazelnuts': ['tree_nuts'],
    'walnut': ['tree_nuts'], 'walnuts': ['tree_nuts'], 'cashew': ['tree_nuts'], 'cashews': ['tree_nuts'],
    'pecan': ['tree_nuts'], 'pistachio': ['tree_nuts'], 'pistachios': ['tree_nuts'],
    'brazil nut': ['tree_nuts'], 'macadamia': ['tree_nuts'],
    'celery': ['celery'], 'celeriac': ['celery'],
    'mustard': ['mustard'],
    'sesame': ['sesame'], 'sesame seeds': ['sesame'], 'sesame seed': ['sesame'], 'tahini': ['sesame'],
    'sulphites': ['sulphites'], 'sulphite': ['sulphites'], 'sulfites': ['sulphites'], 'sulfite': ['sulphites'],
    'sulphur dioxide': ['sulphites'], 'sulfur dioxide': ['sulphites'], 'so2': ['sulphites'],
    'lupin': ['lupin'], 'lupine': ['lupin'],
    'molluscs': ['molluscs'], 'mollusc': ['molluscs'], 'mollusks': ['molluscs'], 'mollusk': ['molluscs'],
    'squid': ['molluscs'], 'octopus': ['molluscs'], 'mussels': ['molluscs'], 'oysters': ['molluscs'],
    'clams': ['molluscs'], 'scallops': ['molluscs'],
}


# Single-food allergies beyond the EU 14. These are found BY NAME in the ingredient list
# (rule-based, using the OFF ingredient taxonomy: e.g. 'strawberry puree' and 'kiwifruit' count) - not by the model.
EXTRA_FOODS = ['strawberry', 'apple', 'kiwi', 'banana', 'peach', 'mango', 'pineapple', 'citrus', 'grape', 'cherry',
               'melon', 'avocado', 'coconut', 'tomato', 'carrot', 'chickpea', 'lentil', 'pea', 'corn', 'buckwheat',
               'cocoa']
FOOD_ALIASES = {
    'strawberries': 'strawberry', 'apples': 'apple', 'kiwifruit': 'kiwi', 'kiwi fruit': 'kiwi', 'bananas': 'banana',
    'peaches': 'peach', 'mangoes': 'mango', 'mangos': 'mango', 'pineapples': 'pineapple', 'citrus fruit': 'citrus',
    'citrus fruits': 'citrus', 'orange': 'citrus', 'oranges': 'citrus', 'lemon': 'citrus', 'lemons': 'citrus',
    'lime': 'citrus', 'limes': 'citrus', 'grapefruit': 'citrus', 'mandarin': 'citrus', 'tangerine': 'citrus',
    'clementine': 'citrus', 'grapes': 'grape', 'raisin': 'grape', 'raisins': 'grape', 'sultanas': 'grape',
    'cherries': 'cherry', 'melons': 'melon', 'watermelon': 'melon', 'cantaloupe': 'melon', 'avocados': 'avocado',
    'coconuts': 'coconut', 'tomatoes': 'tomato', 'carrots': 'carrot', 'chickpeas': 'chickpea', 'chick pea': 'chickpea',
    'garbanzo': 'chickpea', 'lentils': 'lentil', 'peas': 'pea', 'maize': 'corn', 'sweetcorn': 'corn',
    'chocolate': 'cocoa', 'cacao': 'cocoa',
}
ALLERGY_LABELS = {
    'gluten': 'Gluten (wheat, barley, rye, oats)', 'crustaceans': 'Crustaceans (shrimp, crab, lobster)', 'eggs': 'Eggs',
    'fish': 'Fish', 'peanuts': 'Peanuts', 'soybeans': 'Soy', 'milk': 'Milk / dairy',
    'tree_nuts': 'Tree nuts (almond, cashew, hazelnut, walnut, pistachio, ...)', 'celery': 'Celery', 'mustard': 'Mustard',
    'sesame': 'Sesame', 'sulphites': 'Sulphites', 'lupin': 'Lupin', 'molluscs': 'Molluscs (squid, mussels, oysters, ...)',
    'strawberry': 'Strawberry', 'apple': 'Apple', 'kiwi': 'Kiwi', 'banana': 'Banana', 'peach': 'Peach', 'mango': 'Mango',
    'pineapple': 'Pineapple', 'citrus': 'Citrus (orange, lemon, lime, grapefruit, mandarin)', 'grape': 'Grape / raisins',
    'cherry': 'Cherry', 'melon': 'Melon / watermelon', 'avocado': 'Avocado', 'coconut': 'Coconut', 'tomato': 'Tomato',
    'carrot': 'Carrot', 'chickpea': 'Chickpea (incl. hummus, falafel)', 'lentil': 'Lentil', 'pea': 'Pea', 'corn': 'Corn / maize',
    'buckwheat': 'Buckwheat', 'cocoa': 'Cocoa / chocolate',
}
FLAVOUR_WORDS = {'flavour', 'flavor', 'flavours', 'flavors', 'flavoured', 'flavored', 'flavouring', 'flavoring',
                 'flavourings', 'flavorings', 'aroma', 'aromas', 'essence', 'scented'}


def allergy_options():
    """Every allergy for ONE searchable drop-down at sign-up: [{'key', 'label', 'group', 'synonyms'}].

    The 14 EU allergens come first, then single foods. 'synonyms' are the other words a user may type
    ('dairy' -> Milk, 'shrimp' -> Crustaceans, 'strawberries' -> Strawberry), used by search_allergies().
    """
    syn = {}
    for alias, keys in ALIASES.items():
        for k in keys:
            syn.setdefault(k, set()).add(alias)
    for alias, k in FOOD_ALIASES.items():
        syn.setdefault(k, set()).add(alias)
    opts = []
    for k in ALLERGENS + EXTRA_FOODS:
        words = sorted(syn.get(k, set()) - {k, k.replace('_', ' ')})
        opts.append({'key': k, 'label': ALLERGY_LABELS[k], 'synonyms': words,
                     'group': 'Main allergens (EU 14)' if k in ALLERGENS else 'Other foods'})
    return opts


def search_allergies(query, limit=10):
    """Type-ahead search for the sign-up drop-down. Returns matching options, best first.

    An empty result means the allergy is not on the list: offer "add as other allergy" and pass the typed text
    to menu_status(other_allergies=...), which looks for it by name in each item's ingredients.
    """
    q = re.sub(r'\s+', ' ', unaccent(str(query).lower()).strip())
    if not q:
        return allergy_options()[:limit]
    scored = []
    for i, opt in enumerate(allergy_options()):
        words = [opt['key'].replace('_', ' '), opt['label'].lower()] + opt['synonyms']
        best = max((3 if w == q else 2 if w.startswith(q) else 1 if q in w else 0) for w in words)
        if best:
            scored.append((-best, i, opt))
    return [opt for _, _, opt in sorted(scored)[:limit]]

# ----------------------------------------------------------------------------- text cleaning
def unaccent(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))


def normalize_text(s):
    """Lower-case, decode HTML entities, strip accents and OFF's allergen markers (_milk_, *organic)."""
    s = html.unescape(str(s))
    s = unaccent(s.lower())
    s = s.replace('_', ' ').replace('*', ' ')
    return re.sub(r'\s+', ' ', s).strip()


TOKEN_RE = re.compile(r'[a-z0-9]+')
SEGMENT_RE = re.compile(r'[,;:()\[\]{}.|/\n]+')
SEGMENT_TEXT_RE = re.compile(r'[^,;:()\[\]{}.|/\n]+')        # the pieces between those separators
# 'flour' on its own is taken as wheat flour only after words like these ('organic white flour'); in 'masa flour' or
# 'jowar flour' the first word names the grain, and that word's own allergens apply instead
GENERIC_FLOUR_WORDS = {'organic', 'white', 'plain', 'enriched', 'unbleached', 'bleached', 'all', 'purpose', 'self',
                       'raising', 'rising', 'strong', 'bread', 'cake', 'pastry', 'baking', 'fortified', 'refined', 'fine',
                       'sifted', 'brown', 'wholemeal', 'whole', 'meal', 'grain', 'wholegrain', 'stoneground', 'stone',
                       'ground', 'malted', 'soft', 'hard', 'premium', 'superfine', 'extra', 'and', 'of', 'with'}
SUB_LIST_RE = re.compile(r'[ ]*(?:\([ ]*[\d., ]*%?[ ]*\)[ ]*)?[(\[:]([^)\].;]*)')   # '(water, soybeans' / ': wheat flour'


def tokens(s):
    return TOKEN_RE.findall(s)


# ----------------------------------------------------------------------------- "may contain" splitting
TRACE_TRIGGERS = [
    # 'may contain one or more of the following: canola, soybean oil' is an ingredient choice, not a trace
    r'may (?:also )?contain(?!\s*(?:one or more|one of|any of|any combination|either|less than|up to|\d))', r'may include', r'might contain', r'can contain', r'could contain',
    r'may be present', r'may have (?:come into contact|traces)', r'contains? traces?', r'traces? of',
    r'traces?\s*:', r'possible traces', r'trace amounts',
    r'(?:produced|made|manufactured|processed|packed|packaged|prepared|baked) (?:in|on|at) (?:a|an|the same|shared)',
    r'in a (?:facility|factory|plant|kitchen|bakery|environment)', r'on (?:shared|the same) (?:equipment|line)',
    r'shared (?:equipment|facility|line)', r'same (?:equipment|production|line|facility|factory|premises)',
    r'cross[ -]?contact', r'cross[ -]?contamination', r'also (?:handles|processes|uses|produces)',
    r'(?:that|which) (?:handles|processes)',
    r'not suitable for (?:those|people|persons|consumers|anyone|customers) with',
    r'can ?not (?:be )?guarantee', r"can't guarantee", r'not guaranteed',
]
TRACE_RE = re.compile(r'\b(?:' + '|'.join(TRACE_TRIGGERS) + r')')
SENT_SPLIT_RE = re.compile(r'(?<!\d)[.!](?!\d)|\n|\|')
# "allergy advice: for allergens see ingredients in bold" boilerplate names allergens without containing them
# The match stops right after 'bold' etc. and never crosses a 'contains' / 'may' statement, so a following
# 'may contain nuts' (or a real 'contains: milk') is kept.
BOILERPLATE_RE = re.compile(
    r'(?:allerg(?:y|en|ens|enic) (?:advice|information|info)|for allergens)'
    r'(?:(?!\b(?:contains?|may)\b)[^.])*?'
    r'\b(?:bold|capitals|caps|underlined|highlighted|uppercase|upper case)\b(?:\s+(?:type|font|letters|text|print))?')
# "gluten-free", "dairy free", "free from nuts" ...
NEGATION_RE = re.compile(r'\b[a-z]+ ?- ?free\b|\b[a-z]+ free\b|\bfree (?:from|of) [a-z ,]+?(?=[.;()]|$)')


def _paren_depth(s):
    return s.count('(') + s.count('[') - s.count(')') - s.count(']')


def split_contains_traces(text_norm):
    """Split a normalised ingredient text into (contains_part, may_contain_part).

    A statement starts at a trigger ('may contain', 'traces of', 'made in a factory that ...') and runs to the end of
    the sentence - or, if the trigger is inside brackets ('olives (may contain pits), feta ...'), to the closing bracket.
    """
    text_norm = BOILERPLATE_RE.sub(' ', text_norm)
    contains, traces = [], []
    carry = 0                                            # bracket depth carried over from earlier sentences
    for sent in SENT_SPLIT_RE.split(text_norm):
        rest, base = sent, carry
        while rest:
            m = TRACE_RE.search(rest)
            if not m:
                contains.append(rest)
                break
            start = m.start()
            depth = base + _paren_depth(rest[:start])
            end = None
            if depth > 0:                                # inside brackets: stop at the matching closing bracket
                d = depth
                for i in range(start, len(rest)):
                    d += rest[i] in '(['
                    d -= rest[i] in ')]'
                    if d < depth:
                        end = i
                        break
            contains.append(rest[:start])
            traces.append(rest[start:end] if end is not None else rest[start:])
            rest, base = (rest[end:], depth) if end is not None else ('', base)
        carry = max(0, min(3, carry + _paren_depth(sent)))
    c = ' . '.join(x.strip() for x in contains if x.strip())
    t = ' . '.join(x.strip() for x in traces if x.strip())
    return c, t


def drop_negations(text_norm):
    return NEGATION_RE.sub(' ', text_norm)


# ----------------------------------------------------------------------------- lexicon matching
class Matcher:
    """Greedy longest-match lookup of lexicon phrases ('cocoa butter' wins over 'butter').

    fixer    : an optional TypoFixer; prepare() then reads 'mlk' as 'milk' before matching.
    defaults : {phrase: allergens it has WITHOUT the usual-recipe assumption} for menu words whose allergens are
               the usual recipe ('bread' -> gluten, 'mayo' -> eggs, 'soy sauce' -> soy + gluten). When such a phrase
               is followed by its own ingredient list - 'soy sauce (water, soybeans, salt)', 'cake (82%): wheat
               flour, ...' - the listed sub-ingredients are trusted instead of the assumption, but what OFF itself
               gives the word stays ('soy sauce (wheat)' is still soy). Right after
               another phrase it is read together with that phrase's last word if the pair is known: in 'jasmine rice
               flour' the flour is 'rice flour', not wheat flour. Plain 'flour' only counts as wheat after generic words
               ('organic white flour'), not after a grain name we do not know ('masa flour', 'jowar flour').
    Use make_matcher(bundle) to get the right Matcher for a saved model file.
    """

    def __init__(self, lexicon, max_len=8, fixer=None, defaults=()):
        self.lex = {tuple(k.split()): set(v) for k, v in lexicon.items() if 0 < len(k.split()) <= max_len}
        self.max_len = max(len(k) for k in self.lex)
        self.fixer = fixer
        self.defaults = dict(defaults) if isinstance(defaults, dict) else dict.fromkeys(defaults, ())

    def _has_sub_list(self, text, pos):
        """Does a list of the item's own ingredients start at text[pos]? '( ... )', '[ ... ]' or ': ...', possibly
        after a percentage ('cake (82%): wheat flour, ...'), holding at least one known ingredient word."""
        m = SUB_LIST_RE.match(text, pos)
        return bool(m) and any((t,) in self.lex for t in tokens(m.group(1)))

    def find(self, text_norm):
        out = []
        for seg in SEGMENT_TEXT_RE.finditer(text_norm):  # a phrase never crosses a comma / bracket ('soy, milk')
            toks, hits, ends, i = tokens(seg.group()), [], [], 0
            while i < len(toks):
                for L in range(min(self.max_len, len(toks) - i), 0, -1):
                    v = self.lex.get(tuple(toks[i:i + L]))
                    if v is not None:
                        p = ' '.join(toks[i:i + L])
                        if p in self.defaults and ends and ends[-1] == i:   # 'jasmine rice' + 'flour': the
                            v = self.lex.get((toks[i - 1],) + tuple(toks[i:i + L]), v)   # flour is 'rice flour'
                        if p in ('flour', 'flours') and p in self.defaults and \
                                any(t not in GENERIC_FLOUR_WORDS for t in toks[:i]):  # 'masa flour', 'jowar flour'
                            v = set()
                        hits.append((p, v)); ends.append(i + L)
                        i += L
                        break
                else:
                    i += 1
            last = max((h for h, (p, _) in enumerate(hits) if p in self.defaults), default=None)
            if last is not None and not any(v for _, v in hits[last + 1:]) and self._has_sub_list(text_norm, seg.end()):
                hits[last] = (hits[last][0], set(self.defaults[hits[last][0]]))   # the sub-ingredients decide
            out += hits
        return out

    def allergens(self, text_norm):
        found = set()
        for _, v in self.find(text_norm):
            found |= v
        return found


# ----------------------------------------------------------------------------- spelling mistakes
def _deletes(word, n):
    """The word plus every string made by deleting up to n of its letters."""
    out, frontier = {word}, {word}
    for _ in range(n):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w))}
        out |= frontier
    return out


def edit_distance(a, b):
    """Damerau-Levenshtein distance (optimal string alignment): a missing, extra or wrong letter, or two
    neighbouring letters swapped, each count as 1 edit."""
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def typo_vocab(lexicon, food_lexicon=None):
    """Every word of the word lists -> True if the word ON ITS OWN names an allergen or food ('milk', 'sesame',
    'strawberry'), else False ('skimmed', 'powder'). Words in the lists are never 'fixed'; True words are what a
    misspelled word can be read as."""
    vocab = {}
    for lex in (lexicon, food_lexicon or {}):
        for p, v in lex.items():
            toks = p.split()
            for t in toks:
                vocab.setdefault(t, False)
            if len(toks) == 1 and v:
                vocab[toks[0]] = True
    return vocab


class TypoFixer:
    """Reads simple spelling mistakes in allergen and food words: 'mlk' -> 'milk', 'wheet' -> 'wheat',
    'seseme' -> 'sesame', 'hazlenuts' -> 'hazelnuts', 'strawbery' -> 'strawberry'.

    A typed word is read as an allergen / food word only if ALL of these hold:
      * the typed word is not a known word: not in the word lists, and not in `keep` (other words of the OFF
        taxonomies, and spellings used in many products - 'mylk', 'bisulphate', 'breader' are not typos);
      * it has 3+ letters and no digits;
      * the closest known word (same first letter, exactly 1 edit: a letter missing, extra or wrong, or two
        neighbouring letters swapped) names an allergen or food. All known words compete and the one used in the
        most products wins, so 'syup' is read as 'syrup' (left alone), not as the fish 'scup';
      * that word is common in real ingredient lists (in `min_count`+ products), so rare words such as 'scup' or
        'ling' never attract typos. A 3-letter word only counts for milk, eggs and fish ('mlk', 'egs');
      * the typed word is not an everyday English word: its frequency in general English (Zipf scale, 0-8, from
        the `wordfreq` package; stored in the model file) is more than `max_gap` below the allergen word's.
        So 'mild' (4.1) stays 'mild', but 'mlk' (2.9, vs 4.7 for 'milk') is read as 'milk'.
    counts: {word: number of products using it} from the modelling sample (None = no count rules, for probing).
    """
    SHORT_TARGETS = {'milk', 'eggs', 'fish'}

    def __init__(self, vocab, zipf, max_gap=1.5, keep=(), counts=None, min_count=100):
        self.vocab, self.zipf, self.max_gap, self.keep = vocab, zipf, max_gap, set(keep)
        self.counts, self.min_count = counts, min_count
        self.index = collections.defaultdict(list)            # 'mlk' -> ['milk'] (shared deletions, SymSpell idea)
        for w in vocab:
            if len(w) >= 4 and w.isalpha():
                for d in _deletes(w, 1):
                    self.index[d].append(w)
        self.cache = {}

    def _neighbours(self, tok):
        """Known words exactly 1 edit from tok, with the same first letter."""
        n = len(tok)
        if n < 3 or not tok.isalpha() or tok in self.vocab or tok in self.keep:
            return []
        out = set()
        for d in _deletes(tok, 1):
            for w in self.index.get(d, ()):
                if w[0] == tok[0] and (n > 3 or w in self.SHORT_TARGETS) and w not in out and edit_distance(tok, w) == 1:
                    out.add(w)
        return sorted(out)

    def near_allergen_word(self, tok):
        """Is any allergen / food word 1 edit away? (used while building the fixer)"""
        return any(self.vocab[w] for w in self._neighbours(tok))

    def candidate(self, tok):
        """The allergen / food word a typed word is read as, or None (ignores the everyday-word check)."""
        near = self._neighbours(tok)
        if not near:
            return None
        count = (lambda w: self.counts.get(w, 0)) if self.counts is not None else (lambda w: 0)
        best = min(near, key=lambda w: (-count(w), -self.zipf.get(w, 0.0), w))
        if not self.vocab[best] or (self.counts is not None and count(best) < self.min_count):
            return None
        return best

    def fix_word(self, tok):
        if tok not in self.cache:
            w = self.candidate(tok)
            z = self.zipf.get(tok, 0.0)
            if w is not None and z > 0 and z >= self.zipf.get(w, 0.0) - self.max_gap:
                w = None                                       # an everyday English word: leave it alone
            self.cache[tok] = w
        return self.cache[tok]

    def fix(self, text_norm):
        """Normalised text -> (text with the spelling fixed, {typed word: word it was read as})."""
        fixes = {}

        def sub(m):
            w = self.fix_word(m.group())
            if w is None:
                return m.group()
            fixes[m.group()] = w
            return w
        return TOKEN_RE.sub(sub, text_norm), fixes


_MATCHERS = {}


def make_matcher(bundle):
    """The Matcher for a loaded model file, with its spelling fixer (built once per bundle, then reused)."""
    key = (id(bundle['lexicon']), id(bundle.get('typo_zipf')), id(bundle.get('food_lexicon')))
    hit = _MATCHERS.get(key)
    if hit is None or hit[0] is not bundle['lexicon']:
        fixer = None
        if bundle.get('typo_zipf') is not None:
            fixer = TypoFixer(typo_vocab(bundle['lexicon'], bundle.get('food_lexicon')), bundle['typo_zipf'],
                              bundle.get('typo_max_gap', 1.5), bundle.get('typo_keep', ()), bundle.get('typo_counts'),
                              bundle.get('typo_min_count', 100))
        hit = (bundle['lexicon'], Matcher(bundle['lexicon'], fixer=fixer, defaults=bundle.get('recipe_defaults', ())))
        _MATCHERS[key] = hit
    return hit[1]


def fix_spelling(text_norm, matcher):
    return matcher.fixer.fix(text_norm) if matcher is not None and matcher.fixer is not None else (text_norm, {})


def prepare(texts, matcher):
    """Raw ingredient texts -> DataFrame with the model input text and lexicon hits.

    The matcher's spelling fixer (if any) runs first, so 'mlk' reaches the model and the lexicon as 'milk'.
    columns: text (cleaned 'contains' part, the model input), traces (cleaned 'may contain' part),
             lex_<allergen> (0/1 lexicon hit in the contains part), lext_<allergen> (0/1 hit in may-contain part)
    """
    rows = []
    for t in texts:
        c, tr = split_contains_traces(fix_spelling(normalize_text(t), matcher)[0])
        hc, ht = matcher.allergens(drop_negations(c)), matcher.allergens(drop_negations(tr))
        rows.append([c, tr] + [int(a in hc) for a in ALLERGENS] + [int(a in ht) for a in ALLERGENS])
    cols = ['text', 'traces'] + [f'lex_{a}' for a in ALLERGENS] + [f'lext_{a}' for a in ALLERGENS]
    return pd.DataFrame(rows, columns=cols)


LEX_COLS = [f'lex_{a}' for a in ALLERGENS]
LEXT_COLS = [f'lext_{a}' for a in ALLERGENS]


def model_scores(model, X):
    """(n, 14) score matrix from any of the fitted classifiers (probabilities or decision values)."""
    if hasattr(model, 'predict_proba'):
        p = model.predict_proba(X)
        if isinstance(p, list):                       # e.g. RandomForest multi-output
            p = np.column_stack([pi[:, 1] if pi.shape[1] > 1 else np.zeros(len(pi)) for pi in p])
        return p
    return model.decision_function(X)


def detect_foods(ingredients, food_lexicon, matcher=None):
    """Extra single foods (strawberry, apple, ...) named in an ingredient text -> (contains, may_contain, evidence).

    'may contain' = named in a "may contain / traces of" statement, or only as a flavouring ("strawberry flavour"),
    which may or may not contain the real food. matcher: its spelling fixer is used ('strawbery' -> 'strawberry').
    """
    if not food_lexicon:
        return [], [], {}
    max_len = max(len(k.split()) for k in food_lexicon)
    c, t = split_contains_traces(fix_spelling(normalize_text(ingredients), matcher)[0])
    contains, may, evidence = set(), set(), {}
    for part, is_trace in ((c, False), (t, True)):
        for segment in SEGMENT_RE.split(drop_negations(part)):
            toks = tokens(segment)
            for i in range(len(toks)):
                for L in range(1, min(max_len, len(toks) - i) + 1):
                    foods = food_lexicon.get(' '.join(toks[i:i + L]))
                    if not foods:
                        continue
                    flavour = any(w in FLAVOUR_WORDS for w in toks[i:i + L + 1])
                    for f in foods:
                        (may if is_trace or flavour else contains).add(f)
                        evidence.setdefault(f, set()).add(' '.join(toks[i:i + L]))
    order = EXTRA_FOODS.index
    return (sorted(contains, key=order), sorted(may - contains, key=order),
            {f: sorted(v) for f, v in evidence.items()})


def _singulars(word):
    """'kiwis' -> ['kiwis', 'kiwi'], 'cherries' -> ['cherries', 'cherrie', 'cherry'], 'peaches' -> [..., 'peach']."""
    out = [word, word.replace(' ', '_')]
    if word.endswith('ies'):
        out.append(word[:-3] + 'y')
    if word.endswith('es'):
        out.append(word[:-2])
    if word.endswith('s') and not word.endswith('ss'):
        out.append(word[:-1])
    return out


def parse_allergies(allergies):
    """User allergies (str or list, aliases allowed) -> sorted list of allergen keys. Unknown names raise."""
    if isinstance(allergies, str):
        allergies = re.split(r'[,;/]| and ', allergies)
    keys, unknown = set(), []
    for a in allergies:
        k = re.sub(r"[^a-z0-9 ]", '', unaccent(str(a).lower().replace("'", ''))).strip()
        k = re.sub(r'\s+', ' ', k)
        if not k:
            continue
        if k in ALIASES:
            keys.update(ALIASES[k])
        elif k.endswith('s') and k[:-1] in ALIASES:
            keys.update(ALIASES[k[:-1]])
        elif any(f in EXTRA_FOODS or f in FOOD_ALIASES for f in _singulars(k)):      # 'kiwis', 'lychee' ...
            f = next(f for f in _singulars(k) if f in EXTRA_FOODS or f in FOOD_ALIASES)
            keys.add(FOOD_ALIASES.get(f, f))
        else:
            unknown.append(a)
    if unknown:   # never silently ignore an allergy
        raise ValueError(f'Unknown allergy name(s): {unknown}. Use one of: {sorted(ALIASES) + EXTRA_FOODS}')
    order = ALLERGENS + EXTRA_FOODS
    return sorted(keys, key=order.index)


def _detect(ingredients, bundle, matcher=None):
    """Model + lexicon safety net on one ingredient text -> (contains, may_contain, evidence, spelling fixes)."""
    matcher = matcher or make_matcher(bundle)
    fixes = fix_spelling(normalize_text(ingredients), matcher)[1]
    X = prepare([ingredients], matcher)
    scores = model_scores(bundle['model'], X)[0]
    thr = np.array([bundle['thresholds'][a] for a in ALLERGENS])
    model_hit = scores >= thr
    lex_hit = X[LEX_COLS].values[0].astype(bool)
    contains = model_hit | lex_hit if bundle.get('lexicon_safety_net', True) else model_hit
    may = X[LEXT_COLS].values[0].astype(bool) & ~contains
    detected = [a for a, c in zip(ALLERGENS, contains) if c]
    may_contain = [a for a, m in zip(ALLERGENS, may) if m]
    evidence = {a: sorted({ph for ph, v in matcher.find(drop_negations(X.text[0])) if a in v})
                for a in detected}
    for a, sc, t in zip(ALLERGENS, scores, thr):
        if a in detected and not evidence[a]:
            evidence[a] = [f'model score {sc:.2f} >= threshold {t:.2f}']
    return detected, may_contain, _mark_fixes(evidence, fixes), fixes


def _mark_fixes(evidence, fixes):
    """'skimmed milk powder' -> "skimmed milk powder (written 'skimed mlk powder')" when the words were misspelled."""
    if not fixes:
        return evidence
    typed = {}
    for t, w in fixes.items():
        typed.setdefault(w, []).append(t)
    out = {}
    for a, phrases in evidence.items():
        out[a] = []
        for ph in phrases:
            toks = ph.split()
            if any(t in typed for t in toks):
                ph = f"{ph} (written '{' '.join('/'.join(typed[t]) if t in typed else t for t in toks)}')"
            out[a].append(ph)
    return out


def check_food(ingredients, allergies, strict_traces=True, bundle=None, matcher=None):
    """Is this food SAFE for a user with these allergies?

    ingredients   : ingredient list as printed on the menu / label (English)
    allergies     : e.g. ['dairy', 'egg'] or "tree nut, sesame"  (aliases accepted)
    strict_traces : True (default) -> "may contain / traces of" allergens also make the food NOT SAFE.
                    Set False to block only allergens the food actually contains.
    bundle        : the dict saved with joblib (model, thresholds, lexicon ...)
    Returns a dict with verdict, conflicts, may_contain, detected (EU allergens), foods_detected /
    foods_may_contain (extra single foods such as strawberry), evidence and spelling ({'mlk': 'milk'}: misspelled
    words that were read as allergen / food words).
    """
    user = parse_allergies(allergies)
    matcher = matcher or make_matcher(bundle)
    if not str(ingredients).strip():
        return {'verdict': 'NOT SAFE', 'conflicts': [], 'may_contain': [], 'detected': [], 'foods_detected': [],
                'foods_may_contain': [], 'user_allergens': user, 'spelling': {},
                'note': 'No ingredient list - cannot verify, so treated as NOT SAFE.'}
    detected, may_contain, evidence, fixes = _detect(ingredients, bundle, matcher)
    foods, foods_may, foods_evidence = detect_foods(ingredients, bundle.get('food_lexicon'), matcher)
    foods_evidence = _mark_fixes(foods_evidence, fixes)
    found, found_may = set(detected) | set(foods), set(may_contain) | set(foods_may)
    blocking = found | (found_may if strict_traces else set())
    conflicts = [a for a in user if a in blocking]
    out = {'verdict': 'NOT SAFE' if conflicts else 'SAFE', 'conflicts': conflicts, 'may_contain': may_contain,
           'detected': detected, 'foods_detected': foods, 'foods_may_contain': foods_may, 'user_allergens': user,
           'evidence': {**evidence, **foods_evidence}, 'spelling': fixes}
    warn = [a for a in user if a in found_may and not strict_traces]
    if warn:
        out['note'] = f'May contain traces of {", ".join(warn)} - not blocked because strict_traces=False.'
    return out


# ----------------------------------------------------------------------------- app flow helpers
def analyse_item(ingredients, bundle, matcher=None, staff_contains=None, staff_may_contain=None):
    """Run ONCE when staff add or edit a menu item, and SAVE the returned dict with the item.

    ingredients       : the item's ingredient list (English)
    staff_contains    : allergens the staff declared, e.g. ['milk', 'gluten']  (optional, aliases allowed)
    staff_may_contain : "may contain" allergens the staff declared (optional)

    The saved allergens are the UNION of what the model found (EU 14), the extra single foods named in the
    ingredients (strawberry, apple, ... - see EXTRA_FOODS) and what the staff declared (safety first).
    Where model and staff disagree, 'needs_review' is True: a manager should check the item, and allergic
    users cannot order it until the review is done (see menu_status).  After checking, the manager can
    edit 'contains' / 'may_contain' in the saved record and set 'needs_review' to False.
    'spelling' lists misspelled words that were read as allergen / food words ({'mlk': 'milk'}): show them to the
    staff member ("did you mean milk?") so the saved ingredient list can be corrected.
    """
    text = str(ingredients or '').strip()
    matcher = matcher or make_matcher(bundle)
    staff_c = set(parse_allergies(staff_contains)) if staff_contains is not None else None
    staff_m = set(parse_allergies(staff_may_contain)) if staff_may_contain is not None else None
    model_c, model_m, evidence, fixes = _detect(text, bundle, matcher) if text else ([], [], {}, {})
    foods_c, foods_m, foods_ev = detect_foods(text, bundle.get('food_lexicon'), matcher) if text else ([], [], {})
    evidence = {**evidence, **_mark_fixes(foods_ev, fixes)}
    contains = set(model_c) | set(foods_c) | (staff_c or set())
    may = (set(model_m) | set(foods_m) | (staff_m or set())) - contains
    issues = []
    if not text:
        issues.append('No ingredient list.')
    if staff_c is not None:
        for a in model_c:
            if a not in staff_c:
                issues.append(f'Model found {a} ({", ".join(evidence.get(a, []))}) but staff did not declare it.')
        for a in [k for k in ALLERGENS + EXTRA_FOODS if k in staff_c - set(model_c) - set(foods_c) - set(foods_m)]:
            issues.append(f'Staff declared {a} but it is not in the ingredient list - is the list complete?')
    if staff_m is not None:
        for a in model_m:
            if a not in staff_m and a not in contains:
                issues.append(f'The ingredient text says it may contain {a}, but staff did not declare it.')
    order = (ALLERGENS + EXTRA_FOODS).index
    return {'ingredients': text, 'has_ingredients': bool(text),
            'contains': sorted(contains, key=order), 'may_contain': sorted(may, key=order),
            'model_contains': model_c, 'model_may_contain': model_m, 'foods_contains': foods_c,
            'foods_may_contain': foods_m, 'evidence': evidence, 'spelling': fixes,
            'staff_contains': sorted(staff_c, key=order) if staff_c is not None else None,
            'staff_may_contain': sorted(staff_m, key=order) if staff_m is not None else None,
            'issues': issues, 'needs_review': bool(issues), 'model_version': bundle.get('created')}


def menu_status(item, user_allergies, block_may_contain=True, other_allergies=()):
    """Run when a user opens the menu: compare one SAVED item (from analyse_item) with the user's allergies.

    user_allergies    : the allergies the user ticked at sign-up, e.g. ['milk', 'sesame', 'strawberry']
                        (keys from allergy_options(); aliases accepted)
    block_may_contain : the user's "also block 'may contain' foods" setting (default True)
    other_allergies   : free-text allergies not in allergy_options() (e.g. ['lychee']); searched for by name in the
                        ingredient text. A typed food that IS supported (e.g. 'strawberries') is treated as that food.
    Returns {'colour': 'red' | 'orange' | 'grey' | 'safe', 'can_order': bool, 'reason': str, ...}
    """
    user = parse_allergies(user_allergies)
    others = []
    for o in (str(x).strip() for x in other_allergies):
        if not o:
            continue
        try:                                     # typed a food we support ("strawberries")? treat it as that food
            user = sorted(set(user) | set(parse_allergies([o])), key=(ALLERGENS + EXTRA_FOODS).index)
        except ValueError:
            others.append(o)
    out = {'contains': [], 'may_contain': [], 'note': ''}
    if not user and not others:
        return {**out, 'colour': 'safe', 'can_order': True, 'reason': ''}
    item = item or {}
    text = normalize_text(item.get('ingredients', ''))
    def mentioned(word):                         # 'lychee' also matches 'lychees', 'berry' also 'berries', and a
        forms = set()                            # typed plural ('lychees') also matches the singular
        for w in _singulars(normalize_text(word)):
            if '_' in w:
                continue
            forms |= {re.escape(w) + r'(?:e?s)?'} | ({re.escape(w[:-1]) + 'ies'} if w.endswith('y') else set())
        return re.search(r'\b(?:' + '|'.join(sorted(forms, key=len, reverse=True)) + r')\b', text)
    found_others = [o for o in others if text and mentioned(o)]
    contains = [a for a in user if a in item.get('contains', [])] + found_others
    may = [a for a in user if a in item.get('may_contain', [])]
    out.update(contains=contains, may_contain=may)
    unchecked = [o for o in others if o not in found_others]
    if unchecked:
        out['note'] = f'Could not check {", ".join(unchecked)} automatically - please ask the staff.'
    names = lambda keys: ', '.join(k.replace('_', ' ') for k in keys)
    if contains:                                   # a known allergen always wins
        return {**out, 'colour': 'red', 'can_order': False, 'reason': f'Contains: {names(contains)}'}
    if not item.get('has_ingredients'):
        return {**out, 'colour': 'grey', 'can_order': False,
                'reason': 'No ingredient information - this item cannot be checked.'}
    if may:
        return {**out, 'colour': 'orange', 'can_order': not block_may_contain, 'reason': f'May contain: {names(may)}'}
    if item.get('needs_review'):
        return {**out, 'colour': 'grey', 'can_order': False,
                'reason': 'Allergen information is waiting for a staff review.'}
    return {**out, 'colour': 'safe', 'can_order': True, 'reason': ''}
