# Allergen checker

**Is this food safe for my allergies?** This project reads an English ingredient list and answers **SAFE** or
**NOT SAFE** for a person's allergies, with the reason (the words that triggered each allergen).

![The Streamlit app: allergies milk and sesame, a sandwich typed with spelling mistakes, verdict NOT SAFE](docs/streamlit_app.png)

* **Machine learning:** one **logistic regression** model on **TF-IDF** word and character n-grams plus 14 word-list
  flags, trained on **200,000 Open Food Facts products**. It detects the **14 EU allergens** (gluten, crustaceans,
  eggs, fish, peanuts, soybeans, milk, tree nuts, celery, mustard, sesame, sulphites, lupin, molluscs).
* **A word list (lexicon)** from the Open Food Facts taxonomies, plus Gulf/Levant foods (labneh, zaatar, karak,
  rubyan …) and about 200 everyday menu words with their usual recipe ("bread" → gluten, "mayo" → eggs). It is a model
  input **and** a safety net: an allergen is flagged if the model **or** the word list finds it.
* **A spelling fixer** ("mlk" → milk, "seseme" → sesame), **"may contain" kept separate** (strict mode blocks it too,
  and is the default), and **21 single foods** found by name (strawberry, apple, kiwi …).
* **Two ways to use it:** a **Streamlit web app** and a **FastAPI backend API**.

| result (fresh hold-out: 103,717 products never used for training or tuning) | accuracy | allergens caught (recall) |
|---|---|---|
| always SAFE (baseline) | 89.8% | 0% |
| word list alone (baseline) | 99.1% | 97.8% |
| **final system, normal mode** | **99.0%** | **98.1%** |
| **final system, strict mode** (also blocks "may contain"; the default) | 98.6% | **99.15%** |
| 1,364 brand-new products (added to Open Food Facts after the snapshot), strict mode | 98.5% | **99.5%** |

---

## Contents
1. [Quick start](#1-quick-start)
2. [Project structure](#2-project-structure)
3. [How it works](#3-how-it-works)
4. [Why logistic regression? Model selection and alternatives](#4-why-logistic-regression-model-selection-and-alternatives)
5. [Evaluation](#5-evaluation)
6. [The backend API](#6-the-backend-api)
7. [The web app](#7-the-web-app)
8. [Testing](#8-testing)
9. [Data](#9-data)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [How the project follows the course](#11-how-the-project-follows-the-course)

---

## 1. Quick start
You need **Python 3.10–3.13** and Git.

```bash
git clone https://github.com/lllll2006/Mahcine-Learning-lab-project.git
```

```bash
cd Mahcine-Learning-lab-project
```

Create a virtual environment and install the packages (Week 9 Day 4 of the course):

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

(on Windows PowerShell: `.venv\Scripts\activate`)

```bash
pip install -r requirements.txt
```

Run the tests (188 checks, about 10 seconds):

```bash
pytest tests/
```

Start the **web app**, then open http://localhost:8501:

```bash
streamlit run streamlit_app.py
```

Start the **backend API**, then open http://127.0.0.1:8000/docs to try it in the browser:

```bash
uvicorn api:app --reload
```

**Re-train the model (optional).** Open `allergen_classifier.ipynb` in Jupyter or Google Colab and run all cells
(about 25 minutes on a 4-core CPU, no GPU needed). It uses the data snapshot in `data/`, writes
`allergen_checker.py` and saves `allergen_model.joblib`. The notebook also needs `matplotlib`, `seaborn`,
`lightgbm` and `wordfreq` (`pip install matplotlib seaborn lightgbm wordfreq`; all but `wordfreq` come with Colab).

> The model file was saved with **scikit-learn 1.6.1**, so `requirements.txt` pins that version. The notebook's
> outputs come from a re-run on Python 3.13; it reproduced a model with exactly the same predictions as the
> committed `allergen_model.joblib`.

---

## 2. Project structure
```text
├── allergen_classifier.ipynb   the full notebook: data → cleaning → EDA → split → baselines → features →
│                               model comparison → thresholds → test → error analysis → saving the model
├── allergen_checker.py         shared code (written by the notebook): text cleaning, word list, spelling fixer,
│                               "may contain" splitter, check_food(), analyse_item(), menu_status()
├── allergen_model.joblib       the trained model + thresholds + word list (19 MB)
├── api.py                      backend API (FastAPI)
├── streamlit_app.py            web app (Streamlit)
├── requirements.txt            packages to install
├── data/
│   ├── off_en_products_2026-10-07.csv.xz      Open Food Facts snapshot behind every number (ODbL)
│   ├── off_new_products_2026-10-19.csv.gz     1,364 products added after the snapshot
│   └── off_new_products_2026-10-19_results.json
├── docs/streamlit_app.png      the screenshot above
└── tests/
    ├── test_allergen_checker.py   177 behaviour tests (+ 4 known limits marked xfail)
    ├── test_api.py                11 API tests
    ├── evaluate_new_products.py   scores the 1,364 brand-new products
    └── leakage_audit.py           checks for shared and near-duplicate products between train and test
```

**Why is the shared code in its own file?** The notebook (training), the app and the API must clean text in exactly
the same way, or the model would see different text in use than in training (*training/serving skew*). The notebook
writes `allergen_checker.py` with a `%%writefile` cell, and everything imports it. If you change
`allergen_checker.py`, make the same change in that cell.

---

## 3. How it works
```text
 ingredient list ──► 1. clean + fix spelling ──► 2. split "contains" / "may contain"
                                                        │
                       ┌────────────────────────────────┴───────────────┐
                       ▼                                                ▼
          3. word list: 14 flags                          4. TF-IDF words (1–2) + characters (3–5)
                       │                                                │
                       └──────────────► 5. logistic regression ◄────────┘
                                          (14 probabilities, one per allergen,
                                           each with its own tuned threshold)
                                                        │
                       6. safety net: found = model says yes OR word list says yes
                                                        │
       user's allergies ──────────────► 7. verdict: SAFE / NOT SAFE + conflicts + evidence
```

| step | input | output |
|---|---|---|
| 1 | `"Wheat flour, sugar, skimed mlk powder, emulsifier (soy lecithin). May contain traces of hazelnuts."` | lower-case text, spelling fix `{'mlk': 'milk'}` |
| 2 | cleaned text | contains part `"wheat flour, sugar, skimed milk powder, emulsifier (soy lecithin)"`, may-contain part `"may contain traces of hazelnuts"` |
| 3 | both parts | 14 flags for *contains* (gluten, soybeans, milk) + 14 for *may contain* (tree nuts) |
| 4 | contains part + flags | one sparse row of 164,756 columns (100,000 word n-grams, 64,742 character n-grams, 14 flags); only 154 are non-zero |
| 5 | that row | 14 probabilities, each compared with its own threshold (milk: 1.000 ≥ 0.129, fish: 0.000 < 0.112) |
| 6–7 | decisions + the user's allergies (dairy, tree nuts, fish) | `{'verdict': 'NOT SAFE', 'conflicts': ['milk', 'tree_nuts'], ...}` |

Notebook section 11.3 runs this walkthrough on a real example and also shows what the model learned (for example,
the strongest weights of the milk model).

* **One model for every user.** The model detects allergens; the user's allergies are only compared at the end. One
  model per allergy *combination* would need 2¹⁴ = 16,384 models.
* **One-vs-rest:** a product can contain several allergens, so the logistic regression is fitted as 14 yes/no
  models (one per allergen) on the same features (`OneVsRestClassifier`).
* **Thresholds tuned for F2.** A missed allergen (false SAFE) is much worse than a false alarm, so each allergen's
  threshold is chosen on the validation set to maximise F2 (recall counts 4× as much as precision).
* **"May contain"** sentences are cut out before the model sees the text, so "may contain milk" is not learned as
  "contains milk". Strict mode (the default) blocks them; normal mode only warns.
* **Menu words** carry their usual recipe ("bread" → gluten, "mayo" → eggs) **only when no recipe is listed**:
  "mayonnaise (rapeseed oil, water, vinegar)" gets no egg. Gluten-free versions named as such ("rice noodles") are
  not flagged.

---

## 4. Why logistic regression? Model selection and alternatives
**Cross-validation** (notebook section 7): 3-fold `KFold` on 30,000 training products, every model with and without
the word-list features. The score is **average precision (AP)**, the area under the precision-recall curve: it measures
how well a model ranks real allergens above safe foods, before any threshold is chosen. *Macro* AP gives every
allergen the same weight, so rare ones (lupin, molluscs) count as much as milk.

| model (course week) | word-list features | micro AP | macro AP | recall at default threshold | time (3 folds) |
|---|---|---|---|---|---|
| **Logistic Regression** | yes | **0.9848** | 0.9379 | 0.9759 | 80 s |
| Linear SVM | no | 0.9841 | 0.9253 | 0.9482 | 32 s |
| Logistic Regression | no | 0.9838 | 0.9037 | 0.9340 | 70 s |
| Linear SVM | yes | 0.9836 | **0.9406** | **0.9765** | 34 s |
| Random Forest (Week 5 Day 3) ¹ | yes | 0.9734 | 0.8290 | 0.8922 | 48 s |
| LightGBM (Week 7 Day 1) ¹ | no | 0.9627 | 0.8294 | 0.9656 | 140 s |
| LightGBM (Week 7 Day 1) ¹ | yes | 0.9603 | 0.8646 | 0.9736 | 123 s |
| KNN, k = 7, cosine (Week 5 Day 1) | yes | 0.9601 | 0.8692 | 0.9673 | 61 s |
| Random Forest ¹ | no | 0.9596 | 0.7607 | 0.8162 | 56 s |
| Decision Tree (Week 5 Day 2) ¹ | yes | 0.9341 | 0.7322 | 0.9451 | 34 s |
| Decision Tree ¹ | no | 0.9054 | 0.6525 | 0.9130 | 46 s |
| Complement Naive Bayes | yes | 0.8888 | 0.6705 | 0.9117 | 28 s |
| KNN | no | 0.8614 | 0.6832 | 0.7083 | 60 s |
| Complement Naive Bayes | no | 0.8333 | 0.5834 | 0.8612 | 27 s |

¹ Tree models got only the 5,000 most frequent words (+ the word-list flags): on all ~165,000 TF-IDF columns they
would take hours on a CPU.

**How the final model was picked (in code, not by hand).** The two models with the highest macro AP (with word-list
features) were refit on all 140,000 training products and compared on the validation set: Linear SVM (macro AP
0.9489) and logistic regression (**0.9526**). With F2 thresholds and the safety net, logistic regression also had the
higher validation recall (98.19% vs 98.14%), so the selection rule chose it. The word-list features improved every
model (macro AP +0.015 to +0.19), mostly through the rare allergens.

**Why logistic regression won**
1. **Best ranking quality:** the highest micro AP in cross-validation, and the better of the two finalists on the full
   validation set.
2. **Probabilities**, which are needed to tune one threshold per allergen. (A linear SVM only gives distances.)
3. **Fast:** about 4–5 minutes to train on 140,000 products on a 4-core CPU; a prediction takes milliseconds.
4. **Explainable:** every word or word-piece has one weight. "whey" and "milk protein" push towards milk; "coconut
   milk" and "butter flavor" push away from it (notebook section 11.3). For a safety tool, being able to say *why* matters.
5. **Works with very many sparse features:** ~165,000 TF-IDF columns are easy for a linear model and slow for trees.

**Why the alternatives were not chosen**

| model (course week) | tested | why not |
|---|---|---|
| Linear SVM | ✅ | Close to logistic regression, but no probabilities and a little lower on the full validation set. |
| Complement Naive Bayes | ✅ | Much lower AP (micro 0.889): it treats words as independent, which fails on phrases like "cocoa butter" or "almond milk". |
| Random Forest (Week 5 Day 3) | ✅ | Lower AP (micro 0.973, macro 0.829); slow on sparse text, so it could only use 5,000 word features. |
| Decision Tree (Week 5 Day 2) | ✅ | The lowest of the tree models (micro AP 0.934); one tree overfits text and gives almost only 0/1 scores, so thresholds cannot be tuned. |
| KNN (Week 5 Day 1) | ✅ | Micro AP 0.960, weaker on rare allergens (macro 0.869); compares each new product with all training products, which is slow and memory-hungry in an app. |
| LightGBM (Week 7 Day 1) | ✅ | Micro AP 0.960–0.963, with large differences between folds (± 0.016) and the longest run time. Strong on tables, but slow on ~165,000 sparse columns on a CPU. |
| Voting ensemble (Week 7 Day 1) | – | Would mix weaker models into the best one: slower, harder to explain, little to gain. |
| Neural network (Week 8 Day 1) | – | Needs a GPU and tuning. Most remaining errors are label problems (section 5), which no model can fix. |
| BERT fine-tuning (Week 8 Days 2–3) | – | Needs a GPU, much slower per prediction, hard to explain; same label-noise ceiling. |
| LLM / RAG (Week 9) | – | Not reproducible, can invent answers, costs money per call and needs internet: wrong for a safety decision. |

---

## 5. Evaluation
### How the data was split (Week 5 Day 2)
* 599,271 English products → cleaning → **303,717 distinct ingredient texts** (duplicates removed **before**
  splitting, so the same text never appears in two sets).
* **200,000** for modelling: **70% train** (fit + cross-validation), **15% validation** (choose the model and the
  thresholds), 15% "old test" (used in early runs, now only a secondary check).
* **103,717 fresh hold-out products**, put aside before any modelling and **scored once** at the end. These give the
  headline numbers.

### Metrics that fit the problem
* **NOT SAFE is the positive class.** A *false SAFE* (a missed allergen) is the dangerous error, so the main metric is
  **recall on NOT SAFE**. Accuracy alone is misleading: "always SAFE" already scores 89.8%.
* **Two views.** (a) every product × each single allergy (1.45 million decisions); (b) every product × 1,000
  simulated users with 1–3 allergies, weighted toward the most common food allergies (104 million decisions).
* The notebook also shows confusion matrices (overall and per allergen), scikit-learn's `classification_report` with
  micro / macro / weighted averages, and the precision-recall curve (Week 6 Day 1).

### Results on the fresh hold-out (103,717 products)
| system | accuracy (a) | recall NOT SAFE (a) | precision (a) | false SAFE (a) | false NOT SAFE (a) | accuracy (b) | recall NOT SAFE (b) |
|---|---|---|---|---|---|---|---|
| always SAFE (majority baseline) | 0.8975 | 0.0000 | – | 148,827 | 0 | 0.7574 | 0.0000 |
| word list alone (baseline) | 0.9908 | 0.9783 | 0.9346 | 3,230 | 10,188 | 0.9844 | 0.9830 |
| model alone (tuned thresholds, no safety net) | **0.9934** | 0.9782 | **0.9582** | 3,240 | 6,350 | **0.9876** | 0.9843 |
| **final: model + word-list safety net, normal mode** | 0.9904 | 0.9806 | 0.9299 | 2,889 | 10,999 | 0.9838 | 0.9851 |
| **final, strict mode (the default)**, vs "contains" labels | 0.9864 | **0.9915** | 0.8884 | **1,259** | 18,535 | 0.9768 | **0.9931** |

| target | normal mode | strict mode (default) |
|---|---|---|
| accuracy > 95% | ✅ 99.04% / 98.38% | ✅ 98.64% / 97.68% |
| recall on NOT SAFE ≥ 99% | ❌ 98.06% / 98.51% | ✅ 99.15% / 99.31% |

**Honest reading.** The system is far better than "always SAFE", but only **modestly better than the word list
alone**: about 10% fewer missed allergens (2,889 vs 3,230). That is expected, because Open Food Facts makes its labels
from the same word lists. The model adds robustness to spelling and OCR variants and phrases the word list lacks.
Validation and hold-out recall agree closely (98.19% vs 98.06%), so the threshold tuning did not overfit.

### Per allergen (final system, normal mode)
| allergen | products | precision | recall | false SAFE | false NOT SAFE |
|---|---|---|---|---|---|
| gluten | 33,512 | 0.908 | 0.989 | 358 | 3,371 |
| crustaceans | 787 | 0.819 | 0.942 | 46 | 164 |
| eggs | 12,397 | 0.954 | 0.976 | 303 | 585 |
| fish | 2,230 | 0.886 | 0.970 | 68 | 278 |
| peanuts | 4,946 | 0.971 | 0.948 | 255 | 139 |
| soybeans | 33,905 | 0.965 | 0.990 | 334 | 1,213 |
| milk | 38,676 | 0.960 | 0.989 | 422 | 1,608 |
| tree nuts | 8,607 | 0.930 | 0.949 | 438 | 611 |
| celery | 4,086 | 0.962 | 0.971 | 117 | 156 |
| mustard | 4,026 | 0.943 | 0.969 | 124 | 238 |
| sesame | 3,922 | 0.951 | 0.933 | 264 | 187 |
| sulphites | 1,346 | **0.342** | 0.910 | 121 | 2,358 |
| lupin | 67 | 0.671 | **0.731** | 18 | 24 |
| molluscs | 320 | 0.817 | 0.934 | 21 | 67 |

* **Sulphites precision is low mostly because of label gaps:** our word list knows "sodium metabisulfite", E220–E228
  and the US spelling "sulfur dioxide"; Open Food Facts' list does not, so those products have no sulphite label.
* **Gluten precision** is lower for safe-side reasons: oats count as gluten (EU law), and plain "flour" is assumed
  to be wheat flour. **Lupin** has only 67 test products, so its numbers are noisy.

### Error analysis: why recall stops at 98% in normal mode
Every false SAFE on the hold-out was sorted into a cause (notebook section 10):
* **56%**: Open Food Facts labelled a **"may contain"** allergen as "contains" (strict mode blocks these).
* **35%**: the allergen is **not in the ingredient text at all** (it was typed into a separate field). No text model
  can find it.
* **8%**: the rest. In a hand-checked sample of 15, none was a real miss by the system.

Lowering the thresholds does not help: on validation, recall flattens just above 98% while precision collapses
(F-β with β = 13 gives 99.3% recall at 55.5% precision).

### More checks
* **Brand-new products** (`tests/evaluate_new_products.py`): 1,364 products added to Open Food Facts after the
  snapshot, scored once. Accuracy 98.9%; strict mode catches **99.5%** (8 misses of 1,747).
* **Leakage audit** (`tests/leakage_audit.py`): no ingredient text or barcode is shared between training and test.
  Different products with almost the same recipe (≥ 80% shared words) are easier; **without them, accuracy is still
  98.4–98.9% and strict mode still catches over 99%**.
* **Spelling test:** a random typo was added to every allergen word of 20,000 hold-out products. Without the spelling
  fixer 9.3% of the hidden allergens are still found; **with it, 87.2%**. On normal text it changes almost nothing.

---

## 6. The backend API
`api.py` is a FastAPI server around the same code and model. Start it with `uvicorn api:app --reload` and open
**http://127.0.0.1:8000/docs**: every endpoint can be tried from the browser.

| method | path | what it does |
|---|---|---|
| `GET` | `/health` | Is the API up, and which model is loaded. |
| `GET` | `/allergies` | Every allergy a user can choose (14 EU allergens + 21 single foods) with synonyms. |
| `POST` | `/check` | One food + one user's allergies → verdict, conflicts, evidence, spelling fixes and the 14 model probabilities. |
| `POST` | `/analyse` | One menu item (and, optionally, the allergens the staff declared) → what it contains, and whether it needs a review. |

**Example request**

```bash
curl -X POST http://127.0.0.1:8000/check -H "Content-Type: application/json" -d '{"ingredients": "Brown braed, tuna, mayonaise, chedar chese", "allergies": ["eggs", "milk", "sesame"]}'
```

**Answer** (shortened)

```json
{
  "verdict": "NOT SAFE",
  "conflicts": ["eggs", "milk"],
  "detected": ["gluten", "eggs", "fish", "milk"],
  "may_contain": [],
  "user_allergens": ["eggs", "milk", "sesame"],
  "evidence": {"gluten": ["bread (written 'braed')"], "eggs": ["mayonnaise (written 'mayonaise')"],
               "fish": ["tuna"], "milk": ["cheddar cheese (written 'chedar chese')"]},
  "spelling": {"braed": "bread", "mayonaise": "mayonnaise", "chedar": "cheddar", "chese": "cheese"},
  "model_scores": {"milk":   {"probability": 0.9981, "threshold": 0.1292, "model_says": true,  "word_list_says": true},
                   "sesame": {"probability": 0.0022, "threshold": 0.1724, "model_says": false, "word_list_says": false},
                   "...": "one entry for each of the 14 allergens"}
}
```

* The model is loaded **once** when the server starts, not on every request.
* Inputs and outputs are defined with Pydantic (`CheckRequest`, `CheckResponse`), so wrong input gets a clear `422`
  error. An **unknown allergy name** (e.g. "unicorn") is also rejected with `422`: an allergy is never silently
  ignored.
* `strict_traces` (default `true`) also blocks "may contain" allergens; send `false` to block only "contains".

From Python:

```python
import requests
r = requests.post('http://127.0.0.1:8000/check',
                  json={'ingredients': 'Chickpeas, tahini, lemon juice', 'allergies': ['sesame']})
print(r.json()['verdict'])          # NOT SAFE
```

---

## 7. The web app
`streamlit_app.py` (run with `streamlit run streamlit_app.py`):
* **Sidebar, "User allergies":** one searchable box ("dairy", "shrimp", "nuts", "straw" …). Another word for an
  allergy ("seafood") or one not on the list ("lychee") can be typed and added with Enter. A switch decides whether
  "may contain" foods are blocked.
* **"Check one food":** paste an ingredient list or load one from the menu. Shows 🔴 / 🟠 / ⚪ / 🟢, the reason, the
  words behind each allergen and any spelling it fixed. An optional *staff view* tests the staff-declaration
  cross-check.
* **"Menu":** add and delete foods; each shows its colour for the current user. Saved in `menu_data.json`.
* **Deploy for free** on Streamlit Community Cloud: *New app* → this repository → main file `streamlit_app.py`.
  (The saved menu goes back to the examples when the cloud app restarts; a real deployment needs a database.)

| colour | meaning | can order? |
|---|---|---|
| 🔴 red | contains one of the user's allergens | no |
| 🟠 orange | "may contain" one of them | no, unless "block may contain" is switched off |
| ⚪ grey | no ingredient list, or staff and model disagree (waiting for review) | no |
| 🟢 green | none of the above | yes |

---

## 8. Testing
```bash
pytest tests/
```
* `tests/test_allergen_checker.py`: **177 behaviour tests** with hand-written expected answers (the 14 allergens and
  look-alikes such as "cocoa butter" and "coconut milk", "may contain", menu words, the spelling fixer, single foods,
  typed allergy names, menu colours, messy input). **4 known limits** are marked `xfail` so they stay visible:
  "gluten-free bread" is flagged; "barely" (a typo for barley) is a real word, so it is not fixed; "Cocoa butter,
  sugar" and "Butler, water" are flagged as milk (false alarms on the safe side).
* `tests/test_api.py`: **11 API tests** (verdicts, the 14 scores, strict mode, spelling, empty input, unknown
  allergy → 422, missing field → 422, staff cross-check).
* `tests/evaluate_new_products.py` and `tests/leakage_audit.py`: the extra checks in section 5 (run them with
  `python tests/evaluate_new_products.py`).

---

## 9. Data
* **Source:** the [Open Food Facts](https://world.openfoodfacts.org) full JSONL dump, downloaded 2026-10-07
  (4.8 million products). Licence: **Open Database License (ODbL)**. The committed snapshot
  `data/off_en_products_2026-10-07.csv.xz` is an extract (products whose ingredients were parsed in English) and is
  shared under the same licence.
* **Labels:** `allergens_tags` limited to the 14 EU allergens; `traces_tags` for strict mode. (The CSV export was not
  used: its `allergens` column is only the user-typed field and disagrees with `allergens_tags` for 58% of English
  products.)
* **Cleaning:** ingredients marked complete; the text really is English; Open Food Facts recognised ≥ 80% of the
  ingredients (an empty label only means "no allergens" if the text was understood); 3–5,000 characters;
  **de-duplicated before splitting**.
* **Word lists:** `allergens.txt` and `food/ingredients.txt` from `openfoodfacts-server`, pinned to commit
  `2648364999173d43ccfaf0758b4827e80475d752`, plus 587 manual entries (Gulf/Levant foods with Arabic names, menu
  words, sulphite additives, and "blockers" such as "cream of tartar").

---

## 10. Limitations and next steps
**Limitations**
* **English only.**
* **Labels are Open Food Facts' tags, not laboratory truth**, and they come partly from the same word lists the model
  uses. The scores measure agreement with those tags.
* **Mostly US and UK packaged food** (72% US, 12% UK). Menus typed by restaurant staff look different; **no test on
  real menus yet**.
* "Gluten-free bread" is still flagged (a false alarm on the safe side). "Whole grain rolled oats" and "malted milk"
  are missed.
* The spelling fixer handles one typo per word, never in the first letter, and cannot fix a typo that makes another
  real word ("barely" for barley).
* The app's saved menu resets when the cloud app restarts.
* The model file needs scikit-learn 1.6.x.

**Next steps**
1. A hand-labelled test set of 300–500 real menu items.
2. Fix the two known misses ("whole grain rolled oats", "malted milk") and test on products added after 2026-10-19.
3. A "contains / may contain" field filled in by staff, with the model as a cross-check (already supported by
   `analyse_item()` and `POST /analyse`).
4. An Arabic version: Arabic names are already stored for every Gulf/Levant entry.

---

## 11. How the project follows the course
The notebook follows the bootcamp workflow, and every section header names its course week.

| notebook section | course |
|---|---|
| 0. Setup | Week 1 Day 4 (libraries, NumPy) · Week 2 Day 1 (pandas) |
| 1. Data collection | Week 3 Day 1 (files and APIs) |
| 2. Data cleaning | Week 2 Day 2 (data quality & cleaning) · Week 3 Day 4 (data quality assessment) |
| 3. EDA | Week 2 Days 3–4 (Matplotlib, Seaborn) · Week 4 Day 1 (text analysis) |
| 4. Split | Week 5 Day 2 (model validation) |
| 5. Baselines | Week 6 Day 3 (majority baseline) · Week 7 Day 1 ("never fraud" baseline) |
| 6. Features | Week 4 Day 1 (TF-IDF) · Week 6 Day 2 (feature engineering) |
| 7. Model comparison | Week 5 Days 1–3 (KNN, decision tree, k-fold CV, random forest) · Week 7 Day 1 (LightGBM) |
| 8. Thresholds | Week 6 Day 1 (precision, recall, F1) · Week 6 Day 3 (imbalanced classes) |
| 9. Final evaluation | Week 6 Day 1 (confusion matrix, classification report, PR curve) |
| 10. Error analysis | Week 6 Day 1 |
| 11. Saving the model, app, API | Week 9 Day 4 (joblib, a Streamlit model app) |

**Beyond the course** (flagged ⚠️ in the notebook, with the reason): multi-label classification
(`OneVsRestClassifier`), F2 instead of F1, streaming a 13 GB file, the `wordfreq` package for the spelling fixer, and
the FastAPI backend.
