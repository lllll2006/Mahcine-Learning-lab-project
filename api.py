"""Allergen checker - backend API (FastAPI).

Run locally:   uvicorn api:app --reload
Then open:     http://127.0.0.1:8000/docs   (interactive page: try every endpoint from the browser)

Endpoints
  GET  /health      is the API up, and which model file is loaded
  GET  /allergies   every allergy a user can pick (14 EU allergens + 21 single foods), with synonyms
  POST /check       one food + one user's allergies  ->  SAFE / NOT SAFE, with the reasons
  POST /analyse     one menu item (optionally with the allergens staff declared)  ->  what it contains

The API uses exactly the same code as the notebook and the Streamlit app (allergen_checker.py) and the same
trained model (allergen_model.joblib), so all three always give the same answer.
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import allergen_checker as ac

MODEL_PATH = Path(__file__).parent / 'allergen_model.joblib'
STATE = {}          # filled once when the API starts: the model bundle and the word-list matcher


@asynccontextmanager
async def lifespan(app):
    bundle = joblib.load(MODEL_PATH)           # load the model ONCE, not on every request
    STATE['bundle'] = bundle
    STATE['matcher'] = ac.make_matcher(bundle)
    yield
    STATE.clear()


app = FastAPI(
    title='Allergen checker API',
    description='Reads an English ingredient list and says whether the food is safe for a user\'s allergies. '
                'Machine learning (14 logistic-regression models on TF-IDF features) plus a word-list safety net.',
    version='1.0',
    lifespan=lifespan,
)


# ----------------------------------------------------------------------------- input / output shapes
class CheckRequest(BaseModel):
    ingredients: str = Field(..., description='The ingredient list as printed on the label or menu (English).',
                             examples=['Sugar, cocoa butter, whole milk powder, emulsifier (soy lecithin). '
                                       'May contain traces of hazelnuts.'])
    allergies: Union[list[str], str] = Field(..., description='The user\'s allergies. Synonyms are accepted '
                                             '("dairy" = milk, "nuts" = tree nuts + peanuts).',
                                             examples=[['milk', 'tree nuts']])
    strict_traces: bool = Field(True, description='True: "may contain" allergens also make the food NOT SAFE.')


class AllergenScore(BaseModel):
    probability: float = Field(..., description='What the logistic-regression model predicts (0 to 1).')
    threshold: float = Field(..., description='The cut-off tuned on the validation set (F2 score).')
    model_says: bool = Field(..., description='probability >= threshold')
    word_list_says: bool = Field(..., description='The word list (lexicon) found the allergen by name.')


class CheckResponse(BaseModel):
    verdict: str = Field(..., description='"SAFE" or "NOT SAFE"')
    conflicts: list[str] = Field(..., description='The user\'s allergens that this food contains (or may contain).')
    detected: list[str] = Field(..., description='EU allergens the food contains.')
    may_contain: list[str] = Field(..., description='EU allergens from a "may contain / traces of" statement.')
    foods_detected: list[str] = Field(..., description='Single foods found by name (strawberry, kiwi, ...).')
    foods_may_contain: list[str]
    user_allergens: list[str] = Field(..., description='How the typed allergies were understood.')
    evidence: dict[str, list[str]] = Field({}, description='The words that caused each detection.')
    spelling: dict[str, str] = Field({}, description='Spelling fixes that were applied, e.g. {"mlk": "milk"}.')
    note: Optional[str] = None
    model_scores: dict[str, AllergenScore] = Field({}, description='Per-allergen model output (the 14 EU allergens).')


class AnalyseRequest(BaseModel):
    ingredients: str = Field(..., examples=['Arabic bread (wheat flour, water, yeast), labneh, olive oil, zaatar'])
    staff_contains: Optional[Union[list[str], str]] = Field(None, examples=[['gluten', 'milk']])
    staff_may_contain: Optional[Union[list[str], str]] = None


# ----------------------------------------------------------------------------- helpers
def scores_for(ingredients):
    """The 14 model probabilities next to their thresholds and the word-list hits, for one ingredient text."""
    bundle, matcher = STATE['bundle'], STATE['matcher']
    X = ac.prepare([ingredients], matcher)                      # cleaning + spelling fixer + word-list flags
    probs = ac.model_scores(bundle['model'], X)[0]              # shape (14,)
    lex = X[ac.LEX_COLS].values[0].astype(bool)
    out = {}
    for a, p, hit in zip(ac.ALLERGENS, probs, lex):
        t = float(bundle['thresholds'][a])
        out[a] = AllergenScore(probability=round(float(p), 4), threshold=round(t, 4),
                               model_says=bool(p >= t), word_list_says=bool(hit))
    return out


def bad_request(error):
    raise HTTPException(status_code=422, detail=str(error))


# ----------------------------------------------------------------------------- endpoints
@app.get('/health')
def health():
    bundle = STATE['bundle']
    return {'status': 'ok', 'model': bundle.get('model_name'), 'model_created': bundle.get('created'),
            'allergens': len(ac.ALLERGENS), 'single_foods': len(ac.EXTRA_FOODS)}


@app.get('/allergies')
def allergies():
    return ac.allergy_options()


@app.post('/check', response_model=CheckResponse)
def check(req: CheckRequest):
    try:
        result = ac.check_food(req.ingredients, req.allergies, strict_traces=req.strict_traces,
                               bundle=STATE['bundle'], matcher=STATE['matcher'])
    except ValueError as e:                                     # unknown allergy name: never silently ignored
        bad_request(e)
    if req.ingredients.strip():
        result['model_scores'] = scores_for(req.ingredients)
    return result


@app.post('/analyse')
def analyse(req: AnalyseRequest):
    try:
        result = ac.analyse_item(req.ingredients, STATE['bundle'], STATE['matcher'],
                                 staff_contains=req.staff_contains, staff_may_contain=req.staff_may_contain)
    except ValueError as e:
        bad_request(e)
    return result
