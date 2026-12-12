"""Tests for the backend API (api.py). Run:  pytest tests/test_api.py -v

The expected answers are written by hand, like in test_allergen_checker.py.
"""
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api import app  # noqa: E402


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:          # 'with' runs the startup step that loads the model
        yield c


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok' and body['allergens'] == 14 and body['single_foods'] == 21


def test_allergies_list(client):
    opts = client.get('/allergies').json()
    keys = [o['key'] for o in opts]
    assert keys[:14] == ['gluten', 'crustaceans', 'eggs', 'fish', 'peanuts', 'soybeans', 'milk',
                         'tree_nuts', 'celery', 'mustard', 'sesame', 'sulphites', 'lupin', 'molluscs']
    assert 'strawberry' in keys and len(keys) == 35


def test_check_not_safe(client):
    r = client.post('/check', json={'ingredients': 'Whole milk powder, sugar, cocoa', 'allergies': ['dairy']})
    assert r.status_code == 200
    body = r.json()
    assert body['verdict'] == 'NOT SAFE'
    assert body['conflicts'] == ['milk'] and 'milk' in body['detected']
    assert body['evidence']['milk']                                   # the reason is shown


def test_check_safe(client):
    r = client.post('/check', json={'ingredients': 'Rice, water, salt', 'allergies': 'milk, peanuts'})
    body = r.json()
    assert body['verdict'] == 'SAFE' and body['conflicts'] == [] and body['detected'] == []


def test_model_scores_shape(client):
    body = client.post('/check', json={'ingredients': 'Wheat flour, water, salt, yeast', 'allergies': []}).json()
    scores = body['model_scores']
    assert set(scores) == {'gluten', 'crustaceans', 'eggs', 'fish', 'peanuts', 'soybeans', 'milk', 'tree_nuts',
                           'celery', 'mustard', 'sesame', 'sulphites', 'lupin', 'molluscs'}
    g = scores['gluten']
    assert 0 <= g['probability'] <= 1 and 0 < g['threshold'] < 1
    assert g['model_says'] is True and g['word_list_says'] is True
    assert scores['fish']['model_says'] is False


def test_strict_traces_switch(client):
    text = 'Sugar, cocoa butter, milk powder. May contain traces of peanuts.'
    strict = client.post('/check', json={'ingredients': text, 'allergies': ['peanuts']}).json()
    normal = client.post('/check', json={'ingredients': text, 'allergies': ['peanuts'],
                                         'strict_traces': False}).json()
    assert strict['verdict'] == 'NOT SAFE' and strict['may_contain'] == ['peanuts']
    assert normal['verdict'] == 'SAFE' and 'peanuts' in normal['note']


def test_spelling_fix(client):
    body = client.post('/check', json={'ingredients': 'Skimmed mlk powder, sugar', 'allergies': ['milk']}).json()
    assert body['verdict'] == 'NOT SAFE' and body['spelling'].get('mlk') == 'milk'


def test_empty_ingredients_not_safe(client):
    body = client.post('/check', json={'ingredients': '   ', 'allergies': ['milk']}).json()
    assert body['verdict'] == 'NOT SAFE' and 'note' in body


def test_unknown_allergy_rejected(client):
    r = client.post('/check', json={'ingredients': 'Rice', 'allergies': ['unicorn']})
    assert r.status_code == 422 and 'Unknown allergy' in r.json()['detail']


def test_missing_field_rejected(client):
    assert client.post('/check', json={'allergies': ['milk']}).status_code == 422


def test_analyse_flags_staff_mismatch(client):
    r = client.post('/analyse', json={'ingredients': 'Arabic bread (wheat flour, water, yeast), labneh, zaatar',
                                      'staff_contains': ['gluten']})
    body = r.json()
    assert r.status_code == 200
    assert {'gluten', 'milk', 'sesame'} <= set(body['contains'])
    assert body['needs_review'] is True and any('milk' in i for i in body['issues'])
