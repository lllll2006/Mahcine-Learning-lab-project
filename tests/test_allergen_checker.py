"""Behaviour tests for the allergen checker: every part, written as a dietitian would expect it.

Run:  pip install pytest   then   pytest tests/ -v
The expected answers were written by hand from the rules in the README, not copied from the model's output.
Known, documented limitations are marked `xfail` (expected to fail) with the reason, so they stay visible.
"""
import pathlib
import sys
import time

import joblib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import allergen_checker as m  # noqa: E402


@pytest.fixture(scope='session')
def bundle():
    return joblib.load(ROOT / 'allergen_model.joblib')


@pytest.fixture(scope='session')
def matcher(bundle):
    return m.make_matcher(bundle)


def contains(text, bundle, matcher):
    """Everything the food CONTAINS: EU allergens + single foods."""
    r = m.check_food(text, [], bundle=bundle, matcher=matcher)
    return set(r['detected']) | set(r['foods_detected'])


def may_contain(text, bundle, matcher):
    r = m.check_food(text, [], bundle=bundle, matcher=matcher)
    return set(r['may_contain']) | set(r['foods_may_contain'])


# ----------------------------------------------------------------------------- 1. the 14 EU allergens
EU_CASES = [
    ('Wheat flour, water, salt, yeast', 'gluten'), ('Barley malt extract, sugar', 'gluten'),
    ('Rye flour, water', 'gluten'), ('Rolled oats, honey', 'gluten'), ('Spelt flour, salt', 'gluten'),
    ('Rice, prawns, garlic', 'crustaceans'), ('Crab meat, mayonnaise', 'crustaceans'), ('Lobster, butter', 'crustaceans'),
    ('Sugar, free range egg, flour', 'eggs'), ('Egg yolk, oil, vinegar', 'eggs'), ('Pasteurised egg white', 'eggs'),
    ('Salmon, salt', 'fish'), ('Tuna, sunflower oil, salt', 'fish'), ('Anchovies, olive oil', 'fish'),
    ('Roasted peanuts, salt', 'peanuts'), ('Peanut butter, bread', 'peanuts'),
    ('Chocolate (sugar, cocoa butter, soy lecithin)', 'soybeans'), ('Soya beans, water', 'soybeans'),
    ('Tofu (soybeans, water, nigari)', 'soybeans'),
    ('Whole milk powder, sugar', 'milk'), ('Butter, salt', 'milk'), ('Cheddar cheese, flour', 'milk'),
    ('Whey powder, cocoa', 'milk'), ('Cream, sugar', 'milk'), ('Yoghurt, honey', 'milk'),
    ('Almonds, sugar', 'tree_nuts'), ('Hazelnuts, cocoa', 'tree_nuts'), ('Cashew nuts, salt', 'tree_nuts'),
    ('Walnuts, raisins', 'tree_nuts'), ('Pistachios, salt', 'tree_nuts'),
    ('Celery, carrot, onion', 'celery'), ('Celeriac, potato', 'celery'),
    ('Mustard seeds, vinegar', 'mustard'), ('Dijon mustard, honey', 'mustard'),
    ('Sesame seeds, salt', 'sesame'), ('Chickpeas, tahini, lemon', 'sesame'),
    ('Dried apricots, sodium metabisulphite', 'sulphites'), ('Wine, preservative (E220)', 'sulphites'),
    ('Raisins, sulphur dioxide', 'sulphites'),
    ('Lupin flour, wheat flour', 'lupin'),
    ('Squid rings, batter', 'molluscs'), ('Mussels, white wine', 'molluscs'), ('Octopus, olive oil', 'molluscs'),
]


@pytest.mark.parametrize('text, allergen', EU_CASES)
def test_eu_allergen_found(text, allergen, bundle, matcher):
    assert allergen in contains(text, bundle, matcher)


# ----------------------------------------------------------------------------- 2. look-alikes that are NOT the allergen
TRAPS = [
    ('Sugar, cocoa butter, cocoa mass', 'milk'), ('Coconut milk, water', 'milk'), ('Peanut butter, salt', 'milk'),
    ('Almond milk (water, almonds)', 'milk'), ('Butter beans, water, salt', 'milk'), ('Cream of tartar, sugar', 'milk'),
    ('Nutmeg, cinnamon', 'tree_nuts'), ('Water chestnuts, soy sauce', 'tree_nuts'), ('Coconut, sugar', 'tree_nuts'),
    ('Buckwheat flour, water', 'gluten'), ('Egg plant, tomato', 'eggs'),
    ('Rice noodles, vegetables', 'gluten'), ('Corn tortilla, beans', 'gluten'),
    ('Soy milk (water, soybeans)', 'milk'),
    ('Dairy-free chocolate (cocoa mass, sugar)', 'milk'), ('Biscuit base. Free from nuts.', 'tree_nuts'),
]


@pytest.mark.parametrize('text, not_allergen', TRAPS)
def test_look_alike_not_flagged(text, not_allergen, bundle, matcher):
    assert not_allergen not in contains(text, bundle, matcher)


def test_separate_items_are_not_one_phrase(bundle, matcher):
    """'Soy, milk' is soy AND milk; 'soy milk' is only soy."""
    assert {'soybeans', 'milk'} <= contains('Soy, milk, sugar', bundle, matcher)


def test_lactose_free_milk_is_still_milk(bundle, matcher):
    assert 'milk' in contains('Lactose-free milk, sugar', bundle, matcher)


PLAIN_FOODS = ['Water', 'Orange juice', 'Rice, salt', 'Grilled chicken breast, olive oil, salt, pepper',
               'Potatoes, sunflower oil, salt', 'Apple, banana, grapes', 'Tomatoes, onion, garlic, olive oil',
               'Dates', 'Popcorn (corn, coconut oil, salt)', 'Black coffee', 'Chicken machboos (rice, chicken, onion, spices)',
               'Lentil soup (lentils, onion, cumin, water)', 'Green salad (lettuce, cucumber, tomato, lemon juice)',
               'Sugar, water, citric acid', 'Dark chocolate (cocoa mass, sugar, cocoa butter)']


@pytest.mark.parametrize('text', PLAIN_FOODS)
def test_plain_food_has_no_eu_allergen(text, bundle, matcher):
    assert m.check_food(text, [], bundle=bundle, matcher=matcher)['detected'] == []


@pytest.mark.xfail(strict=True, reason='known model false alarm (safe side): very short lists like this score just '
                                       'above the low milk threshold (0.15 vs 0.13)')
def test_known_false_alarm_cocoa_butter_sugar(bundle, matcher):
    assert 'milk' not in contains('Cocoa butter, sugar', bundle, matcher)


@pytest.mark.xfail(strict=True, reason='known model false alarm (safe side): the fixer leaves "butler" alone, but '
                                       'the model\'s letter features read it as close to "butter"')
def test_known_false_alarm_butler(bundle, matcher):
    assert 'milk' not in contains('Butler, water', bundle, matcher)


# ----------------------------------------------------------------------------- 3. "may contain" and strict mode
def test_traces_are_may_contain_not_contains(bundle, matcher):
    text = 'Sugar, cocoa butter, cocoa mass. May contain traces of hazelnuts.'
    assert 'tree_nuts' in may_contain(text, bundle, matcher)
    assert 'tree_nuts' not in contains(text, bundle, matcher)


def test_factory_statement_is_may_contain(bundle, matcher):
    text = 'Oats, sugar. Made in a factory that also handles peanuts.'
    assert 'peanuts' in may_contain(text, bundle, matcher) and 'peanuts' not in contains(text, bundle, matcher)


def test_strict_mode_blocks_traces_normal_mode_does_not(bundle, matcher):
    text = 'Sugar, cocoa butter. May contain peanuts.'
    strict = m.check_food(text, ['peanut'], bundle=bundle, matcher=matcher)
    normal = m.check_food(text, ['peanut'], strict_traces=False, bundle=bundle, matcher=matcher)
    assert strict['verdict'] == 'NOT SAFE' and normal['verdict'] == 'SAFE' and 'note' in normal


def test_trace_statement_in_brackets_keeps_the_rest(bundle, matcher):
    text = 'Olives (may contain pits), feta cheese, oregano'
    assert 'milk' in contains(text, bundle, matcher)


def test_ingredient_choice_is_not_a_trace(bundle, matcher):
    text = 'Flour, may contain one or more of the following oils: soybean, canola'
    assert 'soybeans' in contains(text, bundle, matcher)


def test_see_ingredients_in_bold_is_not_an_allergen(bundle, matcher):
    text = 'Potatoes, sunflower oil, salt. Allergy advice: for allergens, including cereals containing gluten, see ingredients in bold.'
    assert 'gluten' not in contains(text, bundle, matcher)


# ----------------------------------------------------------------------------- 4. menu words
MENU_WORDS = [
    ('Tuna, mayo, bread', {'fish', 'eggs', 'gluten'}), ('Pasta, tomato sauce, cheese', {'gluten', 'milk'}),
    ('Pancakes, honey', {'gluten', 'eggs', 'milk'}), ('Karak tea', {'milk'}), ('Rice, rubyan, onion', {'crustaceans'}),
    ('Grilled hamour, rice', {'fish'}), ('Chicken nuggets, ketchup', {'gluten'}), ('Fish fingers, chips', {'fish', 'gluten'}),
    ('Noodles, soy sauce, vegetables', {'gluten', 'soybeans'}), ('Pizza', {'gluten', 'milk'}),
    ('Labneh sandwich', {'milk', 'gluten'}), ('Zaatar manakeesh', {'gluten', 'sesame'}),
]


@pytest.mark.parametrize('text, expected', MENU_WORDS)
def test_menu_words_usual_recipe(text, expected, bundle, matcher):
    assert expected <= contains(text, bundle, matcher)


LISTED_RECIPE = [   # a listed recipe wins over the usual one; what OFF itself gives the word stays
    ('Soy sauce (water, soybeans, salt)', {'soybeans'}, {'gluten'}),
    ('Soy sauce (wheat), garlic', {'soybeans', 'gluten'}, set()),
    ('Mayonnaise (rapeseed oil, water, vinegar, mustard)', {'mustard'}, {'eggs'}),
    ('Worcestershire sauce (vinegar, molasses, tamarind)', set(), {'fish'}),
    ('Worcestershire sauce, salt', {'fish'}, set()),
    ('Cake (82%): wheat flour, sugar, palm oil', {'gluten'}, {'eggs', 'milk'}),
    ('Mayo (8%), lettuce', {'eggs'}, set()),          # a percentage is not a recipe
]


@pytest.mark.parametrize('text, must, must_not', LISTED_RECIPE)
def test_listed_recipe_wins(text, must, must_not, bundle, matcher):
    found = contains(text, bundle, matcher)
    assert must <= found and not (must_not & found)


FLOUR = [('Flour, water, yeast', True), ('Organic white flour, sugar', True), ('Rice flour, sugar', False),
         ('Corn masa flour, water', False), ('Organic jasmine rice flour', False), ('Kamut flour', True),
         ('Flour treatment agent (ascorbic acid), potatoes', False)]


@pytest.mark.parametrize('text, gluten', FLOUR)
def test_flour_rule(text, gluten, bundle, matcher):
    assert ('gluten' in contains(text, bundle, matcher)) == gluten


@pytest.mark.xfail(strict=True, reason='documented: "gluten-free" is removed before matching, so the bread still counts')
def test_gluten_free_bread_known_false_alarm(bundle, matcher):
    assert 'gluten' not in contains('Gluten-free bread, butter', bundle, matcher)


# ----------------------------------------------------------------------------- 5. spelling mistakes
TYPOS = [
    ('Skimed mlk powder, sugar', 'milk', 'mlk'), ('Wheet flour, water', 'gluten', 'wheet'),
    ('Seseme seeds, salt', 'sesame', 'seseme'), ('Hazlenuts, cocoa', 'tree_nuts', 'hazlenuts'),
    ('Rice, chese', 'milk', 'chese'), ('Bread, buter', 'milk', 'buter'), ('Tuna, mayonaise', 'eggs', 'mayonaise'),
    ('Soyabeans, water', 'soybeans', 'soyabeans'), ('Peanutts, salt', 'peanuts', 'peanutts'),
    ('Almnds, honey', 'tree_nuts', 'almnds'), ('Cashwes, salt', 'tree_nuts', 'cashwes'),
    ('Chicken, yoghrt sauce', 'milk', 'yoghrt'), ('Celry, onion', 'celery', 'celry'),
    ('Mustrad, vinegar', 'mustard', 'mustrad'), ('Rice, shirmp, garlic', 'crustaceans', 'shirmp'),
    ('Samlon, salt', 'fish', 'samlon'), ('Egs, sugar', 'eggs', 'egs'), ('Chedar, bread', 'milk', 'chedar'),
    ('Mozarella, tomato', 'milk', 'mozarella'), ('Yogurt, strawbery', 'strawberry', 'strawbery'),
]


@pytest.mark.parametrize('text, allergen, typed', TYPOS)
def test_typo_is_read_correctly(text, allergen, typed, bundle, matcher):
    r = m.check_food(text, [], bundle=bundle, matcher=matcher)
    assert allergen in set(r['detected']) | set(r['foods_detected'])
    assert typed in r['spelling']


NOT_TYPOS = [   # real words one letter from an allergen word: they must stay as they are
    ('Grilled chicken, rice, mild spices', 'milk'), ('Chicken dish with rice', 'fish'), ('Sugar, may vary', 'eggs'),
    ('Oat mylk (water, oats)', 'milk'), ('Calcium lactates, water', 'milk'), ('Kalamata olives, salt', 'molluscs'),
    ('Rice syup, salt', 'fish'), ('Sofa cushion test, sugar', 'soybeans'),
]


@pytest.mark.parametrize('text, allergen', NOT_TYPOS)
def test_real_words_are_not_changed(text, allergen, bundle, matcher):
    assert allergen not in contains(text, bundle, matcher)


def test_spelling_report_shows_the_fix(bundle, matcher):
    r = m.check_food('Skimed mlk powder, sugar', [], bundle=bundle, matcher=matcher)
    assert r['spelling'].get('mlk') == 'milk'
    assert any('written' in e for e in r['evidence']['milk'])


def test_no_spelling_report_for_clean_text(bundle, matcher):
    assert m.check_food('Milk, sugar, wheat flour', [], bundle=bundle, matcher=matcher)['spelling'] == {}


def test_first_letter_typo_is_not_fixed_by_the_fixer(bundle, matcher):
    """Documented rule: the fixer never changes the first letter. (Here the model's letter features still catch it.)"""
    r = m.check_food('Nilk, sugar', [], bundle=bundle, matcher=matcher)
    assert 'nilk' not in r['spelling'] and 'milk' in r['detected']


@pytest.mark.xfail(strict=True, reason='documented: a typo that makes another real word cannot be fixed')
def test_real_word_typo_known_limit(bundle, matcher):
    assert 'gluten' in contains('Pearl barely, water', bundle, matcher)


# ----------------------------------------------------------------------------- 6. single foods (beyond the EU 14)
def test_single_foods(bundle, matcher):
    assert 'strawberry' in contains('Yoghurt (milk), strawberries (10%), sugar', bundle, matcher)
    assert 'strawberry' in may_contain('Milk, sugar, natural strawberry flavouring', bundle, matcher)
    assert 'pineapple' in contains('Pineapple juice', bundle, matcher)
    assert 'apple' not in contains('Pineapple juice', bundle, matcher)
    assert 'citrus' not in contains('Water, sugar, citric acid', bundle, matcher)
    assert {'chickpea', 'sesame'} <= contains('Hummus, pita bread', bundle, matcher)
    assert 'cocoa' in contains('Dark chocolate (cocoa mass, sugar)', bundle, matcher)
    assert 'kiwi' in contains('Kiwifruit, apple juice', bundle, matcher)


# ----------------------------------------------------------------------------- 7. allergy names typed by users
@pytest.mark.parametrize('typed, keys', [
    ('dairy', ['milk']), ('nuts', ['peanuts', 'tree_nuts']), ('seafood', ['crustaceans', 'fish', 'molluscs']),
    ('shellfish', ['crustaceans', 'molluscs']), ('wheat', ['gluten']), ('Tree Nut', ['tree_nuts']),
    ('strawberries', ['strawberry']), ('egg', ['eggs']), ('soya', ['soybeans']), ('orange', ['citrus']),
    ('kiwis', ['kiwi']), ('strawberrys', ['strawberry']), ('peaches', ['peach']), ('cherries', ['cherry']),
])
def test_allergy_aliases(typed, keys):
    assert sorted(m.parse_allergies([typed])) == sorted(keys)


def test_unknown_allergy_is_rejected_not_ignored():
    with pytest.raises(ValueError):
        m.parse_allergies(['lychee'])


def test_dropdown_options():
    opts = m.allergy_options()
    assert len(opts) == 14 + 21 and opts[0]['key'] == 'gluten'
    assert [o['key'] for o in m.search_allergies('dairy')][:1] == ['milk']
    assert m.search_allergies('lychee') == []


# ----------------------------------------------------------------------------- 8. check_food verdicts
def test_check_food_verdicts(bundle, matcher):
    hummus = 'Chickpeas, tahini, lemon juice, garlic, olive oil, salt'
    assert m.check_food(hummus, ['sesame'], bundle=bundle, matcher=matcher)['verdict'] == 'NOT SAFE'
    assert m.check_food(hummus, ['dairy'], bundle=bundle, matcher=matcher)['verdict'] == 'SAFE'
    empty = m.check_food('', ['dairy'], bundle=bundle, matcher=matcher)
    assert empty['verdict'] == 'NOT SAFE' and 'cannot verify' in empty['note']


# ----------------------------------------------------------------------------- 9. app flow: staff save an item
def test_staff_forgot_an_allergen_needs_review(bundle, matcher):
    item = m.analyse_item('Chickpeas, tahini, lemon juice', bundle, matcher, staff_contains=[])
    assert item['needs_review'] and any('sesame' in i for i in item['issues'])


def test_staff_and_model_agree_no_review(bundle, matcher):
    item = m.analyse_item('Chickpeas, tahini, lemon juice', bundle, matcher, staff_contains=['sesame'])
    assert not item['needs_review']


def test_staff_declaration_is_added_union(bundle, matcher):
    item = m.analyse_item('Chickpeas, tahini, lemon juice', bundle, matcher, staff_contains=['sesame', 'milk'])
    assert 'milk' in item['contains'] and item['needs_review']      # milk is not in the list: ask staff


def test_no_ingredients_item(bundle, matcher):
    item = m.analyse_item('', bundle, matcher)
    assert not item['has_ingredients'] and item['needs_review']


# ----------------------------------------------------------------------------- 10. app flow: menu colours
@pytest.fixture(scope='session')
def saved(bundle, matcher):
    return {'hummus': m.analyse_item('Chickpeas, tahini, lemon juice', bundle, matcher),
            'choc': m.analyse_item('Sugar, cocoa butter, milk powder. May contain peanuts.', bundle, matcher),
            'empty': m.analyse_item('', bundle, matcher),
            'empty_milk': m.analyse_item('', bundle, matcher, staff_contains=['milk']),
            'fruit': m.analyse_item('Kiwi, apple, lychees', bundle, matcher)}


def test_menu_colours(saved):
    assert m.menu_status(saved['hummus'], ['sesame'])['colour'] == 'red'
    assert m.menu_status(saved['hummus'], ['milk'])['colour'] == 'safe'
    orange = m.menu_status(saved['choc'], ['peanut'])
    assert orange['colour'] == 'orange' and not orange['can_order']
    assert m.menu_status(saved['choc'], ['peanut'], block_may_contain=False)['can_order']
    assert m.menu_status(saved['empty'], ['milk'])['colour'] == 'grey'
    assert m.menu_status(saved['empty_milk'], ['milk'])['colour'] == 'red'          # a known allergen wins
    assert m.menu_status(saved['choc'], [])['colour'] == 'safe'                    # no allergies: all safe


def test_other_allergies(saved):
    assert m.menu_status(saved['fruit'], [], other_allergies=['lychee'])['colour'] == 'red'
    assert 'Could not check' in m.menu_status(saved['hummus'], [], other_allergies=['lychee'])['note']
    assert m.menu_status(saved['fruit'], [], other_allergies=['kiwis'])['colour'] == 'red'   # typed food is understood
    assert m.menu_status(saved['fruit'], [], other_allergies=['lychees'])['colour'] == 'red'  # plural matches 'lychees'
    singular = {'ingredients': 'Kiwi, lychee', 'has_ingredients': True, 'contains': [], 'may_contain': []}
    assert m.menu_status(singular, [], other_allergies=['lychees'])['colour'] == 'red'         # ... and 'lychee'


# ----------------------------------------------------------------------------- 11. messy input
@pytest.mark.parametrize('text, allergen', [
    ('WHEAT FLOUR, MILK', 'milk'), ('Milk &amp; eggs', 'eggs'), ('Crème fraîche, salt', 'milk'),
    ('Sugar, _milk_ powder', 'milk'), ('wheat\n\nflour ,   salt', 'gluten'),
])
def test_messy_text(text, allergen, bundle, matcher):
    assert allergen in contains(text, bundle, matcher)


@pytest.mark.parametrize('text', ['12345', '!!!', 'حليب، سكر', 'a' * 20000, 'Milk, ' * 2000, None])
def test_strange_input_does_not_crash(text, bundle, matcher):
    item = m.analyse_item(text, bundle, matcher)
    assert isinstance(item['contains'], list)


# ----------------------------------------------------------------------------- 12. the model file
def test_model_file(bundle, matcher):
    assert set(bundle['thresholds']) == set(m.ALLERGENS)
    assert bundle['versions']['sklearn'].startswith('1.6')
    assert matcher.fixer is not None and matcher.defaults
    X = m.prepare(['Wheat flour, milk', 'Water'], matcher)
    S = m.model_scores(bundle['model'], X)
    assert S.shape == (2, 14) and ((S >= 0) & (S <= 1)).all()


def test_same_answer_every_time(bundle, matcher):
    text = 'Brown braed, tuna, mayonaise, chedar chese'
    assert m.check_food(text, [], bundle=bundle, matcher=matcher) == m.check_food(text, [], bundle=bundle, matcher=matcher)


def test_fast_enough(bundle, matcher):
    m.check_food('Milk, sugar', [], bundle=bundle, matcher=matcher)       # warm-up
    t0 = time.time()
    for _ in range(50):
        m.check_food('Wheat flour, sugar, butter, eggs, hazelnuts. May contain peanuts.', ['nuts'], bundle=bundle, matcher=matcher)
    assert (time.time() - t0) / 50 < 0.5                                  # well under half a second per food
