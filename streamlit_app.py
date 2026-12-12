"""Allergen checker - minimal test app (Streamlit).

Deploy on Streamlit Community Cloud: New app -> this GitHub repo -> main file path: streamlit_app.py
Run locally:                         pip install -r requirements.txt && streamlit run streamlit_app.py

Uses the two files made by the notebook: allergen_checker.py (logic) and allergen_model.joblib (model).
"""
import json
import os
import threading
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from allergen_checker import ALLERGY_LABELS, allergy_options, analyse_item, make_matcher, menu_status, parse_allergies

MODEL_PATH = Path(__file__).parent / 'allergen_model.joblib'
ICON = {'red': '🔴', 'orange': '🟠', 'grey': '⚪', 'safe': '🟢'}
EXAMPLES = {
    'Zaatar manakeesh': 'Wheat flour, water, zaatar (thyme, sumac, toasted sesame seeds, salt), olive oil, sugar, yeast, salt',
    'Labneh sandwich': 'Arabic bread (wheat flour, water, yeast, salt, sugar), labneh (strained yoghurt, salt), '
                       'cucumber, fresh mint, olive oil',
    'Hummus cup': 'Chickpeas, tahini, lemon juice, garlic, olive oil, salt, cumin',
    'Chicken shawarma wrap': 'Chicken thigh, marinade (yoghurt, lemon juice, garlic, shawarma spices, salt), khubz '
                             '(wheat flour, water, yeast, salt), garlic sauce (sunflower oil, garlic, egg white, lemon '
                             'juice, salt), pickled cucumber, tomato',
    'Chocolate bar': 'Sugar, cocoa butter, whole milk powder, cocoa mass, emulsifier (soy lecithin), vanilla flavouring. '
                     'May contain traces of hazelnuts, peanuts and wheat.',
    'Coconut drink': 'Coconut water (85%), coconut milk (15%), sugar, stabiliser (gellan gum)',
    'Strawberry yoghurt': 'Yoghurt (milk), strawberries (10%), sugar',
    'Strawberry milk': 'Milk, sugar, natural strawberry flavouring',
    'Fruit salad': 'Kiwi, apple, lychees, grapes, orange juice',
    'Dried apricots': 'Dried apricots, rice flour, preservative (E220)',
    'Tuna sandwich (short list)': 'Tuna, mayo, bread',
    'Tuna sandwich (with typos)': 'Brown braed, tuna, mayonaise, chedar chese, lettuce',
}

st.set_page_config(page_title='Allergen checker', page_icon='🍽️', layout='wide')


@st.cache_resource(show_spinner='Loading the allergen model ...')
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle, make_matcher(bundle)          # word list + spelling fixer ('mlk' -> 'milk')


try:
    BUNDLE, MATCHER = load_model()
except Exception as e:  # missing file, wrong scikit-learn version, ...
    st.error(f'Could not load {MODEL_PATH.name}: {e}\n\nCheck that the file is in the repo and that '
             'scikit-learn 1.6.x is installed (see requirements.txt).')
    st.stop()


@st.cache_data(show_spinner=False)
def analyse(ingredients, staff_contains=None):
    """Run the model once per ingredient text (cached), like the app does when staff save a menu item."""
    return analyse_item(ingredients, BUNDLE, MATCHER, staff_contains=staff_contains)


# One searchable list for every allergy, shown with clean names. Other words for an allergy ("seafood", "casein")
# can be typed and added with Enter: the sidebar then shows what they were understood as.
OPTIONS = allergy_options()
KEYS = [o['key'] for o in OPTIONS]


def label(key):
    return ALLERGY_LABELS.get(key, key).split(' (')[0]


# ----------------------------------------------------------------------------- the menu, saved on the server
# One shared menu for everyone using the app, saved as a small JSON file next to the app, so it survives a page
# refresh. On Streamlit Community Cloud the file is reset to the example menu when the app restarts (after a
# redeploy, or after the app has been asleep): use "Download the menu" to keep a copy. A real deployment needs a
# database instead.
MENU_FILE = Path(os.environ.get('ALLERGEN_MENU_FILE', Path(__file__).parent / 'menu_data.json'))
CHEF_SPECIAL = "Chef's special (no ingredients yet)"
DEFAULT_MENU = [{'name': n, 'ingredients': t, 'staff_contains': None} for n, t in EXAMPLES.items()] + \
               [{'name': CHEF_SPECIAL, 'ingredients': '', 'staff_contains': None}]


@st.cache_resource
def menu_lock():
    return threading.Lock()                       # one writer at a time when several people edit the menu


def load_menu():
    if 'menu_unsaved' in st.session_state:        # the server could not save: keep this session's copy
        return st.session_state.menu_unsaved
    try:
        data = json.loads(MENU_FILE.read_text(encoding='utf-8'))
        return [{'name': str(d['name']), 'ingredients': str(d.get('ingredients') or ''),
                 'staff_contains': d.get('staff_contains')} for d in data if isinstance(d, dict) and d.get('name')]
    except FileNotFoundError:
        return [dict(d) for d in DEFAULT_MENU]
    except (OSError, ValueError, KeyError, TypeError):
        return [dict(d) for d in DEFAULT_MENU]


def save_menu(menu):
    try:
        with menu_lock():
            tmp = MENU_FILE.with_suffix('.tmp')
            tmp.write_text(json.dumps(menu, ensure_ascii=False, indent=1), encoding='utf-8')
            tmp.replace(MENU_FILE)
        st.session_state.pop('menu_unsaved', None)
    except OSError:
        st.session_state.menu_unsaved = menu      # read-only server: changes last for this browser session only


def analyse_food(food):
    staff = food.get('staff_contains')
    return analyse(food['ingredients'], tuple(staff) if staff is not None else None)


# ----------------------------------------------------------------------------- sidebar: the user's allergies
with st.sidebar:
    st.header('User allergies')
    st.caption('Every food is checked against these allergies.')
    picked = st.multiselect(
        'Allergies (type to search)', KEYS, format_func=lambda k: ALLERGY_LABELS.get(k, k),   # typed words shown as typed
        placeholder='e.g. dairy, sesame, strawberry', key='allergies',
        filter_mode='contains',      # "sesame" only matches options whose name contains "sesame" (no fuzzy guesses)
        select_all=False,            # no "Select N matches" entry - Enter must never pick several allergies at once
        accept_new_options=True,     # not on the list? type it and press Enter to add it
        help='Search by name (dairy, shrimp, nuts, straw ...). Another word for an allergy, or one that is not on the '
             'list? Type it and press Enter - below the box you can see what it was understood as.')
    block_may = st.checkbox("Also block 'may contain' foods", value=True, key='block_may')
    allergies = [x for x in picked if x in KEYS]
    other = [x for x in picked if x not in KEYS]   # typed words; menu_status maps known ones ("seafood") to keys
    for word in other:                             # show the user how each typed word is used
        try:
            meaning = ', '.join(label(k) for k in parse_allergies([word]))
            st.caption(f'"{word}" → {meaning}')
        except ValueError:
            st.caption(f'"{word}" → not on the list: searched for by name in the ingredients')


def status_for(item):
    """Colour for this user, or None (+ error shown) if the allergies cannot be read."""
    try:
        return menu_status(item, allergies, block_may_contain=block_may, other_allergies=other)
    except ValueError as e:
        st.error(str(e))
        return None


def show_status(s):
    note = f"\n\n{s['note']}" if s['note'] else ''
    if s['colour'] == 'red':
        st.error(f"**NOT SAFE** - {s['reason']}. Cannot be ordered.{note}", icon='🔴')
    elif s['colour'] == 'orange':
        allowed = "Can be ordered (you allow 'may contain')." if s['can_order'] else "Blocked by your 'may contain' setting."
        st.warning(f"**MAY CONTAIN** - {s['reason']}. {allowed}{note}", icon='🟠')
    elif s['colour'] == 'grey':
        st.info(f"**CANNOT CHECK** - {s['reason']}{note}", icon='⚪')
    else:
        st.success(f'**SAFE** for this user.{note}', icon='🟢')


st.title('🍽️ Allergen checker')
st.caption("Test app: set the user's allergies on the left, then check a food or manage the menu.")
MENU = load_menu()
menu_items = {food['name']: food['ingredients'] for food in MENU}   # for the "Check one food" list
st.session_state.menu_items = menu_items                            # read by load_food() on the next rerun
tab_food, tab_menu, tab_about = st.tabs(['Check one food', 'Menu', 'About'])   # fixed names keep the open tab


# ----------------------------------------------------------------------------- tab 2: the menu (add / delete foods)
def add_food():
    name = st.session_state.new_name.strip()
    text = st.session_state.new_ingredients.strip()
    staff = list(st.session_state.new_staff) if st.session_state.new_use_staff else None
    if not name:
        st.session_state.menu_msg = ('error', 'Please give the food a name.')
        return
    menu = load_menu()
    replaced = any(f['name'].lower() == name.lower() for f in menu)
    menu = [f for f in menu if f['name'].lower() != name.lower()] + [{'name': name, 'ingredients': text,
                                                                       'staff_contains': staff}]
    save_menu(menu)
    item = analyse_food(menu[-1])
    msg = f"{'Updated' if replaced else 'Added'} **{name}**. "
    msg += ('Contains: ' + ', '.join(label(k) for k in item['contains']) + '.') if item['contains'] else \
           ('No ingredient list yet, so it shows as grey ("cannot check").' if not text else 'No allergens found.')
    if item['may_contain']:
        msg += ' May contain: ' + ', '.join(label(k) for k in item['may_contain']) + '.'
    if item['spelling']:
        msg += ' Spelling: ' + ', '.join(f'"{a}" was read as **{b}**' for a, b in item['spelling'].items()) + \
               ' - please check the ingredient list.'
    if item['needs_review']:
        msg += ' Staff review needed: ' + ' '.join(item['issues'])
    st.session_state.menu_msg = ('warning' if item['needs_review'] or item['spelling'] else 'success', msg)
    st.session_state.new_name, st.session_state.new_ingredients = '', ''          # empty the form
    st.session_state.new_use_staff, st.session_state.new_staff = False, []


def delete_food(name):
    save_menu([f for f in load_menu() if f['name'] != name])
    if st.session_state.get('food') == name:
        st.session_state.food = '-'
    st.session_state.menu_msg = ('info', f'Deleted **{name}**.')


def reset_menu():
    save_menu([dict(f) for f in DEFAULT_MENU])
    st.session_state.food = '-'
    st.session_state.menu_msg = ('info', 'The example menu is back.')


def clear_menu():
    save_menu([])
    st.session_state.food = '-'
    st.session_state.menu_msg = ('info', 'The menu is empty now.')


def upload_menu():
    up = st.session_state.get('menu_upload')
    if up is None:
        return
    try:
        table = pd.read_csv(up, keep_default_na=False).rename(columns=str.lower).rename(columns={'item': 'name'})
        menu = []
        for _, r in table.iterrows():
            if str(r.get('name', '')).strip():
                staff = str(r.get('staff_contains', '')).strip()
                menu.append({'name': str(r['name']).strip(), 'ingredients': str(r.get('ingredients', '')).strip(),
                             'staff_contains': parse_allergies(staff) if staff else None})
        save_menu(menu)
        st.session_state.food = '-'
        st.session_state.menu_msg = ('success', f'Loaded {len(menu)} foods from {up.name}.')
    except Exception as e:  # wrong file, unknown allergy name, ...
        st.session_state.menu_msg = ('error', f'Could not read {up.name}: {e}')


def status_line(s, item):
    if s['colour'] == 'red':
        return f"**{s['reason']}** - cannot be ordered"
    if s['colour'] == 'orange':
        return f"**{s['reason']}** - " + ('can be ordered (user allows)' if s['can_order'] else 'blocked')
    if s['colour'] == 'grey':
        return f"**Cannot check** - {s['reason'].lower()}"
    return '**Safe for this user**' if (allergies or other) else 'Pick allergies on the left to see if it is safe'


with tab_menu:
    msg = st.session_state.pop('menu_msg', None)
    if msg:
        getattr(st, msg[0])(msg[1])
    if 'menu_unsaved' in st.session_state:
        st.warning('The server could not save the menu, so changes only last until you close this page.')

    with st.form('add_food_form'):
        st.markdown('**Add a food to the menu** (a food with the same name is replaced)')
        st.text_input('Name', key='new_name', placeholder='e.g. Lentil soup')
        st.text_area('Ingredients (English)', key='new_ingredients', height=80,
                     placeholder='e.g. Red lentils, onion, butter, cumin, salt')
        c1, c2 = st.columns([1, 3])
        c1.checkbox('Staff declare allergens', key='new_use_staff',
                    help='Optional: tick this and choose the allergens the staff say the food has. If they do not '
                         'match what the model finds, the food is held for review (grey).')
        c2.multiselect('Allergens declared by staff', KEYS, format_func=lambda k: ALLERGY_LABELS[k], key='new_staff',
                       filter_mode='contains', select_all=False, label_visibility='collapsed',
                       placeholder='Allergens declared by staff (optional)')
        st.form_submit_button('➕ Add to menu', type='primary', on_click=add_food)

    st.markdown(f"**The menu: {len(MENU)} foods**, each checked against the user's allergies on the left")
    if not MENU:
        st.info('The menu is empty. Add a food above, or bring back the example menu below.')
    for food in MENU:
        item = analyse_food(food)
        s = status_for(item)
        if s is None:
            break
        with st.container(border=True):
            left, right = st.columns([8, 1], vertical_alignment='center')
            with left:
                icon = ICON[s['colour']] if (allergies or other) else '🍽️'      # no allergies picked: no colour
                st.markdown(f"{icon} **{food['name']}** · {status_line(s, item)}")
                details = [f"Contains: {', '.join(label(k) for k in item['contains']) or 'none of the listed allergens'}"]
                if item['may_contain']:
                    details.append(f"May contain: {', '.join(label(k) for k in item['may_contain'])}")
                if item['spelling']:
                    details.append('Spelling: ' + ', '.join(f'{a} → {b}' for a, b in item['spelling'].items()))
                st.caption(' · '.join(details) + f"  \nIngredients: {food['ingredients'] or '(none yet)'}")
                if s['note']:
                    st.caption(s['note'])
            right.button('🗑️ Delete', key=f"delete::{food['name']}", on_click=delete_food, args=(food['name'],),
                         use_container_width=True, help=f"Remove {food['name']} from the menu")

    with st.expander('Back up or reset the menu'):
        backup = pd.DataFrame([{'name': f['name'], 'ingredients': f['ingredients'],
                                'staff_contains': '; '.join(f['staff_contains'] or [])} for f in MENU],
                              columns=['name', 'ingredients', 'staff_contains'])
        st.download_button('⬇️ Download the menu (CSV)', backup.to_csv(index=False).encode('utf-8'),
                           file_name='menu.csv', mime='text/csv')
        st.file_uploader('Upload a menu (CSV with columns name, ingredients)', type='csv', key='menu_upload',
                         on_change=upload_menu)
        c1, c2 = st.columns(2)
        c1.button('↩️ Bring back the example menu', on_click=reset_menu)
        c2.button('🗑️ Delete all foods', on_click=clear_menu)

# ----------------------------------------------------------------------------- tab 1: one food
with tab_food:
    def load_food():
        foods = st.session_state.get('menu_items', {})
        if st.session_state.food in foods:
            st.session_state.ingredients = foods[st.session_state.food]

    st.selectbox('Load a food from the menu', ['-'] + list(menu_items), key='food', on_change=load_food,
                 help='Every food in "Menu view" is listed here, including foods you add there.')
    ingredients = st.text_area('Ingredient list (English)', key='ingredients', height=110,
                               placeholder='e.g. Chickpeas, tahini, lemon juice, garlic, olive oil, salt')
    with st.expander('Staff view (optional): test the staff-declaration cross-check'):
        use_staff = st.checkbox('Staff declared allergens for this item', key='use_staff')
        staff = st.multiselect('Allergens declared by staff', KEYS, format_func=lambda k: ALLERGY_LABELS[k],
                               disabled=not use_staff, key='staff', filter_mode='contains', select_all=False)

    if not ingredients.strip():
        st.info('Type an ingredient list or load a food from the menu.')
    else:
        item = analyse(ingredients, tuple(staff) if use_staff else None)
        result = status_for(item)
        if result:
            show_status(result)
            if not allergies and not other:
                st.caption('No allergies selected, so every food is safe for this user. Add allergies on the left.')
        if item.get('spelling'):
            st.info('✏️ **Spelling:** ' + ', '.join(f'"{typed}" was read as **{read}**'
                                                   for typed, read in item['spelling'].items()) +
                    '. Staff should correct the ingredient list.')
        if item['needs_review']:
            st.warning('**Staff review needed** (staff and model disagree):\n\n' +
                       '\n'.join(f'- {issue}' for issue in item['issues']))
        col1, col2 = st.columns(2)
        col1.markdown('**Contains**: ' + (', '.join(label(k) for k in item['contains']) or 'none of the listed allergens'))
        col2.markdown('**May contain**: ' + (', '.join(label(k) for k in item['may_contain']) or '-'))
        if item['evidence']:
            st.markdown('**Why** (words found in the ingredients):')
            st.dataframe(pd.DataFrame([{'allergen': label(k), 'found because of': ', '.join(v)}
                                       for k, v in item['evidence'].items()]), hide_index=True)

# ----------------------------------------------------------------------------- tab 3: about
with tab_about:
    st.markdown(f'''
**What it does.** It detects the **14 EU allergens** with a machine-learning model (TF-IDF + logistic regression)
plus a word-list safety net, and **21 single foods** (strawberry, apple, kiwi, citrus, chickpea, ...) by name.
Short menu words get their usual recipe ("bread" → gluten, "mayo" → eggs) unless the recipe is listed, and simple
typos are read correctly ("mlk" → milk).

| colour | meaning | can order? |
|---|---|---|
| 🔴 red | contains one of the user's allergens | no |
| 🟠 orange | "may contain" one of the user's allergens | no, unless "block 'may contain'" is unticked |
| ⚪ grey | no ingredient list, or waiting for a staff review | no |
| 🟢 safe | none of the above | yes |

**How good is it?** On 103,717 test products from Open Food Facts (not used for training) it catches **98.1%** of
allergens in normal mode and **99.1%** with "block 'may contain'" on, at **99.0%** accuracy. Most misses are
allergens that are not written in the ingredient list. On 1,364 brand-new products added after the model was built,
it catches **99.5%** with "block 'may contain'" on. When typos hide an allergen word, it still finds **87%** of them.

**Limits.** English ingredient lists only. Allergens that are not written down, or are hidden under another
name (e.g. corn syrup listed as "glucose syrup"), cannot be found. A gluten-free or egg-free version of a menu
word must be named ("rice noodles") or list its recipe. Only one typo per word is fixed, never in the first letter.

Model file: `{MODEL_PATH.name}` · created {BUNDLE.get('created', '?')} · scikit-learn {BUNDLE.get('versions', {}).get('sklearn', '?')}
''')

st.divider()
st.caption('Testing tool only. Not a medical device.')
