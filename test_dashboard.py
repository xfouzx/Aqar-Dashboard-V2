"""Headless functional smoke test. Run: python test_dashboard.py
For a different data file, set AQAR_DATA_PATH before running.
"""
from pathlib import Path
import os
from streamlit.testing.v1 import AppTest

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('AQAR_DATA_PATH', BASE / 'aqar_fm_listings_cleaned.csv'))
assert DATA.is_file(), f'Missing CSV: {DATA}'
os.environ['AQAR_DATA_PATH'] = str(DATA.resolve())
at = AppTest.from_file(str(BASE / 'app.py'), default_timeout=300).run(timeout=300)

def check(name, charts=None):
    assert not at.exception, f'{name}: {[str(x.value) for x in at.exception]}'
    assert not at.error, f'{name}: {[x.value for x in at.error]}'
    count = len(at.get('plotly_chart'))
    if charts is not None:
        assert count >= charts, f'{name}: expected >= {charts} charts, found {count}'
    print(f'PASS {name}: {count} charts', flush=True)

def page(name):
    at.sidebar.radio[0].set_value(name).run(timeout=300)

check('Overview', 3)
for name, minimum in [('Data Preparation', 1), ('Market Explorer', 1), ('Model Results', 4),
                      ('Price Predictor', 0), ('Classification', 0), ('Clustering', 3), ('Insights', 5)]:
    page(name)
    check(name, minimum)
    if name in ('Price Predictor','Classification'):
        at.button[0].click().run(timeout=300)
        check(name + ' action')

# Filter interactions, including empty scope handling and restoration.
at.multiselect(key='insight_types').set_value(['Apartment']).run(timeout=300)
check('Insights: Apartment filter')
at.multiselect(key='insight_types').set_value([]).run(timeout=300)
assert not at.exception and any('No listings match' in x.value for x in at.warning)
print('PASS Insights: empty selection handled',flush=True)
at.multiselect(key='insight_types').set_value(['Apartment','Villa','Floor']).run(timeout=300)
check('Insights: restored selection', 5)
city_widget = at.selectbox(key='insight_city')
if len(city_widget.options) > 1:
    city_widget.set_value(city_widget.options[1]).run(timeout=300)
    check('Insights: city filter')
    at.select_slider(key='insight_min_n').set_value(50).run(timeout=300)
    check('Insights: higher sample-size threshold')
print('All headless UI checks passed.',flush=True)
