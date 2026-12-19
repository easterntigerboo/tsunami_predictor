import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title='Earthquake–Tsunami Classifier', page_icon='🌊', layout='centered')
FEATURES = ['magnitude', 'depth', 'latitude', 'longitude', 'nst', 'dmin']
MODEL_PATH = Path(__file__).resolve().parent / 'tsunami_model.pkl'

@st.cache_resource
def load_model():
    # Only load a trusted model that you saved yourself.
    with MODEL_PATH.open('rb') as file:
        return pickle.load(file)

st.title('🌊 Earthquake–Tsunami Classifier')
st.caption('Random Forest | Six-feature machine learning project')
st.warning('Educational demonstration only. Not an official tsunami warning system. Never use this app for evacuation or safety decisions; follow official alerts.')
try:
    model = load_model()
    columns = list(getattr(model, 'feature_names_in_', FEATURES))
    if set(columns) != set(FEATURES) or len(columns) != 6 or getattr(model, 'n_features_in_', 6) != 6:
        raise ValueError('The saved model must use the six expected features.')
    if set(model.classes_) != {0, 1}:
        raise ValueError('Expected binary class labels 0 and 1.')
except Exception as exc:
    st.error(f'Unable to load the model: {exc}')
    st.info('Place your trusted tsunami_model.pkl beside app.py and use the same scikit-learn version as your training notebook.')
    st.stop()

with st.form('earthquake_inputs'):
    left, right = st.columns(2)
    with left:
        magnitude = st.number_input('Magnitude', min_value=0.0, max_value=10.0, value=7.2, step=0.1)
        latitude = st.number_input('Latitude (degrees)', min_value=-90.0, max_value=90.0, value=-6.5, format='%.4f')
        nst = st.number_input('Seismic stations (nst)', min_value=0, value=50, step=1)
    with right:
        depth = st.number_input('Depth (km)', min_value=0.0, value=25.0, step=1.0)
        longitude = st.number_input('Longitude (degrees)', min_value=-180.0, max_value=180.0, value=130.5, format='%.4f')
        dmin = st.number_input('Nearest station distance (degrees)', min_value=0.0, max_value=180.0, value=2.5, format='%.4f')
    submitted = st.form_submit_button('Predict classification', type='primary')

if submitted:
    if nst == 0 or dmin == 0:
        st.warning('Zero station values may represent missing information. Verify the input before interpreting the result.')
    if magnitude < 6.5:
        st.warning('Magnitude is below the range observed in the earlier project plots; this may be outside the training distribution.')
    row = pd.DataFrame([dict(zip(FEATURES, [magnitude, depth, latitude, longitude, nst, dmin]))])[columns]
    try:
        prediction = int(model.predict(row)[0])
        probabilities = dict(zip(model.classes_, model.predict_proba(row)[0]))
        st.subheader('Classification result')
        st.write('**Class 1 — Tsunami label**' if prediction == 1 else '**Class 0 — No tsunami label**')
        for label, name in [(0, 'Class 0'), (1, 'Class 1')]:
            p = float(probabilities[label])
            st.write(f'{name} model score: {p:.2%}')
            st.progress(p)
        st.caption('These are uncalibrated model estimates, not real-world tsunami risk probabilities. Class labels follow the assumed dataset encoding, which must be verified.')
        with st.expander('View input data'):
            st.dataframe(row, hide_index=True)
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
