"""California Dream Predictor — California Housing Regression Pipeline."""

from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from lib.theme import init_lab_shell

st.set_page_config(page_title="California Dream Predictor — Housing", page_icon="🏡", layout="wide")
lang = init_lab_shell()

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "housing"
OCEAN_OPTIONS = ["INLAND", "<1H OCEAN", "NEAR BAY", "NEAR OCEAN", "ISLAND"]
COLUMNS_ORDER = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
]


@st.cache_resource
def load_housing_model():
    return joblib.load(ARTIFACTS_DIR / "housing_regression_model.pkl")


st.markdown('<span class="dreamcore-badge">CALIFORNIA DREAM PREDICTOR // HOUSING REGRESSION</span>', unsafe_allow_html=True)
st.title("California Dream Predictor")

try:
    model = load_housing_model()
except Exception as exc:
    st.error(f"Erro ao carregar pipeline de regressão: {exc}" if lang == "pt" else f"Failed to load regression pipeline: {exc}")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("R² (Teste)" if lang == "pt" else "R² (Test)", "0.8196")
m2.metric("MSE (Teste)" if lang == "pt" else "MSE (Test)", "2.35e9")
m3.metric("RMSE (Teste)" if lang == "pt" else "RMSE (Test)", "$48,495")
m4.metric("Amostras Teste" if lang == "pt" else "Test Samples", "4,128")

col_form, col_map = st.columns([1.1, 1], gap="large")

with col_form:
    c1, c2 = st.columns(2)
    latitude = c1.slider("Latitude (CA)", 32.5, 42.0, 37.88, 0.05)
    longitude = c2.slider("Longitude (CA)", -124.3, -114.3, -122.23, 0.05)
    housing_median_age = c1.slider("Idade mediana (anos)" if lang == "pt" else "Median age (years)", 1, 52, 30)
    median_income = c2.slider("Renda mediana (×$10k)" if lang == "pt" else "Median income (×$10k)", 0.5, 15.0, 6.2, 0.1)
    total_rooms = c1.number_input("Total de cômodos" if lang == "pt" else "Total rooms", min_value=10, max_value=40000, value=1800)
    total_bedrooms = c2.number_input("Total de quartos" if lang == "pt" else "Total bedrooms", min_value=1, max_value=10000, value=320)
    population = c1.number_input("População do bloco" if lang == "pt" else "Block population", min_value=5, max_value=40000, value=850)
    households = c2.number_input("Domicílios" if lang == "pt" else "Households", min_value=1, max_value=10000, value=300)
    ocean_proximity = st.selectbox("Proximidade do oceano" if lang == "pt" else "Ocean proximity", OCEAN_OPTIONS, index=2)

    if total_bedrooms > total_rooms:
        st.warning(
            "Total de quartos não pode exceder o total de cômodos."
            if lang == "pt"
            else "Total bedrooms cannot exceed total rooms."
        )
    else:
        row = {
            "longitude": float(longitude),
            "latitude": float(latitude),
            "housing_median_age": float(housing_median_age),
            "total_rooms": float(total_rooms),
            "total_bedrooms": float(total_bedrooms),
            "population": float(population),
            "households": float(households),
            "median_income": float(median_income),
            "ocean_proximity": ocean_proximity,
            "rooms_per_household": float(total_rooms) / float(households),
            "bedrooms_per_room": float(total_bedrooms) / float(total_rooms),
            "population_per_household": float(population) / float(households),
        }
        df = pd.DataFrame([row], columns=COLUMNS_ORDER)
        pred = float(model.predict(df)[0])
        st.success(
            f"Valor mediano estimado (censo CA 1990): **${pred:,.2f}**"
            if lang == "pt"
            else f"Estimated median house value (1990 CA census): **${pred:,.2f}**"
        )

with col_map:
    st.subheader("Localização na Califórnia" if lang == "pt" else "Location in California")
    map_df = pd.DataFrame([{"lat": latitude, "lon": longitude}])
    st.map(map_df, zoom=6)
    st.caption(
        "Coordenadas validadas para o território da Califórnia."
        if lang == "pt"
        else "Coordinates validated within California bounds."
    )

with st.expander("Model Card, explicação técnica e limitações" if lang == "pt" else "Model Card, technical notes and limitations"):
    st.markdown(
        """
        - **Explicação simples:** Estima o valor mediano de imóveis de um bairro na Califórnia combinando localização geográfica, renda média, porte dos imóveis e distância do litoral.
        - **Pipeline real preservado:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OrdinalEncoder`) + `RandomForestRegressor(max_depth=15, min_samples_leaf=5, n_estimators=100)`.
        - **Limitações:** Dados históricos do censo de 1990 com teto artificial em `$500,001`; diferença entre R² treino (`0.9076`) e teste (`0.8196`) indica leve overfitting. Não utilizar para avaliação imobiliária real.
        """
        if lang == "pt"
        else """
        - **Simple explanation:** Estimates median neighborhood housing value in California from coordinates, income, dwelling size, and ocean proximity.
        - **Preserved real pipeline:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OrdinalEncoder`) + `RandomForestRegressor(max_depth=15, min_samples_leaf=5, n_estimators=100)`.
        - **Limitations:** 1990 census baseline capped at `$500,001`; train (`0.9076`) vs test (`0.8196`) R² gap reflects mild overfitting. Educational demo only.
        """
    )
