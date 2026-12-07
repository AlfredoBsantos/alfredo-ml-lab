"""Alfredo ML Lab — Multipágina Streamlit (Tech Dreamcore)."""

from __future__ import annotations

import streamlit as st
from lib.theme import init_lab_shell

st.set_page_config(
    page_title="Alfredo ML Lab — Tech Dreamcore",
    page_icon="🧪",
    layout="wide",
)

lang = init_lab_shell()

st.markdown('<span class="dreamcore-badge">ALFREDO’S SOFTWARE // ML LAB</span>', unsafe_allow_html=True)
st.title("Alfredo ML Lab" if lang == "en" else "Alfredo ML Lab — Laboratório Interativo")
st.write(
    "Explore três demonstrações reais de Machine Learning com métricas auditadas, "
    "controles interativos e visualizações próprias."
    if lang == "pt"
    else "Explore three live Machine Learning demonstrations with real audited metrics, "
    "interactive controls, and custom visualizations."
)

c1, c2, c3 = st.columns(3, gap="medium")

with c1:
    st.markdown(
        f"""
        <div class="dreamcore-card">
          <h4>🌿 Data Greenhouse</h4>
          <p style="font-size: 0.9rem; color: #CBD5E1;">
            {"Classificador Iris com KNN e Rede Neural (MLP), probabilidades por classe e matriz de confusão."
             if lang == "pt" else
             "Iris species classifier with KNN and Neural Network (MLP), class probabilities, and confusion matrix."}
          </p>
          <p style="font-family: monospace; font-size: 0.8rem; color: #38BDF8;">KNN 93.3% · MLP 90.0%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Data_Greenhouse.py", label="Abrir Data Greenhouse" if lang == "pt" else "Open Data Greenhouse")

with c2:
    st.markdown(
        f"""
        <div class="dreamcore-card">
          <h4>🏡 California Dream Predictor</h4>
          <p style="font-size: 0.9rem; color: #CBD5E1;">
            {"Pipeline real de regressão (ColumnTransformer + RandomForestRegressor) com mapa da Califórnia, MSE e R²."
             if lang == "pt" else
             "Real regression pipeline (ColumnTransformer + RandomForestRegressor) with California map, MSE, and R²."}
          </p>
          <p style="font-family: monospace; font-size: 0.8rem; color: #A78BFA;">R² 0.8196 · RMSE ~$48.5k</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_California_Dream_Predictor.py", label="Abrir California Dream Predictor" if lang == "pt" else "Open California Dream Predictor")

with c3:
    st.markdown(
        f"""
        <div class="dreamcore-card">
          <h4>🛰️ Blockchain Night Terminal</h4>
          <p style="font-size: 0.9rem; color: #CBD5E1;">
            {"Ethereum Anomaly Explorer com Isolation Forest, schema unificado de 4 features e amostra histórica pública."
             if lang == "pt" else
             "Ethereum Anomaly Explorer with Isolation Forest, unified 4-feature schema, and public historical sample."}
          </p>
          <p style="font-family: monospace; font-size: 0.8rem; color: #34D399;">Isolation Forest · Read-Only</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_Blockchain_Night_Terminal.py", label="Abrir Blockchain Night Terminal" if lang == "pt" else "Open Blockchain Night Terminal")
