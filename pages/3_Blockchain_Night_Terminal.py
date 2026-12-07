"""Blockchain Night Terminal — Ethereum Anomaly Explorer (Read-Only)."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from lib.theme import init_lab_shell
from artifacts.ethereum.schema import FEATURE_COLUMNS, build_feature_frame

st.set_page_config(page_title="Blockchain Night Terminal — Ethereum Anomaly Explorer", page_icon="🛰️", layout="wide")
lang = init_lab_shell()

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "ethereum"


@st.cache_resource
def load_ethereum_artifacts():
    model = joblib.load(ARTIFACTS_DIR / "anomaly_model.joblib")
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (ARTIFACTS_DIR / "demo_transactions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = build_feature_frame(records)
    df["anomaly_score"] = model.decision_function(df[FEATURE_COLUMNS])
    df["status"] = np.where(model.predict(df[FEATURE_COLUMNS]) == -1, "Anomaly", "Normal")
    return model, metrics, df


st.markdown('<span class="dreamcore-badge">BLOCKCHAIN NIGHT TERMINAL // ETHEREUM ANOMALY EXPLORER</span>', unsafe_allow_html=True)
st.title("Blockchain Night Terminal")
st.info(
    "Modo somente leitura com amostra histórica pública (1.200 registros) e entradas sintéticas. "
    "Nenhuma transação real, flash loan ou operação com carteira é executada."
    if lang == "pt"
    else "Read-only explorer using a public historical sample (1,200 records) and synthetic inputs. "
    "No real transactions, flash loans, or wallet operations are executed."
)

try:
    model, metrics, sample_df = load_ethereum_artifacts()
except Exception as exc:
    st.error(f"Erro ao carregar modelo Ethereum: {exc}" if lang == "pt" else f"Failed to load Ethereum model: {exc}")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Amostras Públicas" if lang == "pt" else "Public Samples", str(metrics["n_samples"]))
m2.metric("Anomalias (5%)" if lang == "pt" else "Anomalies (5%)", str(metrics["anomalies_detected"]))
m3.metric("Score Mediano" if lang == "pt" else "Median Score", f"{metrics['score_median']:.4f}")
m4.metric("Schema Unificado" if lang == "pt" else "Unified Schema", "4 features")

col_sim, col_chart = st.columns([1, 1.35], gap="large")

with col_sim:
    st.subheader("Simular transação sintética" if lang == "pt" else "Simulate synthetic transaction")
    value_eth = st.number_input("Value (ETH)", min_value=0.0, max_value=1000.0, value=0.25, step=0.05)
    gas_limit = st.slider("Gas Limit", 21000, 2000000, 325000, 5000)
    priority_fee = st.slider("Priority Fee (Gwei)", 0.0, 150.0, 4.5, 0.5)
    input_data_size = st.slider("Input Data Size (chars)", 0, 5000, 520, 20)

    payload_df = build_feature_frame(
        [
            {
                "value": value_eth,
                "gas_limit": gas_limit,
                "priority_fee": priority_fee,
                "input_data_size": input_data_size,
            }
        ]
    )
    pred = int(model.predict(payload_df)[0])
    score = float(model.decision_function(payload_df)[0])

    if pred == -1:
        st.warning(
            f"Classificação: **ANOMALIA DETECTADA** (score={score:.4f})"
            if lang == "pt"
            else f"Classification: **ANOMALY DETECTED** (score={score:.4f})"
        )
    else:
        st.success(
            f"Classificação: **PADRÃO NORMAL** (score={score:.4f})"
            if lang == "pt"
            else f"Classification: **NORMAL PATTERN** (score={score:.4f})"
        )

with col_chart:
    fig = px.scatter(
        sample_df,
        x="gas_limit",
        y="priority_fee",
        color="status",
        color_discrete_map={"Normal": "#38BDF8", "Anomaly": "#F43F5E"},
        hover_data=["value", "input_data_size", "anomaly_score"],
        template="plotly_dark",
        title="Distribuição Gas Limit × Priority Fee (Amostra Histórica Pública)"
        if lang == "pt"
        else "Gas Limit × Priority Fee Distribution (Public Historical Sample)",
    )
    fig.update_layout(height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)")
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Arquitetura (7 fases), explicação técnica e limitações" if lang == "pt" else "Architecture (7 phases), technical notes and limitations"):
    st.markdown(
        """
        - **Explicação simples:** Analisa características públicas de transações Ethereum (valor, limite de gás, taxa de prioridade e tamanho do payload) para destacar comportamentos fora do padrão estatístico.
        - **Explicação técnica:** `Pipeline(StandardScaler + IsolationForest(n_estimators=200, contamination=0.05))` usando schema único (`value`, `gas_limit`, `priority_fee`, `input_data_size`) compartilhado entre treinamento e API.
        - **Limitações:** Aprendizado não supervisionado sem rótulos de ground truth; uma anomalia estatística não implica necessariamente fraude ou oportunidade financeira.
        """
        if lang == "pt"
        else """
        - **Simple explanation:** Inspects public Ethereum transaction features (value, gas limit, priority fee, and calldata size) to flag statistically unusual behavior.
        - **Technical explanation:** `Pipeline(StandardScaler + IsolationForest(n_estimators=200, contamination=0.05))` sharing a unified 4-feature schema (`value`, `gas_limit`, `priority_fee`, `input_data_size`) between training and inference API.
        - **Limitations:** Unsupervised learning without ground-truth labels; statistical outliers do not imply fraud or trading profitability.
        """
    )
