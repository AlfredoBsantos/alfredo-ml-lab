"""Data Greenhouse — Iris Classifier (KNN + MLP Neural Network)."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from lib.theme import init_lab_shell

st.set_page_config(page_title="Data Greenhouse — Iris Classifier", page_icon="🌿", layout="wide")
lang = init_lab_shell()

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "iris"
CLASS_LABELS = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]


@st.cache_resource
def load_iris_artifacts():
    knn = joblib.load(ARTIFACTS_DIR / "model-knn.pkl")
    mlp = joblib.load(ARTIFACTS_DIR / "model-mlp.pkl")
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return knn, mlp, metrics


st.markdown('<span class="dreamcore-badge">DATA GREENHOUSE // IRIS CLASSIFIER</span>', unsafe_allow_html=True)
st.title("Data Greenhouse — Iris Classifier")

try:
    knn_model, mlp_model, metrics = load_iris_artifacts()
except Exception as exc:
    st.error(f"Erro ao carregar modelos Iris: {exc}" if lang == "pt" else f"Failed to load Iris models: {exc}")
    st.stop()

col_controls, col_viz = st.columns([1, 1.3], gap="large")

with col_controls:
    petal_length = st.slider(
        "Comprimento da pétala (cm)" if lang == "pt" else "Petal length (cm)",
        1.0, 6.9, 4.3, 0.1,
    )
    petal_width = st.slider(
        "Largura da pétala (cm)" if lang == "pt" else "Petal width (cm)",
        0.1, 2.5, 1.3, 0.1,
    )
    model_opt = st.radio(
        "Classificador" if lang == "pt" else "Classifier",
        ["KNN (k=5)", "Rede Neural (MLP)" if lang == "pt" else "Neural Network (MLP)"],
        horizontal=True,
    )

    active_key = "knn" if model_opt.startswith("KNN") else "neural_network"
    active_model = knn_model if active_key == "knn" else mlp_model
    sample = pd.DataFrame([[petal_length, petal_width]], columns=["petal.length", "petal.width"])

    probs = active_model.predict_proba(sample)[0]
    pred_idx = int(np.argmax(probs))

    st.success(
        f"Espécie prevista: **{CLASS_LABELS[pred_idx]}** ({probs[pred_idx] * 100:.1f}%)"
        if lang == "pt"
        else f"Predicted species: **{CLASS_LABELS[pred_idx]}** ({probs[pred_idx] * 100:.1f}%)"
    )

    prob_df = pd.DataFrame(
        {"Classe" if lang == "pt" else "Class": CLASS_LABELS, "Prob": probs}
    )
    fig_prob = px.bar(
        prob_df,
        x="Classe" if lang == "pt" else "Class",
        y="Prob",
        range_y=[0, 1],
        text_auto=".1%",
        color_discrete_sequence=["#38BDF8"],
        template="plotly_dark",
        title="Probabilidades por classe" if lang == "pt" else "Class probabilities",
    )
    fig_prob.update_layout(height=290, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)")
    st.plotly_chart(fig_prob, use_container_width=True)

with col_viz:
    m = metrics["models"][active_key]
    st.subheader(
        f"Métricas reais (teste estratificado, n={metrics['test_samples']})"
        if lang == "pt"
        else f"Real test metrics (stratified split, n={metrics['test_samples']})"
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
    m2.metric("Precision", f"{m['precision_macro'] * 100:.1f}%")
    m3.metric("Recall", f"{m['recall_macro'] * 100:.1f}%")
    m4.metric("F1-Macro", f"{m['f1_macro'] * 100:.1f}%")

    fig_cm = px.imshow(
        np.array(m["confusion_matrix"]),
        x=CLASS_LABELS,
        y=CLASS_LABELS,
        text_auto=True,
        color_continuous_scale="Tealgrn",
        template="plotly_dark",
        title="Matriz de Confusão" if lang == "pt" else "Confusion Matrix",
    )
    fig_cm.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_cm, use_container_width=True)

with st.expander("Explicação simples, técnica e limitações" if lang == "pt" else "Simple & technical explanation and limitations"):
    st.markdown(
        """
        - **Explicação simples:** Ajustando o comprimento e a largura da pétala, o modelo estima a qual das 3 espécies de flor Iris a amostra pertence e mostra o grau de confiança de cada classe.
        - **Explicação técnica:** Dois pipelines `StandardScaler + KNeighborsClassifier(k=5)` e `StandardScaler + MLPClassifier(16, 8)` treinados com split estratificado 80/20 (120 treino / 30 teste) sobre `iris.csv`.
        - **Limitações:** Dataset pequeno (150 amostras) e apenas 2 features de pétala; há sobreposição natural entre *Versicolor* e *Virginica* na fronteira de decisão.
        """
        if lang == "pt"
        else """
        - **Simple explanation:** Adjusting petal length and width estimates which of the 3 Iris species the sample belongs to along with class confidence scores.
        - **Technical explanation:** Two pipelines (`StandardScaler + KNeighborsClassifier(k=5)` and `StandardScaler + MLPClassifier(16, 8)`) trained on an 80/20 stratified split (120 train / 30 test) of `iris.csv`.
        - **Limitations:** Small benchmark dataset (150 rows) using 2 petal features; natural class overlap exists between *Versicolor* and *Virginica*.
        """
    )
