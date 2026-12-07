"""Shared Tech Dreamcore styling and PT-BR / EN language selector for Alfredo ML Lab."""

from __future__ import annotations

import streamlit as st

DREAMCORE_CSS = """
<style>
  .stApp {
    background: radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.08), transparent 40%),
                radial-gradient(circle at 85% 20%, rgba(139, 92, 246, 0.08), transparent 45%),
                #080D1A;
  }
  .dreamcore-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-family: monospace;
    font-size: 12px;
    letter-spacing: 0.06em;
    border: 1px solid rgba(56, 189, 248, 0.35);
    background: rgba(15, 23, 42, 0.85);
    color: #7DD3FC;
    margin-bottom: 8px;
  }
  .dreamcore-card {
    border: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(15, 23, 42, 0.72);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
  }
</style>
"""


def init_lab_shell() -> str:
    """Inject Tech Dreamcore theme CSS and render sidebar language toggle ('pt' or 'en')."""
    st.markdown(DREAMCORE_CSS, unsafe_allow_html=True)
    if "lang" not in st.session_state:
        st.session_state["lang"] = "pt"

    with st.sidebar:
        st.markdown("### Alfredo’s Software · ML Lab")
        choice = st.radio(
            "Idioma / Language",
            options=["PT-BR", "EN"],
            index=0 if st.session_state["lang"] == "pt" else 1,
            horizontal=True,
        )
        st.session_state["lang"] = "pt" if choice == "PT-BR" else "en"
        st.divider()
        st.caption(
            "Modelos reais treinados em datasets públicos/históricos. "
            "Sem transações financeiras ou métricas inventadas."
            if st.session_state["lang"] == "pt"
            else "Real models trained on public/historical datasets. "
            "No live financial transactions or fabricated metrics."
        )
        st.markdown("[GitHub](https://github.com/AlfredoBsantos/alfredo-ml-lab) · [Portfolio](https://alfredobsantos.github.io/)")

    return st.session_state["lang"]
