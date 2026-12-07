# Alfredo ML Lab — Tech Dreamcore Multipágina (Streamlit)

Aplicação **Streamlit** multipágina que reúne três laboratórios interativos de Machine Learning com métricas reais, controles interativos, tema dark *Tech Dreamcore* e suporte bilíngue **PT-BR / EN**.

- **Portfólio:** https://alfredobsantos.github.io/#ml-lab
- **Deploy Streamlit Community Cloud (1 clique):** https://share.streamlit.io/deploy?repository=AlfredoBsantos/alfredo-ml-lab&branch=main&mainModule=app.py

## Páginas

1. **Data Greenhouse (`pages/1_Data_Greenhouse.py`) — Iris Classifier**
   - KNN (`k=5`, Accuracy `93.3%`) e Rede Neural (`MLPClassifier`, Accuracy `90.0%`), probabilidades por classe e matriz de confusão (split estratificado 80/20, `n=30` teste).
2. **California Dream Predictor (`pages/2_California_Dream_Predictor.py`) — California Housing**
   - Pipeline real preservado (`ColumnTransformer + RandomForestRegressor`, R² teste `0.8196`, MSE `2,351,733,581.89`, RMSE `~$48,495`) com mapa interativo da Califórnia e validação de entradas.
3. **Blockchain Night Terminal (`pages/3_Blockchain_Night_Terminal.py`) — Ethereum Anomaly Explorer**
   - `IsolationForest` sobre schema unificado de 4 features (`value`, `gas_limit`, `priority_fee`, `input_data_size`) e amostra histórica pública de 1.200 transações (modo 100% somente leitura, sem operações financeiras reais).

## Execução Local e Testes

```bash
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

## Incorporação no Portfólio

O portfólio incorpora cada demonstração somente após clique do usuário, utilizando:

```text
?embed=true&embed_options=dark_theme
```
