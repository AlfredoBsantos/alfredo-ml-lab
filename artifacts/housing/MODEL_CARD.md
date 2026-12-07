# Model Card — California Housing Price Predictor (`Questao2_Housing`)

## Visão Geral
- **Tarefa:** Regressão tabular supervisionada (`median_house_value` em USD).
- **Pipeline Real:** `ColumnTransformer` (`SimpleImputer(mean)` + `StandardScaler` em 11 features numéricas; `OrdinalEncoder` em `ocean_proximity` com ordem `['INLAND', '<1H OCEAN', 'NEAR BAY', 'NEAR OCEAN', 'ISLAND']`) + `RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=42)`.
- **Dataset:** California Housing (`housing.csv`, 20.640 registros, censo de 1990 — split estratificado 80/20 por `income_cat`: `16.512` treino / `4.128` teste).

## Métricas Reais de Avaliação (Conjunto de Teste)
- **MSE (Teste):** `2,351,733,581.89`
- **RMSE (Teste):** `~$48,494.68`
- **R² (Teste):** `0.8196`
- **R² (Treino):** `0.9076` (diferença treino/teste evidencia leve overfitting característico de florestas aleatórias)

## Features Esperadas
- Originais: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, `ocean_proximity`
- Derivadas: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`

## Limitações Conhecidas
1. **Defasagem temporal:** os dados refletem valores imobiliários da Califórnia de 1990, não preços atuais de mercado.
2. **Teto artificial (capping):** o alvo possui truncamento em `$500,001`, o que limita predições em imóveis de altíssimo padrão.
3. **Escopo geográfico:** o modelo foi treinado apenas para coordenadas da Califórnia (`latitude` ~32.5–42.0, `longitude` ~-124.5 a -114.0).
4. **Uso recomendado:** fins educacionais, portfólio técnico e demonstração de pipeline de ML; **não** deve ser utilizado para avaliações imobiliárias reais.
