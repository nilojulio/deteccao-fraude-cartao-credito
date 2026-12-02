# Detecção de Fraude em Transações de Cartão de Crédito

Projeto do desafio **"Detecção de Anomalias em Transações em Python"**, da trilha **Bradesco – Agentes de IA do Zero à Prática** ([DIO](https://www.dio.me/)), seguindo o caminho apresentado pela Expert Isadora nas aulas.

📓 Notebook: [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb). As saídas ficam salvas no notebook, com tabelas e curvas.

## 1. O problema

A base tem **284.807 transações** reais de cartão de crédito, e só **492 delas (0,17%) são fraude**.

- `Time`: momento da transação, `Amount`: valor, `Class`: resposta (1 = fraude, 0 = normal)
- `V1` a `V28`: variáveis transformadas por PCA para proteger a privacidade

**Por que o desbalanceamento muda a avaliação:** um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia** e não encontra nenhuma fraude. Por isso a acurácia não serve aqui, e os modelos são comparados pela **classe de fraude**:

| Métrica | O que mede |
|---|---|
| **Recall** | De todas as fraudes reais, quantas o modelo encontrou |
| **Precisão** | De tudo o que foi marcado como fraude, quanto era fraude mesmo |
| **F1** | Equilíbrio entre recall e precisão |
| **PR AUC** | Área sob a curva Precisão × Recall, a curva mais útil em base desbalanceada |

## 2. Preparação dos dados

- Leitura direta do link do desafio com `pd.read_csv`. O arquivo (mais de 100 MB) **não** está no repositório;
- Conferência de valores ausentes (nenhum) e da proporção de classes com `value_counts(normalize=True)`;
- `Amount` transformado com **`np.log1p`**, porque o valor é muito assimétrico;
- Separação treino/teste (70/30) com **`stratify=y`**, mantendo a proporção de fraudes nos dois;
- Padronização com **`StandardScaler`**, ajustado só no treino.

## 3. Comparação dos modelos (classe de fraude, base de teste)

Base de teste: 85.443 transações, com 148 fraudes.

| Modelo | Limiar | Recall | Precisão | F1 | PR AUC | Acurácia |
|---|---|---|---|---|---|---|
| Regressão Logística (baseline) | 0,5 | 0,6216 | 0,8598 | 0,7216 | 0,7095 | 0,9992 |
| Random Forest (`class_weight='balanced'`) | 0,5 | 0,7095 | 0,9722 | 0,8203 | 0,8071 | 0,9995 |
| XGBoost (`scale_pos_weight`) | 0,5 | 0,7973 | 0,8369 | 0,8166 | 0,8370 | 0,9994 |
| Regressão Logística | 0,3 | 0,6554 | 0,7951 | 0,7185 | 0,7095 | 0,9991 |
| **Random Forest (`balanced`)** | **0,3** | **0,7770** | **0,9504** | **0,8550** | 0,8071 | 0,9995 |
| XGBoost | 0,3 | 0,8108 | 0,7407 | 0,7742 | 0,8370 | 0,9992 |

**Leitura dos resultados:**

- Todos os modelos passam de **99,9% de acurácia**, inclusive a regressão logística, que deixa escapar quase 40% das fraudes. Isso confirma que a acurácia não diferencia os modelos aqui;
- A **regressão logística** (baseline) é a mais fraca: encontra 62% das fraudes;
- O **XGBoost** tem a maior PR AUC (0,837), ou seja, o melhor ranqueamento geral de risco, e o maior recall (81% com limiar 0,3), mas com mais alarmes falsos (precisão de 74%);
- O **Random Forest com limiar 0,3** teve o melhor equilíbrio (**F1 = 0,855**): encontrou **77,7% das fraudes** e, de cada 100 transações que marcou, **95 eram fraude de verdade**.

## 4. Limiar de decisão e SHAP

- **Ajuste:** padronização e modelo num `Pipeline`, com `GridSearchCV` (C × `class_weight`, validação cruzada estratificada de 3 dobras) escolhendo pelo **recall**. A busca escolheu `C=0.01` e `class_weight='balanced'`. O recall subiu para 87%, mas a precisão caiu para 6,7%: a cada 100 alertas, só 7 eram fraude. Escolher **só** pelo recall gera um volume de alarmes falsos que não seria viável numa operação real;
- **Limiar escolhido: 0,3.** No Random Forest, baixar o limiar de 0,5 para 0,3 aumentou o recall de **70,9% para 77,7%** (10 fraudes a mais encontradas no teste), e a precisão caiu só de 97,2% para 95,0%. Foi o melhor F1 de todos os testes. Na regressão logística e no XGBoost, a mesma mudança subiu o recall, mas custou mais precisão e reduziu o F1;
- **Importância das variáveis:** os dois modelos de árvore concordam no topo: **V14, V4, V10 e V12**. No XGBoost, a V14 sozinha concentra mais da metade da importância;
- **SHAP (XGBoost), visão geral (beeswarm):** valores **baixos** de **V14, V10, V12 e V3** e valores **altos** de **V4** empurram a previsão para **fraude**. A V14 é a mais decisiva: quando está bem negativa, sozinha ela já aproxima muito a transação da classe de fraude;
- **SHAP, uma fraude específica (waterfall):** numa fraude que o modelo acertou, o score partiu da média da base (−0,055) e chegou a **12,6** (em log-odds, o que equivale a quase 100% de probabilidade de fraude). Quem mais pesou foi a **V14 = −8,95 (+4,96)**, seguida da **V4 = 6,49 (+2,92)**, da **V10 = −11,93 (+1,80)** e da **V17 = −24,81 (+1,58)**. Só a V13 (−1,63) puxou para "normal";
- **Limitação:** como V1 a V28 vieram de PCA (anonimizadas), o SHAP mostra **quais** componentes pesaram, mas não dá para traduzir em regra de negócio (ex.: "compra fora do horário"). O valor da transação (`Amount_log`) e o `Time` tiveram peso pequeno.

## 5. O que mudei em relação ao que a Expert fez

1. **Random Forest dentro do Pipeline com ajuste de limiar** (uma das "Ideias para Evoluir"), com `min_samples_leaf=2`. Com limiar 0,5 teve a maior precisão (97,3%) e F1 de 0,834;
2. **Undersampling × Oversampling** com a Regressão Logística, comparando o recall:

   | Balanceamento (treino) | Linhas | Recall | Precisão | F1 |
   |---|---|---|---|---|
   | Sem balanceamento | 199.364 | 0,6216 | 0,8598 | 0,7216 |
   | Undersampling | 688 | 0,8784 | 0,0584 | 0,1095 |
   | Oversampling | 398.040 | 0,8716 | 0,0644 | 0,1200 |

   Os dois elevam o recall de 62% para cerca de 87%, mas derrubam a precisão para cerca de 6%. O undersampling descarta 99,8% das transações normais e teve a pior PR AUC (0,547). Os dois ficaram bem abaixo do peso de classe no Random Forest combinado com ajuste de limiar;
3. **Tabela e gráfico de limiar** (0,1 a 0,7) para os três modelos, mostrando a troca entre recall e precisão;
4. **PR AUC** na comparação, além da ROC AUC;
5. **SHAP local:** explicação de uma fraude específica (waterfall), além da visão geral (beeswarm).

## Como executar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/) (Arquivo → Fazer upload de notebook);
2. Execute tudo (Ambiente de execução → Executar tudo). A base é baixada direto do link do desafio.

Bibliotecas: pandas, numpy, matplotlib, scikit-learn, xgboost e shap.

---
*Projeto de estudo, feito para a trilha Bradesco – Agentes de IA do Zero à Prática (DIO).*
