# 💳 Detecção de Fraude em Cartão de Crédito

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-red)
![License](https://img.shields.io/badge/license-MIT-green)

Projeto final da disciplina **Sistemas Inteligentes** (UFABC).

## 🎯 Objetivo

Identificar transações fraudulentas de cartão de crédito, **minimizando fraudes não detectadas (Recall)** sem gerar alarmes falsos demais (Precision).

O problema é difícil por causa do **desbalanceamento extremo**: só ~0,17% das transações são fraude. Um modelo que responde "tudo é normal" teria ~99,8% de acurácia e seria inútil. Por isso avaliamos com Precision, Recall, F1 e curva Precision-Recall, e não só Accuracy.

## 👥 Equipe

| **Integrante** | **GitHub** | **Responsabilidades** |
|---|---|---|
| **Integrante 1** | @usuario1 | Análise exploratória dos dados (EDA), investigação da distribuição das classes, análise do desbalanceamento e produção de gráficos e conclusões. |
| **Integrante 2** | @usuario2 | Pré-processamento dos dados, implementação de técnicas de balanceamento (SMOTE e/ou undersampling), integração ao pipeline e prevenção de vazamento de dados (*data leakage*). |
| **Integrante 3** | @usuario3 | Desenvolvimento e otimização dos modelos de classificação, ajuste de hiperparâmetros, comparação de configurações e implementação de um quarto modelo, se necessário. |
| Erik | @erikhoshima | Execução do pipeline, organização da validação cruzada, definição do threshold com dados de validação e geração das métricas finais de avaliação. |
| **Integrante 5** | @usuario5 | Elaboração de gráficos comparativos e tabelas de métricas, desenvolvimento do dashboard em Streamlit, integração dos resultados e testes de classificação de novas transações. |
| **Integrante 6** | @usuario6 | Elaboração e atualização do README, documentação da metodologia, consolidação dos resultados e conclusões, preparação do relatório e dos slides da apresentação. |

## 📦 Dataset

[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284.807 transações, 492 fraudes. Colunas `V1..V28` são componentes PCA anonimizados. Instruções de download em [`data/README.md`](data/README.md).

## 🔬 Metodologia

Segue a estrutura sugerida nas aulas:

1. **Objetivo:** detectar fraude priorizando Recall e F1.
2. **Pré-processamento:** `RobustScaler` em `Time` e `Amount`.
3. **Desbalanceamento:** pesos de classe (`class_weight`). _Extra: testar SMOTE._
4. **Modelos:** Regressão Logística, Random Forest e Isolation Forest (detecção de anomalia).
5. **Validação e seleção de threshold:**
   - Experimento OOF: holdout estratificado 80/20, com
     Stratified 5-Fold no conjunto de treino.
   - Experimento independente: divisão em treino (60%),
     calibração (10%), validação (10%) e teste (20%).
   - O threshold é escolhido para maximizar o F1-score
     nos dados de calibração ou nas predições OOF.

6. **Métricas:** Precision, Recall, F1, PR-AUC, ROC-AUC
   e matriz de confusão.

7. **Seleção do modelo:** modelo com maior PR-AUC na
   validação. O conjunto de teste é reservado para a
   avaliação final.

## 📊 Resultados

Os experimentos foram realizados com o dataset completo: 284.807 transações, das quais 492 são fraudulentas (0,173%).

### Experimento 1 — Validação OOF

| Modelo | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8298 | 0.7959 | 0.8125 | 0.7175 | 0.9720 |
| Random Forest | 0.8163 | 0.8163 | 0.8163 | **0.8169** | 0.9678 |
| Isolation Forest | 0.2976 | 0.2551 | 0.2747 | 0.1558 | 0.9560 |

### Experimento 2 — Calibração independente

| Modelo | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8081 | 0.8163 | 0.8122 | 0.7191 | **0.9725** |
| Random Forest | 0.8370 | 0.7857 | 0.8105 | **0.8170** | 0.9478 |
| Isolation Forest | 0.2600 | 0.2653 | 0.2626 | 0.1486 | 0.9512 |

### Análise

O Random Forest apresentou o maior PR-AUC de teste nos dois experimentos, mantendo aproximadamente 0.817.

A Regressão Logística apresentou ROC-AUC ligeiramente superior no experimento independente, enquanto o Isolation Forest teve desempenho inferior nas métricas avaliadas.

Os resultados indicam que o Random Forest foi o modelo com melhor capacidade de distinguir transações fraudulentas neste estudo, considerando principalmente a curva Precision-Recall.

**Observação:** o experimento independente utiliza menos dados para treinamento (60%, contra 80% no OOF). Portanto, diferenças entre os resultados não devem ser atribuídas exclusivamente à metodologia de validação.

### Resultados visuais — Experimento OOF

A imagem abaixo reúne as métricas dos modelos, as matrizes de confusão e as curvas Precision-Recall obtidas no experimento com validação cruzada.

![Resultados do experimento OOF](images/experimento_oof.png)

### Resultados visuais — Experimento independente

A imagem abaixo apresenta os mesmos indicadores para o experimento independente, permitindo comparar os resultados entre as duas estratégias de avaliação.

![Resultados do experimento independente](images/experimento_independente.png)

## Dashboard Interativo

O projeto possui um dashboard desenvolvido em **Python e Streamlit**, que permite visualizar os resultados dos modelos de detecção de fraude e realizar testes com novas transações.

### Comparação dos modelos

A primeira aba apresenta os resultados dos três algoritmos implementados:

- Logistic Regression;
- Random Forest;
- Isolation Forest.

São disponibilizados os seguintes recursos:

- Comparação das métricas Precision, Recall, F1-score, PR-AUC e ROC-AUC;
- Matrizes de confusão;
- Curvas Precision-Recall;
- Seleção entre os experimentos de validação cruzada OOF e avaliação independente.

### Sobre o projeto

A segunda aba apresenta informações sobre o objetivo do projeto, o problema de detecção de fraudes e a solução desenvolvida.

### Testar novas transações

A terceira aba permite utilizar o melhor modelo treinado para classificar novas transações.

Funcionalidades disponíveis:

- Upload de arquivos CSV;
- Visualização prévia dos dados carregados;
- Identificação de possíveis transações fraudulentas;
- Exibição da probabilidade de fraude ou pontuação de anomalia;
- Contabilização de transações suspeitas e normais;
- Exportação dos resultados em CSV;
- Avaliação das previsões por Precision, Recall, F1-score e matriz de confusão quando o arquivo contém a coluna `Class`.

A coluna `Class`, quando fornecida, é utilizada somente para avaliar as previsões, não sendo incluída entre as variáveis de entrada do modelo.

## 🚀 Como rodar

### 1. Clonar o repositório

```bash
git clone -b integrante-5-dashboard https://github.com/LuizRochaDCJ/Detector-de-Fraude.git
cd Detector-de-Fraude
```

### 2. Criar o ambiente virtual e instalar as dependências

No Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Disponibilizar o dataset

Baixe o dataset e salve como `data/creditcard.csv`.

Consulte as instruções em `data/README.md`.

### 4. Treinar e comparar os modelos

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Para uma execução rápida com subamostra, utilize `--fast`. Para executar a avaliação independente, utilize `--independent`.

### 5. Executar o dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

O Streamlit disponibilizará o dashboard no navegador, permitindo consultar os resultados dos experimentos e testar novas transações.

## ✅ Roadmap

- [ ] Baixar o dataset e rodar `python -m src.train`
- [ ] Análise exploratória no notebook (distribuições, desbalanceamento)
- [ ] Testar SMOTE / undersampling (`imbalanced-learn`)
- [ ] Ajuste de hiperparâmetros (`GridSearchCV` ou `RandomizedSearchCV`)
- [ ] Adicionar um 4º modelo (ex.: Gradient Boosting)
- [X] Preencher a tabela de resultados e gráficos neste README
- [ ] Gravar GIF do dashboard
- [ ] Relatório e apresentação final

## 🤝 Contribuindo

Veja [`CONTRIBUTING.md`](CONTRIBUTING.md).

## 📄 Licença

[MIT](LICENSE)
