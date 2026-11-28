
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib

st.set_page_config(
    page_title="Detecção de Fraude",
    page_icon="💳",
    layout="wide",
)

st.title("💳 Sistema de Detecção de Fraude")
st.markdown(
    "Dashboard de comparação e avaliação dos modelos "
    "de detecção de fraude em cartões de crédito."
)

EXPERIMENTS = {
    "Validação cruzada (OOF)": Path("results"),
    "Avaliação independente": Path("results/independent"),
}


def load_experiment(path):
    metrics_path = path / "metrics.csv"
    best_path = path / "best_model.txt"

    if not metrics_path.exists():
        return None, None

    metrics = pd.read_csv(metrics_path)

    if "model" not in metrics.columns:
        metrics = metrics.reset_index()

    best = (
        best_path.read_text(encoding="utf-8").strip()
        if best_path.exists()
        else None
    )

    return metrics, best

def prepare_classification_metrics(metrics):
    columns = [
        "model",
        "validation_precision",
        "validation_recall",
        "validation_f1",
    ]

    available = [col for col in columns if col in metrics.columns]

    return (
        metrics[available]
        .set_index("model")
        .rename(
            columns={
                "validation_precision": "Precision",
                "validation_recall": "Recall",
                "validation_f1": "F1-score",
            }
        )
    )


def prepare_pr_auc_metrics(metrics):
    columns = [
        "model",
        "validation_pr_auc",
        "test_pr_auc",
    ]

    available = [col for col in columns if col in metrics.columns]

    return (
        metrics[available]
        .set_index("model")
        .rename(
            columns={
                "validation_pr_auc": "Validação",
                "test_pr_auc": "Teste",
            }
        )
    )
tab1, tab2, tab3 = st.tabs(
    [
        "📊 Comparação dos modelos",
        "📌 Sobre o projeto",
        "🧪 Testar transações",
    ]
)

with tab1:
    experiment_name = st.selectbox(
        "Selecione o experimento",
        list(EXPERIMENTS.keys()),
    )

    experiment_path = EXPERIMENTS[experiment_name]
    metrics, best_model = load_experiment(experiment_path)

    if metrics is None:
        st.warning("Não existem métricas disponíveis para este experimento.")
    else:
        st.subheader(experiment_name)

        if best_model:
            st.success(
                f"Melhor modelo selecionado pela PR-AUC de validação: "
                f"{best_model}"
            )

        st.markdown("### Métricas de classificação")

        classification_metrics = prepare_classification_metrics(metrics)

        st.bar_chart(
            classification_metrics,
            y_label="Pontuação",
        )

        st.caption(
            "Comparação de Precision, Recall e F1-score "
            "dos modelos no conjunto de validação."
        )

        st.markdown("### Comparação de PR-AUC")

        pr_auc_metrics = prepare_pr_auc_metrics(metrics)

        st.bar_chart(
            pr_auc_metrics,
            y_label="PR-AUC",
        )

        st.caption(
            "Comparação da área sob a curva Precision-Recall "
            "nos conjuntos de validação e teste."
        )
        st.markdown("### Matrizes de confusão")

        confusion_model = st.selectbox(
            "Selecione o modelo",
            [
                "Logistic Regression",
                "Random Forest",
                "Isolation Forest",
            ],
            key="confusion_model",
        )

        confusion_filename = (
            "confusion_"
            + confusion_model.replace(" ", "_").lower()
            + ".png"
        )

        confusion_path = experiment_path / confusion_filename

        if confusion_path.exists():
            st.image(
                str(confusion_path),
                caption=f"Matriz de confusão — {confusion_model}",
                use_container_width=True,
            )
        else:
            st.warning("Matriz de confusão não encontrada.")

        st.markdown("### Curva Precision-Recall")

        pr_curve_path = experiment_path / "pr_curves.png"

        if pr_curve_path.exists():
            st.image(
                str(pr_curve_path),
                caption="Curva Precision-Recall dos modelos",
                use_container_width=True,
            )
        else:
            st.warning("Curva Precision-Recall não encontrada.")

        display_columns = [
            "model",
            "threshold",
            "validation_precision",
            "validation_recall",
            "validation_f1",
            "validation_pr_auc",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_pr_auc",
        ]

        available_columns = [
            col for col in display_columns if col in metrics.columns
        ]

        st.dataframe(
            metrics[available_columns].set_index("model").style.format(
                "{:.4f}"
            ),
            use_container_width=True,
        )

        st.caption(
            "A seleção do melhor modelo utiliza a PR-AUC de validação. "
            "As métricas de teste são apresentadas apenas para avaliação final."
        )

        st.markdown("### Métricas do melhor modelo")

        if best_model and best_model in metrics["model"].values:
            selected = metrics.loc[
                metrics["model"] == best_model
            ].iloc[0]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Precision (teste)",
                f"{selected['test_precision']:.2%}",
            )
            col2.metric(
                "Recall (teste)",
                f"{selected['test_recall']:.2%}",
            )
            col3.metric(
                "F1 (teste)",
                f"{selected['test_f1']:.4f}",
            )
            col4.metric(
                "PR-AUC (teste)",
                f"{selected['test_pr_auc']:.4f}",
            )

        st.markdown("### Análise de erros — Melhor modelo")

        if best_model and best_model in metrics["model"].values:
            selected = metrics.loc[
                metrics["model"] == best_model
            ].iloc[0]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Fraudes identificadas (TP)",
                f"{int(selected['test_true_positives']):,}",
            )
            col2.metric(
                "Falsos positivos (FP)",
                f"{int(selected['test_false_positives']):,}",
            )
            col3.metric(
                "Fraudes não identificadas (FN)",
                f"{int(selected['test_false_negatives']):,}",
            )
            col4.metric(
                "Normais identificadas (TN)",
                f"{int(selected['test_true_negatives']):,}",
            )

with tab2:
    st.markdown("### Sobre o projeto")

    st.write(
        "Projeto acadêmico de Sistemas Inteligentes dedicado "
        "à identificação de transações fraudulentas em cartões de crédito."
    )

    st.markdown("**Modelos avaliados:**")
    st.write(
        "- Regressão Logística\n"
        "- Random Forest\n"
        "- Isolation Forest"
    )

    st.markdown("**Métricas utilizadas:**")
    st.write(
        "- Precision\n"
        "- Recall\n"
        "- F1-score\n"
        "- PR-AUC\n"
        "- ROC-AUC"
    )

    st.info(
        "A seleção dos modelos considera a PR-AUC no conjunto de validação. "
        "O conjunto de teste permanece reservado para avaliação final."
    )


with tab3:
    st.markdown("### Testar novas transações")

    st.write(
        "Carregue um arquivo CSV com transações para identificar "
        "possíveis fraudes utilizando o melhor modelo treinado."
    )

    selected_experiment = st.selectbox(
        "Experimento do modelo",
        list(EXPERIMENTS.keys()),
        key="prediction_experiment",
    )

    experiment_path = EXPERIMENTS[selected_experiment]

    if selected_experiment == "Avaliação independente":
        model_path = Path("models/independent/model.joblib")
    else:
        model_path = Path("models/model.joblib")

    model = None
    best_model_name = None
    threshold = None

    experiment_metrics, best_model_name = load_experiment(
        experiment_path
    )

    if (
        model_path.exists()
        and experiment_metrics is not None
        and best_model_name
    ):
        try:
            model = joblib.load(model_path)

            selected_row = experiment_metrics.loc[
                experiment_metrics["model"] == best_model_name
            ]

            if selected_row.empty:
                st.error("Métricas do melhor modelo não encontradas.")
                model = None
            else:
                threshold = float(
                    selected_row.iloc[0]["threshold"]
                )
                st.success(
                    f"Modelo carregado: {best_model_name}"
                )
                st.caption(
                    f"Threshold operacional: {threshold:.6f}"
                )

        except Exception as error:
            st.error(f"Erro ao carregar o modelo: {error}")

    else:
        st.warning(
            "Modelo treinado ou métricas não encontrados "
            "para este experimento."
        )

    st.divider()

    uploaded_file = st.file_uploader(
        "Envie um arquivo CSV com transações",
        type=["csv"],
        key="transaction_upload",
    )

    if uploaded_file is not None:
        try:
            new_data = pd.read_csv(uploaded_file)

            st.markdown("#### Prévia das transações")
            st.dataframe(
                new_data.head(10),
                use_container_width=True,
            )

            st.write(
                f"Total de transações carregadas: {len(new_data):,}"
            )

            expected_columns = (
                ["Time"]
                + [f"V{i}" for i in range(1, 29)]
                + ["Amount"]
            )

            # A coluna Class, se existir, não será usada na previsão.
            X_new = new_data.drop(
                columns=["Class"],
                errors="ignore",
            )

            missing_columns = [
                col for col in expected_columns
                if col not in X_new.columns
            ]

            if model is None:
                st.error(
                    "Não foi possível carregar o modelo treinado."
                )

            elif missing_columns:
                st.error(
                    f"Colunas ausentes no arquivo: {missing_columns}"
                )

            elif new_data.empty:
                st.warning("O arquivo CSV não contém transações.")

            else:
                X_new = X_new[expected_columns].copy()

                X_new = X_new.apply(
                    pd.to_numeric,
                    errors="coerce",
                )

                if X_new.isna().any().any():
                    st.error(
                        "Existem valores ausentes ou não numéricos "
                        "nas variáveis de entrada. Corrija o CSV."
                    )

                else:
                    if best_model_name == "Isolation Forest":
                        scores = model.decision_function(X_new)
                        score_label = "Anomaly_Score"
                    else:
                        scores = model.predict_proba(X_new)[:, 1]
                        score_label = "Fraud_Probability"

                    predictions = (
                        scores >= threshold
                    ).astype(int)

                    results = new_data.copy()
                    results[score_label] = scores
                    results["Prediction"] = predictions
                    results["Classification"] = [
                        "Suspeita de fraude" if value == 1
                        else "Normal"
                        for value in predictions
                    ]

                    # Avaliação das previsões, quando houver Class
                    if "Class" in results.columns:
                        from sklearn.metrics import (
                            precision_score,
                            recall_score,
                            f1_score,
                            confusion_matrix,
                        )

                        y_true = pd.to_numeric(
                            results["Class"],
                            errors="coerce",
                        )

                        if (
                            y_true.isna().any()
                            or not y_true.isin([0, 1]).all()
                        ):
                            st.error(
                                "A coluna Class deve conter apenas "
                                "valores 0 e 1."
                            )
                        else:
                            precision = precision_score(
                                y_true,
                                predictions,
                                zero_division=0,
                            )

                            recall = recall_score(
                                y_true,
                                predictions,
                                zero_division=0,
                            )

                            f1 = f1_score(
                                y_true,
                                predictions,
                                zero_division=0,
                            )

                            tn, fp, fn, tp = confusion_matrix(
                                y_true,
                                predictions,
                                labels=[0, 1],
                            ).ravel()

                            st.markdown(
                                "#### Avaliação das previsões"
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Precision",
                                f"{precision:.2%}",
                            )
                            col2.metric(
                                "Recall",
                                f"{recall:.2%}",
                            )
                            col3.metric(
                                "F1-score",
                                f"{f1:.4f}",
                            )

                            st.markdown(
                                "##### Matriz de confusão"
                            )

                            col1, col2, col3, col4 = st.columns(4)

                            col1.metric("TP", int(tp))
                            col2.metric("FP", int(fp))
                            col3.metric("FN", int(fn))
                            col4.metric("TN", int(tn))

                    st.markdown(
                        "#### Resultados da classificação"
                    )

                    st.dataframe(
                        results,
                        use_container_width=True,
                    )

                    fraud_count = int(predictions.sum())

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Fraudes suspeitas",
                        fraud_count,
                    )

                    col2.metric(
                        "Transações normais",
                        len(predictions) - fraud_count,
                    )

                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "Baixar resultados CSV",
                        data=csv,
                        file_name="fraud_predictions.csv",
                        mime="text/csv",
                    )

        except Exception as error:
            st.error(
                f"Não foi possível processar o arquivo: {error}"
            )
