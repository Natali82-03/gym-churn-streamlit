import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


MODEL_PATH = Path(__file__).resolve().with_name("model.json")
FEATURES = (
    "Lifetime", "Month_to_end_contract",
    "Avg_class_frequency_total", "Avg_class_frequency_current_month",
)
FEATURE_LABELS = (
    "Сколько месяцев клиент ходит в клуб",
    "Месяцев до окончания абонемента",
    "Посещений в неделю за всё время",
    "Посещений в неделю за последний месяц",
)
CLASS_LABELS = ("Останется", "Уйдёт")


def load_model():
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if model["features"] != list(FEATURES) or model["classes"] != [0, 1]:
        raise ValueError("Проверьте признаки и классы модели.")
    if any(v <= 0 for v in model["scale"]):
        raise ValueError("Ошибка стандартизации.")
    return model


def predict_proba(model, values):
    """Стандартизация и бинарная логистическая регрессия."""
    z = model["intercept"][0]
    for i in range(4):
        x = (values[i] - model["mean"][i]) / model["scale"][i]
        z += model["coefficients"][0][i] * x
    p = 1 / (1 + math.exp(-z))
    return [1 - p, p]


def train_model(csv_path, output_path=MODEL_PATH):
    """Обучить на gym_churn.csv и сохранить переносимый JSON-артефакт.

    Отложенные 20% данных не участвуют ни в стандартизации, ни в выборе C.
    После оценки модель не переобучается: метрики относятся к сохранённым весам.
    """
    try:
        import numpy as np
        import sklearn
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:
        raise SystemExit(
            "Для обучения установите scikit-learn: "
            "python -m pip install scikit-learn"
        ) from error

    csv_path = Path(csv_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    x = np.asarray([[float(row[name]) for name in FEATURES] for row in rows])
    y = np.asarray([int(row["Churn"]) for row in rows])
    if not np.isfinite(x).all() or set(y.tolist()) != {0, 1}:
        raise ValueError("Проверьте числовые признаки и классы 0 и 1 в gym_churn.csv")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    search = GridSearchCV(
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=5000, random_state=42)),
        ]),
        {"classifier__C": [0.1, 1.0, 10.0, 100.0]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    pipeline = search.best_estimator_
    predicted = pipeline.predict(x_test)
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    model = {
        "schema_version": 1,
        "model_type": "StandardScaler + LogisticRegression",
        "features": list(FEATURES),
        "feature_labels": list(FEATURE_LABELS),
        "classes": classifier.classes_.tolist(),
        "class_labels": list(CLASS_LABELS),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficients": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "feature_ranges": [
            {"min": int(x[:, index].min()), "max": math.floor(x[:, index].max() * 10) / 10}
            for index in range(len(FEATURES))
        ],
        "dataset": {
            "name": "Отток клиентов фитнес-центра",
            "file": "gym_churn.csv",
            "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "rows": len(rows),
            "target": "Churn",
            "class_counts": {str(c): int((y == c).sum()) for c in classifier.classes_},
        },
        "training": {
            "sklearn_version": sklearn.__version__,
            "random_state": 42,
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "test_size": 0.2,
            "stratified_split": True,
            "cv_folds": 5,
            "c_candidates": [0.1, 1.0, 10.0, 100.0],
            "selected_c": search.best_params_["classifier__C"],
            "cv_accuracy": float(search.best_score_),
            "cv_accuracy_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "test_accuracy": float(accuracy_score(y_test, predicted)),
            "test_macro_f1": float(f1_score(y_test, predicted, average="macro")),
            "test_recall": float(predicted[y_test == 1].mean()),
            "test_confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
            "test_used_for_tuning": False,
            "refit_on_all_data": False,
        },
    }
    # Проверяем, что экспорт сохранил прогнозы и вероятности sklearn.
    exported_probabilities = np.asarray([predict_proba(model, row) for row in x_test])
    np.testing.assert_allclose(
        exported_probabilities, pipeline.predict_proba(x_test), atol=1e-12, rtol=1e-12
    )
    Path(output_path).write_text(
        json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(model["training"], ensure_ascii=False, indent=2))
    print(f"Модель сохранена: {output_path}")


def percent(p):
    if p < 0.001:
        return "< 0,1 %"
    if p > 0.999:
        return "> 99,9 %"
    return f"{100*p:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " %"


def main():
    import streamlit as st

    st.set_page_config(page_title="Фитнес-клуб · Прогноз оттока", page_icon="🏋️", layout="wide")
    st.caption("КУЛЬТУРИСТ-ДАТАСАЕНТИСТ   /   АНАЛИТИКА ФИТНЕС-КЛУБА")
    st.title("Продолжит ли клиент ходить в клуб?")
    st.write("Измените параметры клиента. Прогноз на следующий месяц обновится автоматически.")
    try:
        model = load_model()
    except (OSError, KeyError, ValueError, TypeError):
        st.error("Проверьте, что рядом с app.py лежит модель оттока model.json.")
        st.stop()

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader("Профиль клиента")
        values = []
        defaults = (2, 1, 2.0, 1.5)
        for i, name in enumerate(FEATURES):
            if i == 2:
                st.caption("Посещаемость в среднем за неделю")
            bounds = model["feature_ranges"][i]
            convert = int if i < 2 else float
            values.append(st.slider(
                FEATURE_LABELS[i], convert(bounds["min"]), convert(bounds["max"]),
                defaults[i], step=1 if i < 2 else 0.1, key=name,
            ))

    stay, risk = predict_proba(model, values)
    with right, st.container(border=True):
        st.subheader("Прогноз на следующий месяц")
        st.metric("Вероятность оттока", percent(risk))
        st.progress(float(risk))
        st.write("Вероятность продолжения занятий — " + percent(stay))
        if risk >= 0.5:
            st.warning("Прогноз — клиент уйдёт. Стоит уточнить, что мешает посещать клуб.")
        else:
            st.success("Прогноз — клиент продолжит занятия.")
        delta = values[3] - values[2]
        if abs(delta) < 0.001:
            st.write("В последний месяц клиент занимался в привычном темпе.")
        else:
            direction = "выше" if delta > 0 else "ниже"
            change = f"{abs(delta):.1f}".replace(".", ",")
            st.write(f"За последний месяц посещаемость {direction} среднего уровня "
                     f"на {change} визита в неделю.")
        st.caption("Порог оттока — 50 %. Прогноз отражает оценку модели и может быть ошибочным.")

    st.subheader("Проверка модели")
    metrics = model["training"]
    a, b, c = st.columns(3)
    a.metric("Верных прогнозов", percent(metrics["test_accuracy"]))
    b.metric("Выявлено среди ушедших", percent(metrics["test_recall"]))
    c.metric("Клиентов в тесте", metrics["test_rows"])
    st.caption(f'Логистическая регрессия обучена на {metrics["train_rows"]} клиентах. '
               'Тестовые данные не использовались при обучении и подборе параметров.')


if __name__ == "__main__":
    # Для повторного обучения: python app.py --train gym_churn.csv
    if sys.argv[1:2] == ["--train"]:
        parser = argparse.ArgumentParser(description="Обучение модели оттока")
        parser.add_argument("--train", required=True, type=Path)
        train_model(parser.parse_args().train)
    else:
        main()
