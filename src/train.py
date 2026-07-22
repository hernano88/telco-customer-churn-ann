from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


DEFAULT_DATA_SOURCE = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
DEFAULT_DATA_SHA256 = (
    "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
)

EXPECTED_RAW_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}

YES_NO_COLUMNS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = ["InternetService", "Contract", "PaymentMethod"]


def read_dataset(source: str) -> tuple[pd.DataFrame, str]:
    """Read a local or HTTPS CSV and return its SHA-256 checksum."""
    if source.startswith("https://"):
        with urlopen(source, timeout=30) as response:  # nosec B310: HTTPS only
            raw = response.read()
    else:
        raw = Path(source).read_bytes()

    checksum = hashlib.sha256(raw).hexdigest()
    return pd.read_csv(io.BytesIO(raw)), checksum


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Apply the documented Telco cleaning contract."""
    missing_columns = EXPECTED_RAW_COLUMNS.difference(raw.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cleaned = raw.loc[:, sorted(EXPECTED_RAW_COLUMNS)].copy()
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    invalid_total_charges = int(cleaned["TotalCharges"].isna().sum())
    cleaned = cleaned.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    cleaned = cleaned.drop(columns=["customerID"])

    cleaned = cleaned.replace(
        {"No internet service": "No", "No phone service": "No"}
    )

    for column in YES_NO_COLUMNS + ["Churn"]:
        cleaned[column] = cleaned[column].map({"Yes": 1, "No": 0})

    cleaned["gender"] = cleaned["gender"].map({"Female": 0, "Male": 1})

    encoded_columns = YES_NO_COLUMNS + ["Churn", "gender"]
    if cleaned[encoded_columns].isna().any().any():
        raise ValueError("Unexpected binary category found during encoding")

    return cleaned, invalid_total_charges


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    binary_columns = [
        column
        for column in feature_columns
        if column not in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", MinMaxScaler(), NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
            ("binary", "passthrough", binary_columns),
        ],
        verbose_feature_names_out=False,
    )


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision_churn": round(
            float(precision_score(y_true, predictions, zero_division=0)), 4
        ),
        "recall_churn": round(
            float(recall_score(y_true, predictions, zero_division=0)), 4
        ),
        "f1_churn": round(
            float(f1_score(y_true, predictions, zero_division=0)), 4
        ),
        "f2_churn": round(
            float(fbeta_score(y_true, predictions, beta=2, zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "predicted_churn_rate": round(float(predictions.mean()), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def choose_recall_weighted_threshold(
    y_validation: pd.Series,
    probabilities: np.ndarray,
) -> tuple[float, list[dict[str, object]]]:
    rows = [
        classification_metrics(y_validation, probabilities, threshold)
        for threshold in (value / 100 for value in range(20, 81))
    ]
    best = max(
        rows,
        key=lambda row: (
            row["f2_churn"],
            row["recall_churn"],
            row["precision_churn"],
            -abs(row["threshold"] - 0.5),
        ),
    )
    return float(best["threshold"]), rows


def _svg_escape(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def write_confusion_matrices_svg(
    default_metrics: dict[str, object],
    selected_metrics: dict[str, object],
    destination: Path,
) -> None:
    panels = [
        ("Default threshold 0.50", default_metrics, 60),
        (
            f"Recall-weighted threshold {selected_metrics['threshold']:.2f}",
            selected_metrics,
            520,
        ),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="500" viewBox="0 0 980 500">',
        '<rect width="980" height="500" fill="#ffffff"/>',
        '<text x="490" y="42" text-anchor="middle" font-family="Arial" font-size="25" font-weight="700" fill="#172554">Test-set confusion matrices</text>',
        '<text x="490" y="70" text-anchor="middle" font-family="Arial" font-size="14" fill="#475569">Positive class: customer churn</text>',
    ]

    for title, metrics, panel_x in panels:
        matrix = metrics["confusion_matrix"]
        values = [
            matrix["true_negative"],
            matrix["false_positive"],
            matrix["false_negative"],
            matrix["true_positive"],
        ]
        max_value = max(values)
        parts.extend(
            [
                f'<text x="{panel_x + 190}" y="112" text-anchor="middle" font-family="Arial" font-size="18" font-weight="700" fill="#172554">{_svg_escape(title)}</text>',
                f'<text x="{panel_x + 190}" y="140" text-anchor="middle" font-family="Arial" font-size="13" fill="#475569">Predicted class</text>',
                f'<text x="{panel_x + 115}" y="168" text-anchor="middle" font-family="Arial" font-size="13" fill="#334155">No churn</text>',
                f'<text x="{panel_x + 265}" y="168" text-anchor="middle" font-family="Arial" font-size="13" fill="#334155">Churn</text>',
                f'<text transform="translate({panel_x + 20} 300) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="13" fill="#475569">Actual class</text>',
                f'<text x="{panel_x + 45}" y="245" text-anchor="end" font-family="Arial" font-size="13" fill="#334155">No churn</text>',
                f'<text x="{panel_x + 45}" y="365" text-anchor="end" font-family="Arial" font-size="13" fill="#334155">Churn</text>',
            ]
        )

        for index, value in enumerate(values):
            row, column = divmod(index, 2)
            x = panel_x + 55 + column * 150
            y = 185 + row * 120
            intensity = 0.18 + 0.72 * (value / max_value)
            blue = int(255 - intensity * 120)
            fill = f"rgb({blue},{blue + 15},255)"
            parts.extend(
                [
                    f'<rect x="{x}" y="{y}" width="145" height="115" rx="8" fill="{fill}" stroke="#94a3b8"/>',
                    f'<text x="{x + 72.5}" y="{y + 57}" text-anchor="middle" font-family="Arial" font-size="28" font-weight="700" fill="#0f172a">{value}</text>',
                ]
            )

        parts.append(
            f'<text x="{panel_x + 190}" y="445" text-anchor="middle" font-family="Arial" font-size="13" fill="#334155">Precision {metrics["precision_churn"]:.3f} · Recall {metrics["recall_churn"]:.3f} · F1 {metrics["f1_churn"]:.3f}</text>'
        )

    parts.append("</svg>")
    destination.write_text("\n".join(parts), encoding="utf-8")


def write_metric_comparison_svg(
    default_metrics: dict[str, object],
    selected_metrics: dict[str, object],
    destination: Path,
) -> None:
    metrics = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision_churn"),
        ("Recall", "recall_churn"),
        ("F1", "f1_churn"),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="500" viewBox="0 0 960 500">',
        '<rect width="960" height="500" fill="#ffffff"/>',
        '<text x="480" y="42" text-anchor="middle" font-family="Arial" font-size="25" font-weight="700" fill="#172554">Test-set threshold trade-off</text>',
        '<rect x="600" y="70" width="18" height="18" fill="#2563eb"/><text x="628" y="84" font-family="Arial" font-size="13" fill="#334155">Default 0.50</text>',
        '<rect x="745" y="70" width="18" height="18" fill="#f97316"/><text x="773" y="84" font-family="Arial" font-size="13" fill="#334155">Recall-weighted</text>',
    ]

    chart_top, chart_bottom = 110, 410
    for tick in range(0, 11, 2):
        value = tick / 10
        y = chart_bottom - value * (chart_bottom - chart_top)
        parts.append(
            f'<line x1="90" y1="{y:.1f}" x2="900" y2="{y:.1f}" stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="78" y="{y + 5:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#64748b">{value:.1f}</text>'
        )

    group_width = 180
    for index, (label, key) in enumerate(metrics):
        center = 165 + index * group_width
        for offset, color, values in [
            (-32, "#2563eb", default_metrics),
            (32, "#f97316", selected_metrics),
        ]:
            value = float(values[key])
            height = value * (chart_bottom - chart_top)
            x = center + offset - 24
            y = chart_bottom - height
            parts.extend(
                [
                    f'<rect x="{x}" y="{y:.1f}" width="48" height="{height:.1f}" rx="5" fill="{color}"/>',
                    f'<text x="{center + offset}" y="{y - 8:.1f}" text-anchor="middle" font-family="Arial" font-size="12" font-weight="700" fill="#334155">{value:.3f}</text>',
                ]
            )
        parts.append(
            f'<text x="{center}" y="442" text-anchor="middle" font-family="Arial" font-size="14" font-weight="700" fill="#334155">{label}</text>'
        )

    parts.append("</svg>")
    destination.write_text("\n".join(parts), encoding="utf-8")


def write_threshold_csv(rows: list[dict[str, object]], destination: Path) -> None:
    fields = [
        "threshold",
        "accuracy",
        "precision_churn",
        "recall_churn",
        "f1_churn",
        "f2_churn",
        "predicted_churn_rate",
    ]
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def run_training(
    data_source: str,
    output_directory: Path,
    random_state: int = 42,
    max_iterations: int = 300,
) -> dict[str, object]:
    raw, checksum = read_dataset(data_source)
    if data_source == DEFAULT_DATA_SOURCE and checksum != DEFAULT_DATA_SHA256:
        raise ValueError(
            "The official dataset checksum changed; review the source before training."
        )
    cleaned, invalid_total_charges = clean_dataset(raw)

    x = cleaned.drop(columns=["Churn"])
    y = cleaned["Churn"].astype(int)

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )
    x_fit, x_validation, y_fit, y_validation = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.20,
        random_state=random_state,
        stratify=y_train_full,
    )

    preprocessor = build_preprocessor(list(x.columns))
    x_fit_encoded = preprocessor.fit_transform(x_fit)
    x_validation_encoded = preprocessor.transform(x_validation)
    x_test_encoded = preprocessor.transform(x_test)

    model = MLPClassifier(
        hidden_layer_sizes=(26, 15),
        activation="relu",
        solver="adam",
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=max_iterations,
        random_state=random_state,
        shuffle=True,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_fit_encoded, y_fit)
    convergence_warning = any(
        issubclass(item.category, ConvergenceWarning) for item in caught
    )

    validation_probabilities = model.predict_proba(x_validation_encoded)[:, 1]
    selected_threshold, threshold_rows = choose_recall_weighted_threshold(
        y_validation, validation_probabilities
    )

    test_probabilities = model.predict_proba(x_test_encoded)[:, 1]
    default_metrics = classification_metrics(y_test, test_probabilities, 0.50)
    selected_metrics = classification_metrics(
        y_test, test_probabilities, selected_threshold
    )

    baseline_predictions = np.zeros(len(y_test), dtype=int)
    baseline = {
        "strategy": "predict no churn for every customer",
        "accuracy": round(float(accuracy_score(y_test, baseline_predictions)), 4),
        "precision_churn": 0.0,
        "recall_churn": 0.0,
        "f1_churn": 0.0,
    }

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "source": data_source,
            "sha256": checksum,
            "raw_rows": int(len(raw)),
            "modeled_rows": int(len(cleaned)),
            "invalid_total_charges_rows_removed": invalid_total_charges,
            "churn_rate": round(float(y.mean()), 4),
        },
        "split": {
            "fit_rows": int(len(y_fit)),
            "validation_rows": int(len(y_validation)),
            "test_rows": int(len(y_test)),
            "random_state": random_state,
            "stratified": True,
        },
        "preprocessing": {
            "input_feature_count": int(x_fit_encoded.shape[1]),
            "numeric_scaled": NUMERIC_COLUMNS,
            "one_hot_encoded": CATEGORICAL_COLUMNS,
            "feature_names": preprocessor.get_feature_names_out().tolist(),
        },
        "model": {
            "implementation": "sklearn.neural_network.MLPClassifier",
            "hidden_layers": [26, 15],
            "activation": "relu",
            "optimizer": "adam",
            "early_stopping": True,
            "internal_validation_fraction": 0.15,
            "max_iterations": max_iterations,
            "iterations_completed": int(model.n_iter_),
            "final_loss": round(float(model.loss_), 6),
            "convergence_warning": convergence_warning,
        },
        "threshold_selection": {
            "objective": "maximize validation F2 to weight churn recall more heavily",
            "selected_threshold": selected_threshold,
            "validation_metrics": next(
                row
                for row in threshold_rows
                if row["threshold"] == selected_threshold
            ),
        },
        "test": {
            "majority_baseline": baseline,
            "default_threshold": default_metrics,
            "recall_weighted_threshold": selected_metrics,
        },
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_threshold_csv(threshold_rows, output_directory / "threshold_tradeoff.csv")
    write_confusion_matrices_svg(
        default_metrics,
        selected_metrics,
        output_directory / "confusion_matrices.svg",
    )
    write_metric_comparison_svg(
        default_metrics,
        selected_metrics,
        output_directory / "model_metrics.svg",
    )

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the reproducible Telco churn ANN."
    )
    parser.add_argument(
        "--data-source",
        default=DEFAULT_DATA_SOURCE,
        help="HTTPS URL or local path to the IBM Telco CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for metrics and SVG reports.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-iterations", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_training(
        data_source=args.data_source,
        output_directory=args.output_dir,
        random_state=args.random_state,
        max_iterations=args.max_iterations,
    )
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
