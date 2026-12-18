"""Train Stage 2/3 classifiers and run Leave-One-Person-Out (LOPO) CV benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from hand_gesture.classifiers.base import GestureClassifier
from hand_gesture.classifiers.classical_ml import ClassicalMLClassifier
from hand_gesture.classifiers.mlp_model import MLPClassifierModel
from hand_gesture.classifiers.rule_based import RuleBasedClassifier
from hand_gesture.config import (
    DATA_DIR,
    DEFAULT_MIN_CONFIDENCE,
    LABELS,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from hand_gesture.features import extract_features

EXPECTED_LANDMARK_COLS = [f"{ax}{i}" for i in range(21) for ax in ("x", "y", "z")]


def load_landmark_dataset(
    csv_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 68-column landmark CSV and extract (N, 81) features, labels, and groups."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: '{csv_path}'")

    features_list: list[np.ndarray] = []
    labels_list: list[str] = []
    groups_list: list[str] = []
    skipped = 0

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: '{csv_path}'")
        missing_cols = [
            col
            for col in ("person_id", "handedness", "label", *EXPECTED_LANDMARK_COLS)
            if col not in reader.fieldnames
        ]
        if missing_cols:
            raise ValueError(f"CSV missing required columns: {missing_cols[:5]}")

        for row in reader:
            label = str(row["label"]).strip()
            if label not in LABELS:
                skipped += 1
                continue
            try:
                coords = np.array(
                    [float(row[col]) for col in EXPECTED_LANDMARK_COLS],
                    dtype=np.float32,
                ).reshape(21, 3)
            except (TypeError, ValueError):
                skipped += 1
                continue

            if not np.all(np.isfinite(coords)):
                skipped += 1
                continue

            handedness = str(row.get("handedness") or "Right").strip() or "Right"
            feat = extract_features(coords, handedness=handedness)
            if not np.all(np.isfinite(feat)):
                skipped += 1
                continue

            features_list.append(feat)
            labels_list.append(label)
            groups_list.append(str(row["person_id"]).strip() or "unknown")

    if not features_list:
        raise ValueError(f"No valid gesture rows loaded from '{csv_path}'.")

    if skipped:
        print(f"Skipped {skipped} invalid/NaN/unknown-label rows.")

    X = np.vstack(features_list).astype(np.float32)
    y = np.asarray(labels_list)
    groups = np.asarray(groups_list)
    return X, y, groups


def _build_svm_estimator(y_train: np.ndarray) -> Any:
    """Build RBF SVM pipeline, tuning with GridSearchCV when sample counts allow."""
    base_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    _, counts = np.unique(y_train, return_counts=True)
    min_count = int(counts.min()) if len(counts) else 0
    if min_count >= 3:
        inner_cv = min(3, min_count)
        return GridSearchCV(
            base_pipe,
            param_grid={
                "svc__C": [1.0, 10.0, 50.0],
                "svc__gamma": ["scale", 0.01, 0.1],
            },
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=1,
        )
    return base_pipe


def _build_rf_estimator(y_train: np.ndarray) -> Any:
    """Build RandomForest classifier, tuning with GridSearchCV when sample counts allow."""
    base_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        class_weight="balanced",
        random_state=42,
    )
    _, counts = np.unique(y_train, return_counts=True)
    min_count = int(counts.min()) if len(counts) else 0
    if min_count >= 3:
        inner_cv = min(3, min_count)
        return GridSearchCV(
            base_rf,
            param_grid={
                "n_estimators": [100, 200],
                "max_depth": [12, 16, None],
            },
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=1,
        )
    return base_rf


def _build_mlp_estimator(y_train: np.ndarray) -> Pipeline:
    """Build Stage 3 MLP pipeline with safe early_stopping guard for tiny folds."""
    _, counts = np.unique(y_train, return_counts=True)
    min_count = int(counts.min()) if len(counts) else 0
    # Ensure validation_fraction=0.15 has >= 2 samples of the rarest class
    use_early_stopping = (min_count * 0.15) >= 2.0 and len(y_train) >= 40
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    alpha=1e-3,
                    learning_rate_init=1e-3,
                    max_iter=300,
                    early_stopping=use_early_stopping,
                    validation_fraction=0.15,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )


def _evaluate_classifier_predictions(
    clf: GestureClassifier,
    X_val: np.ndarray,
) -> tuple[list[str], float]:
    """Run per-frame inference to collect predictions and mean ms/frame latency."""
    preds: list[str] = []
    t0 = time.perf_counter()
    for row in X_val:
        preds.append(clf.predict(row).label)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_latency_ms = elapsed_ms / max(len(X_val), 1)
    return preds, mean_latency_ms


def _summarize_cv(
    name: str,
    y_true_all: list[str],
    y_pred_all: list[str],
    fold_accs: list[float],
    fold_f1s: list[float],
    fold_latencies_ms: list[float],
) -> dict[str, Any]:
    """Compute aggregate accuracy, macro-F1, per-class report, and confusion matrix."""
    label_list = list(LABELS)
    cls_report = classification_report(
        y_true_all,
        y_pred_all,
        labels=label_list,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_all, y_pred_all, labels=label_list)
    return {
        "name": name,
        "accuracy_mean": float(np.mean(fold_accs)),
        "accuracy_std": float(np.std(fold_accs)),
        "macro_f1_mean": float(np.mean(fold_f1s)),
        "macro_f1_std": float(np.std(fold_f1s)),
        "overall_accuracy": float(accuracy_score(y_true_all, y_pred_all)),
        "overall_macro_f1": float(
            f1_score(y_true_all, y_pred_all, labels=label_list, average="macro", zero_division=0)
        ),
        "latency_ms_mean": float(np.mean(fold_latencies_ms)),
        "per_class": {lbl: cls_report[lbl] for lbl in label_list},
        "confusion_matrix": cm.tolist(),
    }


def _plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Save a crisp heatmap confusion matrix PNG."""
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=140)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{cm[r, c]}\n({pct[r, c]:.0f}%)"

    sns.heatmap(
        pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        vmin=0.0,
        vmax=100.0,
        cbar_kws={"label": "Row Recall (%)"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_accuracy_comparison(
    summaries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Save bar chart comparing Stage 1, Stage 2, and Stage 3 LOPO scores."""
    names = [s["name"] for s in summaries]
    accs = [s["accuracy_mean"] * 100.0 for s in summaries]
    acc_stds = [s["accuracy_std"] * 100.0 for s in summaries]
    f1s = [s["macro_f1_mean"] * 100.0 for s in summaries]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    bars1 = ax.bar(
        x - width / 2, accs, width, yerr=acc_stds, capsize=4,
        label="LOPO Accuracy (%)", color="#2563eb", alpha=0.9,
    )
    bars2 = ax.bar(
        x + width / 2, f1s, width,
        label="Macro-F1 (%)", color="#10b981", alpha=0.9,
    )

    for bar in (*bars1, *bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Progressive 3-Stage Gesture Classifier Benchmark (LOPO CV)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _write_markdown_report(
    summaries: list[dict[str, Any]],
    cv_description: str,
    n_samples: int,
    n_persons: int,
    stage2_winner_name: str,
    out_path: Path,
) -> None:
    """Write human-readable benchmark_summary.md."""
    lines = [
        "# Benchmark Summary — Progressive 3-Stage Gesture Recognition",
        "",
        f"- **Dataset Size:** {n_samples} samples across {n_persons} person(s)",
        f"- **Validation Protocol:** {cv_description}",
        f"- **Stage 2 Selected Winner:** {stage2_winner_name}",
        "",
        "## Overall Model Comparison",
        "",
        "| Model | LOPO Accuracy (mean ± std) | Macro-F1 (mean ± std) | Latency (ms/frame) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['name']} | "
            f"{s['accuracy_mean'] * 100:.2f}% ± {s['accuracy_std'] * 100:.2f}% | "
            f"{s['macro_f1_mean'] * 100:.2f}% ± {s['macro_f1_std'] * 100:.2f}% | "
            f"{s['latency_ms_mean']:.3f} ms |"
        )

    lines.extend(["", "## Per-Class F1 Scores", ""])
    header = "| Model | " + " | ".join(LABELS) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in LABELS) + " |"
    lines.extend([header, sep])
    for s in summaries:
        row_vals = [
            f"{s['per_class'][lbl]['f1-score'] * 100:.1f}%" for lbl in LABELS
        ]
        lines.append(f"| {s['name']} | " + " | ".join(row_vals) + " |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(
    data_path: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute full LOPO benchmark, train final models, and write reports."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    X, y, groups = load_landmark_dataset(data_path)
    unique_persons = np.unique(groups)
    n_persons = len(unique_persons)

    if n_persons >= 2:
        n_splits = min(5, n_persons)
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups))
        cv_description = f"GroupKFold(n_splits={n_splits}) grouped by person_id"
    else:
        _, cls_counts = np.unique(y, return_counts=True)
        n_splits = max(2, min(5, int(cls_counts.min())))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))
        cv_description = (
            f"StratifiedKFold(n_splits={n_splits}) [WARNING: only 1 person_id present]"
        )
        print(f"Warning: {cv_description}")

    stage_keys = ("stage1", "stage2_svm", "stage2_rf", "stage3_mlp")
    collectors: dict[str, dict[str, list[Any]]] = {
        k: {"y_true": [], "y_pred": [], "accs": [], "f1s": [], "latencies": []}
        for k in stage_keys
    }

    rule_clf = RuleBasedClassifier()
    label_list = list(LABELS)

    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        y_val_list = y_val.tolist()

        # Stage 1: Rule-Based
        s1_preds, s1_lat = _evaluate_classifier_predictions(rule_clf, X_val)

        # Stage 2A: SVM RBF
        svm_search = _build_svm_estimator(y_train)
        svm_search.fit(X_train, y_train)
        svm_model = svm_search.best_estimator_ if hasattr(svm_search, "best_estimator_") else svm_search
        s2_svm_clf = ClassicalMLClassifier(
            model_path=models_dir / "stage2_classical.joblib",
            min_confidence=DEFAULT_MIN_CONFIDENCE,
            pipeline=svm_model,
        )
        svm_preds, svm_lat = _evaluate_classifier_predictions(s2_svm_clf, X_val)

        # Stage 2B: Random Forest
        rf_search = _build_rf_estimator(y_train)
        rf_search.fit(X_train, y_train)
        rf_model = rf_search.best_estimator_ if hasattr(rf_search, "best_estimator_") else rf_search
        s2_rf_clf = ClassicalMLClassifier(
            model_path=models_dir / "stage2_classical.joblib",
            min_confidence=DEFAULT_MIN_CONFIDENCE,
            pipeline=rf_model,
        )
        rf_preds, rf_lat = _evaluate_classifier_predictions(s2_rf_clf, X_val)

        # Stage 3: MLP
        mlp_pipe = _build_mlp_estimator(y_train)
        mlp_pipe.fit(X_train, y_train)
        s3_clf = MLPClassifierModel(
            model_path=models_dir / "stage3_mlp.joblib",
            min_confidence=DEFAULT_MIN_CONFIDENCE,
            pipeline=mlp_pipe,
        )
        mlp_preds, mlp_lat = _evaluate_classifier_predictions(s3_clf, X_val)

        for key, preds, lat in (
            ("stage1", s1_preds, s1_lat),
            ("stage2_svm", svm_preds, svm_lat),
            ("stage2_rf", rf_preds, rf_lat),
            ("stage3_mlp", mlp_preds, mlp_lat),
        ):
            acc = float(accuracy_score(y_val_list, preds))
            f1 = float(
                f1_score(y_val_list, preds, labels=label_list, average="macro", zero_division=0)
            )
            collectors[key]["y_true"].extend(y_val_list)
            collectors[key]["y_pred"].extend(preds)
            collectors[key]["accs"].append(acc)
            collectors[key]["f1s"].append(f1)
            collectors[key]["latencies"].append(lat)

        print(f"Completed fold {fold_idx}/{len(splits)}")

    display_names = {
        "stage1": "Stage 1: Rule-Based",
        "stage2_svm": "Stage 2A: RBF SVM",
        "stage2_rf": "Stage 2B: Random Forest",
        "stage3_mlp": "Stage 3: MLP Neural Net",
    }
    summaries_by_key = {
        k: _summarize_cv(
            display_names[k],
            collectors[k]["y_true"],
            collectors[k]["y_pred"],
            collectors[k]["accs"],
            collectors[k]["f1s"],
            collectors[k]["latencies"],
        )
        for k in stage_keys
    }

    # Pick Stage 2 winner by Macro-F1 then Accuracy
    svm_sum = summaries_by_key["stage2_svm"]
    rf_sum = summaries_by_key["stage2_rf"]
    svm_score = (svm_sum["macro_f1_mean"], svm_sum["accuracy_mean"])
    rf_score = (rf_sum["macro_f1_mean"], rf_sum["accuracy_mean"])
    if svm_score >= rf_score:
        stage2_winner_key = "stage2_svm"
        stage2_winner_name = "RBF SVM"
        full_stage2_search = _build_svm_estimator(y)
    else:
        stage2_winner_key = "stage2_rf"
        stage2_winner_name = "Random Forest"
        full_stage2_search = _build_rf_estimator(y)

    # Fit final Stage 2 and Stage 3 models on full dataset
    full_stage2_search.fit(X, y)
    final_stage2 = (
        full_stage2_search.best_estimator_
        if hasattr(full_stage2_search, "best_estimator_")
        else full_stage2_search
    )
    stage2_out = models_dir / "stage2_classical.joblib"
    joblib.dump(clone(final_stage2).fit(X, y), stage2_out)

    final_stage3 = _build_mlp_estimator(y)
    final_stage3.fit(X, y)
    stage3_out = models_dir / "stage3_mlp.joblib"
    joblib.dump(final_stage3, stage3_out)

    stage2_winner_summary = dict(summaries_by_key[stage2_winner_key])
    stage2_winner_summary["name"] = f"Stage 2: {stage2_winner_name}"

    ordered_summaries = [
        summaries_by_key["stage1"],
        summaries_by_key["stage2_svm"],
        summaries_by_key["stage2_rf"],
        summaries_by_key["stage3_mlp"],
    ]

    # Save reports & charts
    _plot_confusion_matrix(
        np.array(summaries_by_key["stage1"]["confusion_matrix"]),
        "Stage 1: Rule-Based Confusion Matrix",
        reports_dir / "confusion_matrix_stage1.png",
    )
    _plot_confusion_matrix(
        np.array(stage2_winner_summary["confusion_matrix"]),
        f"Stage 2: {stage2_winner_name} Confusion Matrix",
        reports_dir / "confusion_matrix_stage2.png",
    )
    _plot_confusion_matrix(
        np.array(summaries_by_key["stage3_mlp"]["confusion_matrix"]),
        "Stage 3: MLP Neural Net Confusion Matrix",
        reports_dir / "confusion_matrix_stage3.png",
    )
    _plot_accuracy_comparison(
        [summaries_by_key["stage1"], stage2_winner_summary, summaries_by_key["stage3_mlp"]],
        reports_dir / "accuracy_comparison.png",
    )

    def _portable_path(path: Path) -> str:
        try:
            return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return path.name

    payload: dict[str, Any] = {
        "n_samples": int(len(X)),
        "n_persons": int(n_persons),
        "persons": unique_persons.tolist(),
        "cv_protocol": cv_description,
        "stage2_winner": stage2_winner_name,
        "models": {
            "stage2_path": _portable_path(stage2_out),
            "stage3_path": _portable_path(stage3_out),
        },
        "results": ordered_summaries,
    }
    (reports_dir / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    _write_markdown_report(
        ordered_summaries,
        cv_description,
        len(X),
        n_persons,
        stage2_winner_name,
        reports_dir / "benchmark_summary.md",
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 & 3 models and run LOPO cross-validation benchmarks."
    )
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR / "landmarks_dataset.csv",
        help="Input 68-column landmark dataset CSV.",
    )
    parser.add_argument(
        "--models-dir", type=Path, default=MODELS_DIR,
        help="Directory to write stage2_classical.joblib and stage3_mlp.joblib.",
    )
    parser.add_argument(
        "--reports-dir", type=Path, default=REPORTS_DIR,
        help="Directory to write benchmark JSON, Markdown, and PNG charts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_benchmark(
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )
    print(f"Benchmark complete. Stage 2 winner: {summary['stage2_winner']}")
    for item in summary["results"]:
        print(
            f"  {item['name']}: acc={item['accuracy_mean']*100:.2f}% "
            f"f1={item['macro_f1_mean']*100:.2f}% "
            f"lat={item['latency_ms_mean']:.3f}ms"
        )


if __name__ == "__main__":
    main()
