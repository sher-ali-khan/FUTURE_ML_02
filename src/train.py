import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_SEED = 42


def build_pipeline() -> Pipeline:
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        ),
    ])


def train_and_evaluate(df: pd.DataFrame, target_col: str, model_file: str) -> dict:
    X = df["text"].astype(str)
    y = df[target_col].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = float(accuracy_score(y_test, preds))
    macro_f1 = float(f1_score(y_test, preds, average="macro"))
    report_dict = classification_report(y_test, preds, output_dict=True)

    print(f"\n=== {target_col.upper()} MODEL ===")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(classification_report(y_test, preds, digits=3))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(pipe, Path("models") / model_file)

    return {
        "target": target_col,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "random_seed": RANDOM_SEED,
        "per_class": {
            k: {m: round(float(v), 4) for m, v in vals.items()}
            for k, vals in report_dict.items()
            if isinstance(vals, dict)
        },
    }


def main() -> None:
    df = pd.read_csv("data/processed/tickets_clean.csv").dropna(
        subset=["text", "category", "priority"]
    )

    metrics = {
        "category": train_and_evaluate(df, "category", "category_pipeline.joblib"),
        "priority": train_and_evaluate(df, "priority", "priority_pipeline.joblib"),
    }

    Path("reports").mkdir(exist_ok=True)
    with open("reports/model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved models/ and reports/model_metrics.json")


if __name__ == "__main__":
    main()
