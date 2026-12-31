from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42


def save_confusion_matrix(
    df: pd.DataFrame, target_col: str, model_path: str, out_png: str
) -> None:
    X = df["text"].astype(str)
    y = df[target_col].astype(str)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    pipe = joblib.load(model_path)
    preds = pipe.predict(X_test)
    labels = sorted(y.unique())

    cm = confusion_matrix(y_test, preds, labels=labels)
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
    )
    plt.title(f"{target_col.capitalize()} Classifier — Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved {out_png}")


def main() -> None:
    df = pd.read_csv("data/processed/tickets_clean.csv").dropna(
        subset=["text", "category", "priority"]
    )
    save_confusion_matrix(
        df,
        "category",
        "models/category_pipeline.joblib",
        "reports/category_confusion_matrix.png",
    )
    save_confusion_matrix(
        df,
        "priority",
        "models/priority_pipeline.joblib",
        "reports/priority_confusion_matrix.png",
    )


if __name__ == "__main__":
    main()
