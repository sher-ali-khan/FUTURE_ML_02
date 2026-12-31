import re
import joblib
from src.preprocess import clean_text

ESCALATION_PATTERN = re.compile(
    r"\b(data breach|security incident|unauthorized access|hacked|chargeback|"
    r"payment failed|double charge|outage|downtime|server down)\b",
    re.IGNORECASE,
)


def load_models(models_dir: str = "models"):
    cat_pipe = joblib.load(f"{models_dir}/category_pipeline.joblib")
    pri_pipe = joblib.load(f"{models_dir}/priority_pipeline.joblib")
    return cat_pipe, pri_pipe


def predict_ticket(
    raw_text: str, cat_pipe=None, pri_pipe=None, threshold: float = 0.55
) -> dict:
    if cat_pipe is None or pri_pipe is None:
        cat_pipe, pri_pipe = load_models()

    cleaned = clean_text(raw_text)
    category = str(cat_pipe.predict([cleaned])[0])
    priority = str(pri_pipe.predict([cleaned])[0])
    cat_conf = float(cat_pipe.predict_proba([cleaned]).max())
    pri_conf = float(pri_pipe.predict_proba([cleaned]).max())

    keyword_flag = bool(ESCALATION_PATTERN.search(raw_text))
    low_conf_flag = min(cat_conf, pri_conf) < threshold
    needs_review = keyword_flag or low_conf_flag or priority == "High"

    if keyword_flag:
        priority = "High"

    return {
        "category": category,
        "priority": priority,
        "category_confidence": round(cat_conf, 3),
        "priority_confidence": round(pri_conf, 3),
        "keyword_escalation": keyword_flag,
        "needs_human_review": needs_review,
    }
