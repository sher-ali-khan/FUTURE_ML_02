# Support Ticket Classification & Priority Prediction

End-to-end NLP + ML internship project for **Future Interns** using two separate Scikit-learn pipelines (TF-IDF + Logistic Regression) with `RANDOM_SEED = 42` and human-in-the-loop escalation safeguards.

## Architecture
- **Category Model:** `models/category_pipeline.joblib` (Billing, Technical, Account, General)
- **Priority Model:** `models/priority_pipeline.joblib` (High, Medium, Low)
- **App:** `src/app.py` (Streamlit single-ticket triage + batch CSV analytics)

## Evaluation Summary (Seed 42)
- **Category Macro F1:** `<paste_from_json>`
- **Priority Macro F1:** `<paste_from_json>`
- **Per-Class Recall (especially High priority):** `<paste_from_json>`

## Run Locally
```bash
python src/preprocess.py
python src/train.py
python src/evaluate.py
streamlit run src/app.py
```
