# Support Ticket Classification & Priority Prediction

End-to-end NLP + ML internship project for **Future Interns** using two separate Scikit-learn pipelines (TF-IDF + Logistic Regression) with `RANDOM_SEED = 42` and human-in-the-loop escalation safeguards.

## Architecture
- **Category Model:** `models/category_pipeline.joblib` (Billing, Technical, Account, General)
- **Priority Model:** `models/priority_pipeline.joblib` (High, Medium, Low)
- **App:** `src/app.py` (Streamlit single-ticket triage + batch CSV analytics)

## Evaluation Summary (Seed 42, n = 1,658 test rows)
- **Category Macro F1:** `0.2414` (Accuracy: `0.2557`)
- **Priority Macro F1:** `0.3441` (Accuracy: `0.3625`)
- **Per-Class Recall (especially High priority):**
  - **Priority:** High `0.4056` (support 826), Medium `0.3240` (support 429), Low `0.3151` (support 403)
  - **Category:** Billing `0.3038` (support 665), General `0.2547` (support 322), Account `0.2145` (support 331), Technical `0.2029` (support 340)

| Model | Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Category | Billing | 0.4081 | 0.3038 | 0.3483 | 665 |
| Category | Technical | 0.1835 | 0.2029 | 0.1927 | 340 |
| Category | Account | 0.1903 | 0.2145 | 0.2017 | 331 |
| Category | General | 0.1981 | 0.2547 | 0.2228 | 322 |
| Priority | High | 0.4985 | 0.4056 | 0.4473 | 826 |
| Priority | Medium | 0.2802 | 0.3240 | 0.3005 | 429 |
| Priority | Low | 0.2592 | 0.3151 | 0.2844 | 403 |

## Run Locally
```bash
python src/preprocess.py
python src/train.py
python src/evaluate.py
streamlit run src/app.py
