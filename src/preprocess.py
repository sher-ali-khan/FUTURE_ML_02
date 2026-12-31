from pathlib import Path
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words('english'))

CATEGORY_MAP = {
    'billing inquiry': 'Billing',
    'refund request': 'Billing',
    'payment': 'Billing',
    'technical issue': 'Technical',
    'product inquiry': 'General',
    'cancellation request': 'Account',
    'account access': 'Account',
    'general inquiry': 'General',
}

PRIORITY_MAP = {
    'critical': 'High',
    'high': 'High',
    'urgent': 'High',
    'medium': 'Medium',
    'normal': 'Medium',
    'low': 'Low',
}

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return ' '.join(tokens)

def normalize_category(raw: str) -> str:
    return CATEGORY_MAP.get(str(raw).strip().lower(), 'General')

def normalize_priority(raw: str) -> str:
    return PRIORITY_MAP.get(str(raw).strip().lower(), 'Medium')

def main() -> None:
    raw_path = Path('data/raw/customer_support_tickets.csv')
    out_path = Path('data/processed/tickets_clean.csv')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw_path)
    subject_col = 'Ticket Subject' if 'Ticket Subject' in df.columns else df.columns[0]
    body_col = 'Ticket Description' if 'Ticket Description' in df.columns else df.columns[1]
    cat_col = 'Ticket Type' if 'Ticket Type' in df.columns else 'category'
    pri_col = 'Ticket Priority' if 'Ticket Priority' in df.columns else 'priority'
    df['raw_text'] = df[subject_col].fillna('') + ' ' + df[body_col].fillna('')
    df['text'] = df['raw_text'].apply(clean_text)
    df['category'] = df[cat_col].apply(normalize_category)
    df['priority'] = df[pri_col].apply(normalize_priority)
    clean_df = df[['raw_text', 'text', 'category', 'priority']].dropna()
    clean_df = clean_df[clean_df['text'].str.len() > 3].drop_duplicates(subset=['text'])
    clean_df.to_csv(out_path, index=False)
    print(f'Saved {len(clean_df)} cleaned tickets to {out_path}')

if __name__ == '__main__':
    main()
