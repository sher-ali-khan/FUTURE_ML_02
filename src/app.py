import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.predict import load_models, predict_ticket

st.set_page_config(page_title='Support Ticket Classifier', page_icon='🎫', layout='wide')
st.title('🎫 Support Ticket Classification & Priority Prediction')
st.caption('Dual NLP Pipelines (TF-IDF + Logistic Regression) with Human-in-the-Loop Escalation Rules')

@st.cache_resource
def get_models():
    return load_models('models')

cat_pipe, pri_pipe = get_models()

tab1, tab2 = st.tabs(['Single Ticket Triage', 'Batch CSV Analytics'])

with tab1:
    sample_text = st.text_area(
        'Paste customer support ticket (Subject + Description):',
        height=150,
        placeholder='Example: Urgent - My credit card was double charged and payment failed on checkout.',
    )
    if st.button('Classify Ticket', type='primary') and sample_text.strip():
        res = predict_ticket(sample_text, cat_pipe, pri_pipe)
        c1, c2, c3 = st.columns(3)
        c1.metric('Predicted Category', res['category'], f"{res['category_confidence']*100:.1f}% conf.")
        c2.metric('Predicted Priority', res['priority'], f"{res['priority_confidence']*100:.1f}% conf.")
        c3.metric('Human Review Required?', 'YES' if res['needs_human_review'] else 'NO')

        if res['keyword_escalation']:
            st.error('Escalation Safeguard Triggered: High-risk keywords detected (routed to High priority).')
        elif res['needs_human_review']:
            st.warning('Flagged for human agent review (High priority or low model confidence).')
        else:
            st.success('Safe for standard automated routing.')

with tab2:
    uploaded = st.file_uploader('Upload a CSV with a text column', type=['csv'])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if 'text' not in df.columns:
            st.error("CSV must contain a 'text' column.")
        else:
            preds = [predict_ticket(str(t), cat_pipe, pri_pipe) for t in df['text'].fillna('')]
            out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(preds)], axis=1)
            st.dataframe(out_df, use_container_width=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader('Tickets by Category')
                st.bar_chart(out_df['category'].value_counts())
            with col_b:
                st.subheader('Tickets by Priority')
                st.bar_chart(out_df['priority'].value_counts())

            st.download_button(
                'Download Triaged CSV',
                data=out_df.to_csv(index=False).encode('utf-8'),
                file_name='triaged_support_tickets.csv',
                mime='text/csv',
            )
