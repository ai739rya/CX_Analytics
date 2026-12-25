# ==============================
# 0. IMPORTS
# ==============================

import re
import html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spacy
import nltk
import gradio as gr

from spacy.matcher import PhraseMatcher
from nltk.sentiment import SentimentIntensityAnalyzer

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)

# ==============================
# 1. INITIALISATION
# ==============================

nltk.download("vader_lexicon", quiet=True)

nlp = spacy.load("en_core_web_sm")

sia = SentimentIntensityAnalyzer()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# BERT sentiment model
SENTIMENT_MODEL = ("nlptown/bert-base-multilingual-uncased-sentiment")

tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)

bert_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).to(DEVICE)

bert_model.eval()

# Emotion detection model
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

emotion_classifier = pipeline(
    "text-classification",
    model=EMOTION_MODEL,
    device=0 if DEVICE == "cuda" else -1
)


# ==============================
# 2. TOPIC DICTIONARY
# ==============================

TOPICS = {

    "Service Quality": [
        "service quality", "quality of service", "service", "reliable", "reliability", "efficient", "efficiency", "effective",
        "effectiveness", "faulty", "defective", "inconsistent", "satisfactory", "unsatisfactory", "poor service",
        "excellent service", "service delivery", "performance", "accurate", "inaccurate", "worked properly", "did not work"
    ],

    "Staff Behaviour": [
        "staff", "employee", "employees", "representative", "personnel", "customer service agent", "support agent",
        "polite", "rude", "friendly", "helpful", "unhelpful", "courteous", "professional", "unprofessional",
        "attitude", "behaviour", "behavior", "empathetic", "empathy", "arrogant", "welcoming", "respectful", "ignorant"
    ],

    "Communication": [
        "communication", "communicate", "informed", "information", "explained", "explanation",
        "transparent", "transparency", "unclear", "misleading", "miscommunication", "updates",
        "kept me informed", "clear instructions", "responded", "response", "notification", "instructions",
        "honest", "confusing information"
    ],

    "Convenience": [
        "convenient", "inconvenient", "convenience", "easy", "easier", "simple", "simplicity",
        "complicated", "complex", "difficult", "hassle free", "user friendly", "accessible", "accessibility",
        "easy to use", "easy to access", "straightforward", "effortless", "cumbersome", "smooth process",
        "easy process", "trouble free"
    ],

    "Waiting Time": [
        "waiting time", "wait time", "waiting", "waited", "wait", "queue", "queued", "delay", "delayed",
        "late", "long wait", "short wait", "prompt", "quick", "quickly", "slow", "slowly", "turnaround time",
        "response time", "on time", "timely", "took hours", "took days"
    ],

    "Pricing & Value": [
        "price", "pricing", "cost", "expensive", "overpriced", "cheap", "affordable",
        "value", "worth", "value for money", "reasonable price", "unreasonable price", "fee", "fees", "charge", "charges",
        "hidden charges", "refund", "billing", "bill", "payment", "subscription", "discount", "money", "cost effective"
    ],

    "Personalisation": [
        "personalisation", "personalization", "personalised", "personalized", "customisation", "customization",
        "customised", "customized", "tailored", "individual needs", "preferences", "recommendations",
        "personal attention", "specific needs", "custom recommendations", "personalized service"
    ],

    "Overall": [
        "overall", "overall experience", "experience", "satisfaction", "satisfied", "dissatisfied",
        "disappointed", "impressed", "excellent experience", "terrible experience", "great experience", "wonderful experience",
        "customer experience", "happy with", "unhappy with"
    ]
}

TOPIC_NAMES = list(TOPICS.keys())


# ==============================
# 3. BUILD A PHRASE MATCHER
# ==============================

matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

for topic, keywords in TOPICS.items():

    patterns = [
        nlp.make_doc(keyword)
        for keyword in keywords
    ]

    matcher.add(topic, patterns)


# ==============================
# 4. TEXT VALIDATION AND CLEANING
# ==============================

def validate_text(text):

    if not isinstance(text, str):
        return False, "Please enter text feedback."

    if not text.strip():
        return False, "Input cannot be empty."

    if len(text.strip()) < 5:
        return False, "Please enter meaningful feedback (at least 5 characters)."

    if len(text) > 10000:
        return False, "Feedback is too long. Maximum 10,000 characters."

    # Check for meaningful alphabetic content
    letters = re.findall(r"[a-zA-Z]", text)

    if len(letters) < 3:
        return False, "Please enter valid text containing words."

    # Reject strings dominated by random symbols/numbers
    meaningful_ratio = len(letters) / max(len(text), 1)

    if meaningful_ratio < 0.20:
        return False, "Input does not appear to be valid textual feedback."

    return True, ""


def clean_text(text):

    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]*>", " ", text)

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove control characters
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==============================
# 5. SENTENCE AND CLAUSE EXTRACTION
# ==============================

def split_into_clauses(text):

    # Preserve negation. Split at sentence boundaries and contrastive conjunctions.

    pattern = (
        r"(?<=[.!?;])\s+|"
        r"\s+\b(?:but|however|although|though|yet|"
        r"nevertheless|whereas)\b\s+"
    )

    clauses = re.split(pattern, text, flags=re.IGNORECASE)

    return [
        c.strip(" ,:;")
        for c in clauses
        if c.strip(" ,:;")
    ]


# ==============================
# 6. TOPIC EXTRACTION
# ==============================

def extract_topic_phrases(text):

    clauses = split_into_clauses(text)

    topic_data = []

    for clause in clauses:

        doc = nlp(clause)

        matches = matcher(doc)

        topic_spans = {}

        for match_id, start, end in matches:

            topic = nlp.vocab.strings[match_id]

            topic_spans.setdefault(topic, []).append(
                (start, end)
            )

        # Extract a context window around each topic.
        # This helps avoid assigning the sentiment of an entire sentence to every topic in that sentence.

        for topic, spans in topic_spans.items():

            token_indices = set()

            for start, end in spans:

                left = max(0, start - 8)
                right = min(len(doc), end + 8)

                token_indices.update(
                    range(left, right)
                )

            if not token_indices:
                continue

            selected = sorted(token_indices)

            # Join adjacent selected token indices into chunks
            chunks = []
            current = [selected[0]]

            for idx in selected[1:]:

                if idx == current[-1] + 1:
                    current.append(idx)
                else:
                    chunks.append(current)
                    current = [idx]

            chunks.append(current)

            phrase = " ".join(
                doc[i].text for chunk in chunks for i in chunk
            )

            topic_data.append({
                "Topic": topic,
                "Phrase": phrase,
                "Clause": clause
            })

    # Remove duplicate topic/phrase entries
    df = pd.DataFrame(topic_data)

    if df.empty:
        return df

    df = df.drop_duplicates(
        subset=["Topic", "Phrase"]
    ).reset_index(drop=True)

    return df


# ==============================
# 7. VADER SENTIMENT
# ==============================

def compute_vader(text):

    return sia.polarity_scores(text)["compound"]


# ==============================
# 8. BERT SENTIMENT
# ==============================

def compute_bert(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        logits = bert_model(**inputs).logits

        probabilities = torch.softmax(logits, dim=1)[0]

    # Five sentiment classes mapped to [-1, +1]

    weights = torch.tensor(
        [-1.0, -0.5, 0.0, 0.5, 1.0],
        device=DEVICE
    )

    score = torch.sum(
        probabilities * weights
    ).item()

    class_names = [
        "Very Negative",
        "Negative",
        "Neutral",
        "Positive",
        "Very Positive"
    ]

    predicted = torch.argmax(probabilities).item()

    remark = class_names[predicted]

    confidence = probabilities[predicted].item()

    return score, remark, confidence


# ==============================
# 9. EMOTION DETECTION
# ==============================

def compute_emotion(text):

    # Emotion model is English-specific.
    # Keep the original text; do not stem or remove negations.

    results = emotion_classifier(
        text[:3000],
        truncation=True
    )

    result = results[0]

    return result["label"], result["score"]


# ==============================
# 10. SENTIMENT REMARKS
# ==============================

def sentiment_remark(score):

    if score <= -0.60:
        return "Very Negative"

    elif score <= -0.20:
        return "Negative"

    elif score < 0.20:
        return "Neutral"

    elif score < 0.60:
        return "Positive"

    else:
        return "Very Positive"


# ==============================
# 11. CX ANALYTICS ENGINE
# ==============================

def analyse_feedback(user_text):

    # A. Sanity check
    valid, error = validate_text(user_text)

    if not valid:
        raise gr.Error(error)

    # B. Cleaning
    cleaned = clean_text(user_text)

    # C. Topic extraction
    df_topics = extract_topic_phrases(cleaned)

    # D. Sentiment analysis
    detailed_results = []

    if not df_topics.empty:

        for _, row in df_topics.iterrows():

            topic = row["Topic"]
            phrase = row["Phrase"]

            vader = compute_vader(phrase)

            bert, bert_remark, confidence = compute_bert(phrase)

            emotion, emotion_confidence = compute_emotion(phrase)

            detailed_results.append({

                "Topic": topic,
                "Phrase": phrase,

                "VADER": round(vader, 3),

                "BERT": round(bert, 3),

                "Remark": bert_remark,

                "Emotion": emotion,

                "Emotion Confidence": round(
                    emotion_confidence, 3
                ),

                "BERT Confidence": round(confidence, 3)
            })

    df_details = pd.DataFrame(detailed_results)

    # E. Aggregate all 8 topics
    final_results = []

    for topic in TOPIC_NAMES:

        if df_details.empty:

            topic_df = pd.DataFrame()

        else:

            topic_df = df_details[
                df_details["Topic"] == topic
            ]

        if topic_df.empty:

            final_results.append({

                "Topic": topic,
                "Mentioned": False,
                "VADER": 0.0,
                "BERT": 0.0,
                "Remark": "Not mentioned",
                "Emotion": "Not detected"
            })

        else:

            vader_mean = topic_df["VADER"].mean()

            bert_mean = topic_df["BERT"].mean()

            final_results.append({
                "Topic": topic,
                "Mentioned": True,
                "VADER": round(vader_mean, 3),
                "BERT": round(bert_mean, 3),
                "Remark": sentiment_remark(bert_mean),
                "Emotion": topic_df["Emotion"].mode().iloc[0]
            })

    df_final = pd.DataFrame(final_results)

    # F. Aggregate CX score
    cx_df = df_final[
            df_final["Mentioned"] == True
        ]

    if not cx_df.empty:

        cx_vader = cx_df["VADER"].mean()
        cx_bert = cx_df["BERT"].mean()

    else:

        cx_vader = 0.0
        cx_bert = 0.0

    # G. Explicit overall sentiment
    overall_row = df_final[
        df_final["Topic"] == "Overall"
    ].iloc[0]

    overall_vader = overall_row["VADER"]
    overall_bert = overall_row["BERT"]

    # Return results
    summary = {

        "CX VADER Score": round(cx_vader, 3),

        "CX BERT Score": round(cx_bert, 3),

        "Overall VADER Score": overall_vader,

        "Overall BERT Score": overall_bert
    }

    return df_final, df_details, summary


# ==============================
# 12. GRADIO USER INTERFACE
# ==============================

def gradio_analysis(text):

    # Validate input before starting analysis
    valid, error = validate_text(text)

    if not valid:
        gr.Warning(error)
        return None, None, None, None

    # ------------------------------
    # A. CX SUMMARY CARDS
    # ------------------------------

    df_final, df_details, summary = analyse_feedback(text)

    vader_score = summary["CX VADER Score"]
    bert_score = summary["CX BERT Score"]

    vader_remark = sentiment_remark(vader_score)
    bert_remark = sentiment_remark(bert_score)

    # Sentiment label colours
    sentiment_colors = {
        "Very Positive": "#198754",
        "Positive": "#198754",
        "Neutral": "#D4A017",
        "Negative": "#DC3545",
        "Very Negative": "#DC3545"
    }

    vader_color = sentiment_colors[vader_remark]
    bert_color = sentiment_colors[bert_remark]

    summary_html = f"""
    <div style="
        display: flex;
        gap: 18px;
        flex-wrap: wrap;
        margin: 12px 0 20px 0;
    ">

        <div style="
            flex: 1;
            min-width: 220px;
            padding: 22px;
            border-radius: 12px;
            background: var(--block-background-fill);
            border: 1px solid var(--border-color-primary);
            text-align: center;
        ">

            <div style="
                font-size: 15px;
                font-weight: 600;
                color: var(--body-text-color);
            ">
                VADER CX Score
            </div>

            <div style="
                font-size: 34px;
                font-weight: 700;
                margin: 12px 0 8px 0;
                color: #FFFFFF;
            ">
                {vader_score:+.3f}
            </div>

            <div style="
                font-size: 15px;
                font-weight: 700;
                color: {vader_color};
            ">
                {vader_remark}
            </div>

        </div>


        <div style="
            flex: 1;
            min-width: 220px;
            padding: 22px;
            border-radius: 12px;
            background: var(--block-background-fill);
            border: 1px solid var(--border-color-primary);
            text-align: center;
        ">

            <div style="
                font-size: 15px;
                font-weight: 600;
                color: var(--body-text-color);
            ">
                BERT CX Score
            </div>

            <div style="
                font-size: 34px;
                font-weight: 700;
                margin: 12px 0 8px 0;
                color: #FFFFFF;
            ">
                {bert_score:+.3f}
            </div>

            <div style="
                font-size: 15px;
                font-weight: 700;
                color: {bert_color};
            ">
                {bert_remark}
            </div>

        </div>

    </div>
    """

    # ------------------------------
    # B. VADER VS BERT COMPARISON CHART
    # ------------------------------

    # Exclude topics not mentioned in the feedback
    chart_df = df_final[
            df_final["Mentioned"] == True
        ].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    if not chart_df.empty:

        # Reverse order for a cleaner top-to-bottom display
        chart_df = chart_df.iloc[::-1]

        topics = chart_df["Topic"].tolist()

        vader_values = chart_df["VADER"].tolist()
        bert_values = chart_df["BERT"].tolist()

        y = np.arange(len(topics))

        bar_height = 0.35

        # VADER - blue
        ax.barh(
            y - bar_height / 2,
            vader_values,
            height=bar_height,
            color="#00AAFF",
            label="VADER"
        )

        # BERT - purple
        ax.barh(
            y + bar_height / 2,
            bert_values,
            height=bar_height,
            color="#A03BFF",
            label="BERT"
        )

        # Zero reference line
        ax.axvline(
            0,
            color="grey",
            linewidth=0.9,
            alpha=0.7
        )

        ax.set_yticks(y)
        ax.set_yticklabels(topics)

        ax.set_xlim(-1.05, 1.05)

        ax.set_xlabel("Sentiment Score (-1 to +1)")

        ax.set_title(
            "VADER vs BERT: CX Topic-wise Sentiment Scores",
            fontsize=12,
            fontweight="bold",
            pad=15
        )

        ax.set_xticks(
            np.arange(-1.0, 1.1, 0.25)
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.25
        )

        ax.set_axisbelow(True)

        ax.legend(
            loc="lower right",
            frameon=False
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    else:

        ax.text(
            0.5,
            0.5,
            "No CX topics detected in the feedback.",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

        ax.set_axis_off()

    fig.tight_layout()

    # ------------------------------
    # C. RETURN RESULTS
    # ------------------------------

    results = (
        df_final,
        df_details,
        summary_html,
        fig
    )

    plt.close(fig)

    return results


# ==============================
# GRADIO DASHBOARD
# ==============================

with gr.Blocks(title="CX Analytics AI") as demo:

    gr.Markdown(
        """
        # AI-powered Customer Experience (CX) Analytics

        ### AI-powered Topic-based Sentiment Analysis

        Enter customer feedback to analyse sentiment across 8 Customer Experience dimensions (CX Topics).
        """
    )

    # ------------------------------
    # CUSTOMER FEEDBACK INPUT
    # ------------------------------

    user_input = gr.Textbox(
        label="Enter Customer Feedback",
        placeholder="Enter your customer experience feedback here...",
        lines=5
    )

    enter_button = gr.Button(
        "Analyse Feedback",
        variant="primary"
    )

    # ------------------------------
    # 1. CX SUMMARY
    # ------------------------------

    gr.Markdown("## CX Summary [-1, +1]")

    summary_output = gr.HTML(
        label="CX Summary [-1, +1]"
    )

    # ------------------------------
    # 2. VADER AND BERT CX SCORES
    # ------------------------------

    gr.Markdown("## VADER and BERT CX Scores [-1, +1]")

    chart_output = gr.Plot(
        label="VADER vs BERT CX Comparison"
    )

    # ------------------------------
    # 3. CX TOPIC-WISE SENTIMENT ANALYSIS
    # ------------------------------

    gr.Markdown("## CX Topic-wise Sentiment Analysis")

    topic_output = gr.Dataframe(
        headers=[
            "Topic",
            "Mentioned",
            "VADER",
            "BERT",
            "Remark",
            "Emotion"
        ],
        label="Topic Analysis",
        interactive=False
    )

    # ------------------------------
    # 4. DETAILED FEEDBACK ANALYSIS
    # ------------------------------

    gr.Markdown("## Detailed Feedback Analysis")

    details_output = gr.Dataframe(
        label="Extracted Feedback and Sentiment",
        interactive=False
    )

    # ------------------------------
    # BUTTON AND ENTER KEY EVENTS
    # ------------------------------

    outputs = [
        topic_output,
        details_output,
        summary_output,
        chart_output
    ]

    enter_button.click(
        fn=gradio_analysis,
        inputs=user_input,
        outputs=outputs
    )

    user_input.submit(
        fn=gradio_analysis,
        inputs=user_input,
        outputs=outputs
    )


# ==============================
# 13. LAUNCH THE UI
# ==============================

if __name__ == "__main__":

    try:
        demo.launch(share=True)

    except KeyboardInterrupt:
        print("\nGradio server interrupted.")

    finally:
        demo.close()
        print("Gradio server closed.")