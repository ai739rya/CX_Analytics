# AI-powered Customer Experience (CX) Analytics

An AI-powered customer experience (CX) analytics application that analyses written customer feedback across 8 predefined CX dimensions (8 CX topics). It extracts topic-related phrases and evaluates each phrase using VADER sentiment analysis, a BERT-based sentiment model, and an emotion-classification model. Results are displayed through a Gradio UI (user interface).

## Features

-   Validates and cleans customer feedback.
-   Extracts phrases associated with 8 CX topics:
    -   Service Quality
    -   Staff Behaviour
    -   Communication
    -   Convenience
    -   Waiting Time
    -   Pricing & Value
    -   Personalisation
    -   Overall
-   Calculates VADER compound sentiment scores.
-   Calculates BERT sentiment scores and predicted sentiment labels.
-   Detects emotions and returns emotion confidence.
-   Aggregates sentiment scores by topic and calculates aggregate CX scores.
-   Displays topic-level and phrase-level results in Gradio.

## Project files

-   `cxa.py` - application source code
-   `requirements.txt` - Python package dependencies
-   `Documentation.md` - detailed technical documentation

## Setup

Use Python 3.10 or 3.11 in a virtual environment.

``` bash
python -m venv .venv
```

Activate the environment:

**Windows**

``` bash
.venv\Scripts\activate
```

**macOS / Linux**

``` bash
source .venv/bin/activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Download the spaCy English language model:

``` bash
python -m spacy download en_core_web_sm
```

## Run the application

``` bash
python cxa.py
```

The application launches using Gradio. The source currently uses `demo.launch(share=True)`, which creates a shareable Gradio link. Change this to `demo.launch()` if you only want local access and your environment supports localhost access.

## Models used

-   **VADER:** `nltk.sentiment.SentimentIntensityAnalyzer`

-   **BERT sentiment:**
    `nlptown/bert-base-multilingual-uncased-sentiment`

-   **Emotion detection:**
    `j-hartmann/emotion-english-distilroberta-base`

The first run may download models from Hugging Face and the NLTK VADER lexicon.

## Input

Enter a customer feedback (paragraph) in English. The application accepts text between 5 and 10,000 characters, provided it passes the text-validation checks.

## Output

The application returns: 

* CX summary scores for VADER and BERT, calculated across the topics

* a bar graph showing the BERT and VADER scores across different topics

* Topic-wise sentiment results, including whether each topic was mentioned, VADER and BERT scores, BERT sentiment remark, and dominant detected emotion.

* Detailed extracted phrases, their associated topic, VADER score, BERT score, sentiment remark, detected emotion, and model confidence values. 

For a detailed overview of the application's architecture and implementation, refer to `Documentation.md`.

To explore and test the application with sample customer feedback across different business cases, refer to `Sample user feedback.docx`.