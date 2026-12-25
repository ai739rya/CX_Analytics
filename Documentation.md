# AI-powered Customer Experience (CX) Analytics - Technical Documentation

## 1. Project overview

This AI-powered CX Analytics application analyses customer feedback (text) and identifies sentiment across predefined Customer Experience (CX) dimensions (CX topics). It combines rule-based phrase matching with three analysis components:

-   **VADER** for lexicon- and rule-based sentiment scoring
-   A **BERT-base-multilingual-uncased model** for five-class sentiment prediction and a continuous score
-   **Emotion English DistilRoBERTa-base**, a transformer-based emotion classifier model for emotion labels and confidence scores

The application is implemented in Python, and its results are presented through a Gradio UI (user interface).

## 2. Core capabilities

1.  Input validation and text cleaning
2.  Sentence/clause splitting
3.  CX topic phrase extraction using spaCy's `PhraseMatcher`
4.  VADER sentiment scoring
5.  BERT sentiment scoring and classification
6.  Emotion detection
7.  Topic-level aggregation
8.  CX-level score aggregation
9.  Gradio presentation of results

## 3. CX topics

The `TOPICS` dictionary defines 8 categories ("Topics") and their associated keywords/phrases.

| Topic | Purpose |
| --- | --- |
| Service Quality | Service performance, reliability, effectiveness, and quality |
| Staff Behaviour | Staff attitude, politeness, helpfulness, and professionalism |
| Communication | Clarity, transparency, information, updates, and responses |
| Convenience | Ease of use, accessibility, simplicity, and process difficulty |
| Waiting Time | Waiting, queues, delays, speed, and response time |
| Pricing & Value | Price, cost, affordability, value, fees, billing, and payment |
| Personalisation | Tailored service, preferences, customisation, and recommendations |
| Overall | General experience, satisfaction, and overall impressions |

The topic keywords are predefined in the source code. This application does not use a trained topic-classification model to discover arbitrary new topics.

## 4. Workflow

### 4.1 Initialisation

At startup, the application:

-   downloads/checks the NLTK `vader_lexicon`
-   loads spaCy's `en_core_web_sm` model
-   creates a VADER `SentimentIntensityAnalyzer`
-   selects CUDA when available, otherwise uses CPU
-   loads the BERT sentiment tokenizer and model
-   loads the emotion-classification pipeline

The models used are:

| Component | Model |
| --- | --- |
| spaCy language processing | `en_core_web_sm` |
| VADER lexicon | NLTK `vader_lexicon` |
|Sentiment model | `nlptown/bert-base-multilingual-uncased-sentiment`|
|Emotion model | `j-hartmann/emotion-english-distilroberta-base`|

The models may need to be downloaded on the first run. Internet connection is required during initial setup.

### 4.2 Input validation

`validate_text(text)` checks that:

-   the input is a non-empty string
-   it contains at least 5 non-whitespace characters
-   it is no longer than 10,000 characters
-   it contains at least 3 alphabetic characters
-   alphabetic characters account for at least 20% of the input

Invalid input raises a Gradio error message.

### 4.3 Text cleaning

`clean_text(text)` :

-   decodes HTML entities
-   removes HTML tags
-   removes URLs
-   removes email addresses
-   removes selected control characters
-   normalises repeated whitespace

The cleaned text is used for topic extraction. The cleaning function does not perform stemming or lemmatisation.

### 4.4 Clause splitting

`split_into_clauses(text)` splits the feedback at sentence punctuation and selected contrastive conjunctions, such as `but`, `however`, `although`, `though`, `yet`, `nevertheless`, and `whereas`.

This prevents the model from carrying one clause's sentiment over to another.

### 4.5 Topic phrase extraction

`extract_topic_phrases(text)` uses spaCy and a case-insensitive `PhraseMatcher`.

For each clause:

1.  spaCy tokenises the clause
2.  The `PhraseMatcher` matcher identifies occurrences of configured topic keywords
3.  For each matched topic, the code selects a context window extending up to 8 tokens before and 8 tokens after each match
4.  Selected token ranges are combined into phrase text
5.  Duplicate topic/phrase pairs are removed

The function returns a dataframe with:

-   `Topic`
-   `Phrase`
-   `Clause`

A phrase is a context window around a matched keyword, not necessarily a complete grammatical sentence or a perfectly isolated aspect statement.

If no configured topic keyword is found, the function returns an empty dataframe.

## 5. Sentiment analysis

### 5.1 VADER

`compute_vader(text)` returns the VADER compound score.

The compound score is a normalised sentiment score in the range **-1 to +1**:

-   values closer to -1 indicate more negative sentiment
-   values around 0 indicate neutral or mixed sentiment
-   values closer to +1 indicate more positive sentiment

**VADER is lexicon-based and rule-based. It does not return a probability or model-confidence score.**

Source link: https://www.nltk.org/api/nltk.sentiment.SentimentIntensityAnalyzer.html

### 5.2 BERT sentiment analysis

`compute_bert(text)` uses the
`nlptown/bert-base-multilingual-uncased-sentiment` model.

The implementation:

1.  tokenises the text
2.  truncates the input to a maximum of 512 tokens
3.  runs the model in inference mode
4.  applies softmax to obtain probabilities for 5 sentiment classes
5.  calculates a continuous sentiment score using the class weights below (the continuous BERT score is the probability-weighted sum of these weights. It therefore falls between -1 and +1.)
6.  returns the score, predicted class label, and probability of the  predicted class

| Class index | Sentiment label | Score weight |
| --- | --- | --- |
| 0 | Very Negative | -1.0 |
| 1 | Negative | -0.5 |
| 2 | Neutral | 0.0 |
| 3 | Positive | +0.5 |
| 4 | Very Positive | +1.0 |

For example, suppose BERT analyses the phrase *"staff were helpful"* and predicts the following probabilities:

- Very Negative (-1): 5%
- Negative (-0.5): 10%
- Neutral (0): 15%
- Positive (+0.5): 60%
- Very Positive (+1): 10%

Then, the `score` is calculated as:

BERT score = (-1.0 * 0.05) + (-0.5 * 0.10) + (0.0 * 0.15) + (0.5 * 0.60) + (1.0 * 0.10)

BERT score = 0.275

which falls in range [-1, +1] and maps to `Positive` label.

The weighted sum converts BERT's five sentiment probabilities into one continuous numerical score in range [-1, +1]. This makes it easier to measure sentiment strength and direction (negative to positive).

The predicted sentiment label is the class with the highest probability. `BERT Confidence` is the softmax probability assigned to that predicted class. It is a model probability, not a guarantee that the prediction is correct.

Source link: https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment

### 5.3 Emotion detection

`compute_emotion(text)` uses the `j-hartmann/emotion-english-distilroberta-base` model.

The source passes up to the first 3,000 characters to the emotion pipeline, with truncation enabled. It returns:

-   The predicted emotion label
-   The confidence score associated with that label

`Emotion Confidence` is the emotion classifier's score for its predicted label. It is NOT a sentiment score and cannot be compared with VADER or BERT sentiment scores.

Source link: https://huggingface.co/j-hartmann/emotion-english-distilroberta-base

### 5.4 Sentiment remark thresholds

`sentiment_remark(score)` maps a continuous sentiment score to a text label.

| Score range | Remark |
|--- | --- |
| score \<= -0.60 | Very Negative |
| -0.60 \< score \<= -0.20 | Negative |
| -0.20 \< score \< +0.20 | Neutral |
| +0.20 \<= score \< +0.60 | Positive |
| score \>= +0.60 | Very Positive |

The BERT class label returned by the model is based on the highest-probability class. The topic-level `Remark` is separately generated from the aggregated BERT score using these thresholds. These two methods can occasionally produce different labels.

## 6. Analysis engine

`analyse_feedback(user_text)` orchestrates the processing pipeline.

### 6.1 Phrase-level analysis

For every extracted topic phrase, the function calculates:

-   VADER compound score
-   BERT continuous score
-   BERT predicted sentiment remark
-   BERT confidence
-   Predicted emotion
-   Emotion confidence

The detailed results dataframe contains:

| Column | Description |
| --- | --- |
| `Topic` | Matched CX topic |
| `Phrase` | Extracted context phrase |
| `VADER` | VADER compound score |
| `BERT` | BERT continuous sentiment score |
| `Remark` | BERT's predicted five-class sentiment label |
| `Emotion` | Predicted emotion |
| `Emotion Confidence` | Confidence returned by the emotion model |
| `BERT Confidence` | Probability of BERT's predicted sentiment class |

Scores and confidence values are rounded to 3 decimal places in the detailed results.

### 6.2 Topic-level aggregation

The function iterates through all eight configured topics.

For a topic with extracted phrases:

-   `VADER` is the arithmetic mean of the phrase-level VADER scores
-   `BERT` is the arithmetic mean of the phrase-level BERT scores
-   `Remark` is derived from the mean BERT score using `sentiment_remark()`
-   `Emotion` is the most frequently occurring emotion label

For a topic that was not detected:

-   `Mentioned` is set to `False`
-   VADER and BERT are set to `0.0`
-   Remark is `Not mentioned`
-   Emotion is `Not detected`

**Important:** A score of 0 for a topic that was not mentioned is a placeholder, it is not an evidence of neutral customer sentiment. Use the `Mentioned` column to distinguish these cases.

### 6.3 CX-level score aggregation

The CX summary is calculated from the topic-level dataframe.

The code:

1.  keeps only topics where `Mentioned` is `True`
2.  calculates the arithmetic mean of the topic-level VADER scores
3.  calculates the arithmetic mean of the topic-level BERT scores

The resulting metrics are:

-   `CX VADER Score`
-   `CX BERT Score`

Each mentioned topic contributes equally to the CX average, regardless of how many phrases were extracted for that topic.

If no topic was mentioned, both CX scores are set to `0.0`. In that case, `0.0` should be interpreted as no available topic evidence, not as a neutral CX assessment.

## 7. Gradio interface

The application provides a Gradio UI titled `AI-powered Customer Experience (CX) Analytics`, comprising:
1. **Enter Customer Feedback** – multiline textbox for entering customer feedback
2. **Analyse Feedback** – button to trigger the analysis
3. **CX Summary** – displays VADER and BERT CX scores with sentiment labels (Very Positive, Positive, Neutral, Negative, Very Negative)
4. **VADER and BERT CX Scores** – horizontal grouped bar graph comparing sentiment scores across detected topics
5. **CX Topic-wise Sentiment Analysis** – dataframe displaying topic-level sentiment scores, remarks and emotions
6. **Detailed Topic Analysis** – dataframe displaying extracted phrases, sentiment scores, detected emotions and confidence values

The source uses `demo.launch(share=True)`, which requests a shareable
Gradio URL. For local-only use, this can be changed to `demo.launch()`
if localhost is accessible in the execution environment.

## 8. Running the application

### 8.1 Requirements

Install the packages in `requirements.txt`, and install the spaCy language model:

``` bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 8.2 Start

Run:

``` bash
python cxa.py
```

Open the Gradio URL printed in the terminal.

### 8.3 Hardware

The code automatically uses CUDA when PyTorch reports that a CUDA device is available. Otherwise, it runs on CPU. GPU availability can improve inference speed, but a GPU is not mandatory.

## 9. Dependencies

| Package | Use |
| --- | --- |
| `numpy` | Numerical operations |
| `pandas` | Dataframe creation and aggregation |
| `spacy` | Text processing and phrase matching |
| `nltk` | VADER sentiment analysis |
| `gradio` | Web-based user interface |
| `torch` | Model inference and tensor operations |
| `transformers` | Loading and running the BERT and emotion models |
| `matplotlib` | Plotting the bar graph |

## 10. Testing the application

To explore and test the application with sample customer feedback across different business cases, refer to `Sample user feedback.docx`.

## 11. Limitations and interpretation notes

1. **Keyword-based extraction**: Only topics matching configured keywords are detected, unlisted terms may be missed. The configured keywords are customised for CX Analytics applications.
2. **Context window**: The 8-token window may include irrelevant words.
3. **Clause splitting**: Rule-based splitting may not handle sarcasm or complex sentences.
4. **Language coverage**: Topic extraction and emotion detection are English-focused, despite BERT's multilingual support.
5. **Predicted sentiment is not ground truth of user satisfaction**: Model scores estimate expressed sentiment, not actual customer satisfaction.
6. **Confidence limitations**: BERT and emotion confidence values do not guarantee prediction accuracy.
7. Unmentioned topics: Zero values assigned to unmentioned topics are placeholders. They cannot be interpreted as neutral sentiment.
8. **Version dependency**: Changes in model or library versions may affect compatibility and results.

## 12. Troubleshooting

### spaCy model not found

Run:

``` bash
python -m spacy download en_core_web_sm
```

### NLTK VADER lexicon missing

Run:

``` python
import nltk
nltk.download("vader_lexicon")
```

### Hugging Face model download or loading fails

Check internet access, Hugging Face availability, available disk space, and whether the selected models can be downloaded in the environment.

### PyTorch uses CPU instead of GPU

Verify PyTorch CUDA compatibility and GPU drivers. The application falls back to CPU if CUDA is unavailable.

### Gradio cannot access localhost

Some hosted notebook or restricted environments cannot expose localhost directly. The source uses `share=True` to request a shareable link. In other environments, configure the launch settings according to the hosting platform's requirements.
