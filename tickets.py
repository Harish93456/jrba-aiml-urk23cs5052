# AI-assisted (ChatGPT), reviewed and tested by me.
# Task 3: NLP Ticket Classification

import re
import sys

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Four complaint categories
CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]

# AI-assisted (ChatGPT), reviewed and tested by me.
def clean_text(text):
    """Clean complaint text before converting it into numerical features."""

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9 ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

# AI-assisted (ChatGPT), reviewed and tested by me.
def build_text_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2)
            )
        ),
        (
            "nb",
            MultinomialNB(alpha=0.1)
        )
    ])

# AI-assisted (ChatGPT), reviewed and tested by me.
def train_and_evaluate(df):
    """Train the ticket classifier and evaluate its performance."""

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test

# AI-assisted (ChatGPT), reviewed and tested by me.
def top_words(model, category, n=5):
    """Return the most important words for a category."""

    nb = model.named_steps["nb"]

    words = model.named_steps["tfidf"].get_feature_names_out()

    category_index = list(nb.classes_).index(category)

    log_probabilities = nb.feature_log_prob_[category_index]

    indices = sorted(
        range(len(words)),
        key=lambda i: (-log_probabilities[i], words[i])
    )

    return [words[i] for i in indices[:n]]

# AI-assisted (ChatGPT), reviewed and tested by me.
def predict_ticket(model, text, min_confidence=0.5):
    """Predict a category or request human review."""

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()

    probability = float(probabilities[best_index])

    category = str(model.classes_[best_index])

    if probability < min_confidence:
        category = "needs_human"

    return category, round(probability, 2)

# AI-assisted (ChatGPT), reviewed and tested by me.
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    ticket_text = " ".join(argv)

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()

    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(
        model,
        ticket_text
    )

    if category == "needs_human":
        print(
            f"{category} ({probability:.2f}) "
            "- send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())