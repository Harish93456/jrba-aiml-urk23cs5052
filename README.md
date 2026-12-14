
# Malligai Fibernet - AI/ML Developer JRBA

## Project Overview

This project is developed as part of the Job Role Based Assessment (JRBA) for the AI/ML Developer role.

It uses customer data from Malligai Fibernet to clean data, explore customer churn patterns, train machine learning models and classify customer support tickets.

## Technologies Used

- Python 3.12
- Pandas
- Scikit-learn
- Matplotlib
- Pytest

## Project Structure

- prep.py - Customer data cleaning and exploratory data analysis.
- train.py - Customer churn prediction and model evaluation.
- tickets.py - NLP-based support ticket classification.
- ml_utils.py - ML helper functions.
- data/ - Original customer and ticket datasets.
- tests/ - Automated tests.

## How to Run

Activate the virtual environment before running commands.

### Available Commands

| Command | Purpose |
|---|---|
| `python prep.py` | Cleans customer data and generates EDA charts. |
| `python train.py` | Trains and evaluates customer churn prediction models. |
| `python tickets.py "Net not working since morning"` | Classifies a support ticket. |

## Machine Learning Models

The churn prediction module compares:
- Dummy Classifier
- Logistic Regression
- Balanced Logistic Regression
- Decision Tree Classifier

The ticket classification module uses TF-IDF and Multinomial Naive Bayes.

Uncertain tickets are sent to a human support agent for review.

## Testing

Run the automated tests using:

`python -m pytest -v`
