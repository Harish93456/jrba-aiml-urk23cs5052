# AI Usage Log

This document explains how I used AI during different stages of my project. I used AI to understand the requirements, get coding suggestions and solve problems. I tested the suggestions by running my code and checking the results.

| No. | Task | Prompt / Request Summary | AI Response Used | How I Checked the Result | Accuracy |
|---|---|---|---|---|---|
| 1 | Task 1 - Data Cleaning | Help me clean the customer dataset using pandas and apply the required data cleaning rules. | AI suggested loading the data, handling missing values, removing invalid records and preparing a clean dataset. | I ran `prep.py` and checked that the raw dataset had 621 rows and the cleaned dataset had 600 rows. I also checked missing values and generated output files. | Yes |
| 2 | Task 1 - EDA | Help me analyse customer churn and create useful charts to understand the data. | AI suggested calculating churn rates for different customer groups and creating visualizations. | I checked the overall churn rate of 26.3% and reviewed the generated charts and group-wise churn statistics. | Yes |
| 3 | Task 2 - Machine Learning | Guide me in building machine learning models to predict customer churn using the given dataset. | AI suggested using different classification models, preprocessing pipelines and suitable evaluation metrics. | I trained the models and compared their accuracy, precision, recall, F1-score and confusion matrices. | Yes |
| 4 | Task 2 - Model Evaluation | Help me understand and implement cross-validation, data leakage testing and fairness evaluation. | AI explained how to perform five-fold cross-validation, check for data leakage and compare model results across customer groups. | I checked the cross-validation F1-score and compared the predictions for rural and urban customers. | Yes |
| 5 | Task 3 - Ticket Classification | Help me build a customer support ticket classification system using TF-IDF and Multinomial Naive Bayes. | AI suggested cleaning ticket text, using TF-IDF features and classifying tickets with Multinomial Naive Bayes. It also explained how to handle uncertain predictions. | I tested different ticket messages, checked the confusion matrix and verified the accuracy of 0.967 and macro F1-score of 0.963. | Yes |
| 6 | Task 4 - Bug Fixing and Testing | Help me identify and fix the bugs in ml_utils.py and write test cases using pytest. | AI helped me understand the causes of the six bugs and suggested corrections and additional test cases. | I ran `python -m pytest -v`. All 15 tests passed, and I checked that the GitHub Actions workflow showed a green tick. | Yes |

## Reflection

1. AI helped me understand the project requirements and provided useful suggestions while I was developing the application.
2. I checked the suggested solutions by running the programs, testing the functions and comparing the actual outputs.
3. Through this project, I learned that AI is a helpful learning tool, but it is important to understand and verify the results before using them.