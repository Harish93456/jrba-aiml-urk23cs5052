# Model Card - Malligai Fibernet

## 1. What the model does

Write in your own words:
- What customer churn means.
- Why Malligai Fibernet needs churn prediction.
- Which model you recommend and why.

## 2. Data

Explain:
- Original dataset: 621 customers.
- Cleaned dataset: 600 customers.
- Selected features: 8.
- Training records: 450.
- Testing records: 150.
- Target column: churned.

## 3. Results

Add your actual results:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 |
| leakage | 0.993 | 1.000 | 0.975 | 0.987 |

Explain why you selected your recommended model.

## 4. Fairness check

Explain the difference between Rural and Urban recall.

Rural recall: 0.500
Urban recall: 0.682

Discuss why this difference needs investigation.

## 5. Limitations and safe use

Explain:
- Why predictions can be incorrect.
- Why final_bill_raised causes data leakage.
- Why humans must review retention decisions.
- Why subgroup performance should be monitored.