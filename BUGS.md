
# Malligai Fibernet - Bug Fix Report

This document records the six bugs identified in the original ml_utils.py file. Each bug was investigated, tested, corrected and committed separately.

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels() | Uppercase values and extra spaces caused KeyError. | The function used the original input directly as a dictionary key without normalization. | Applied strip().lower() before dictionary lookup. | The test raised KeyError: 'Yes' before the fix and passed after it. |
| 2 | split_and_scale() | Explain how fitting the scaler before splitting causes data leakage. | The original StandardScaler was fitted on the complete dataset. | Split first and fit only on X_train. | Inspected the original code and checked that the transformed training mean was approximately zero. |
| 3 | apply_threshold() | A probability equal to the threshold was classified as 0. | The function used > instead of >=. | Changed the comparison to >=. | My tests returned [0] instead of [1] for 0.5. |
| 4 | confusion_counts() | False positives and false negatives were counted incorrectly. | The original conditions swapped FP and FN. | Corrected the actual and predicted label conditions. | Received (3, 2, 1, 2) instead of (3, 1, 2, 2). |
| 5 | precision_recall() | Division by zero caused an exception. | The denominators were not checked before division. | Return 0.0 when the denominator is zero. | My test produced ZeroDivisionError. |
| 6 | f1() | The F1 score was mathematically incorrect. | The original function used arithmetic mean instead of harmonic mean. | Implemented the harmonic mean formula. | Received 0.75 instead of the expected 0.667 for precision 1.0 and recall 0.5. |
