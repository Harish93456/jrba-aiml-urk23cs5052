
# Malligai Fibernet - Bug Fix Report

This document records the six bugs identified in the original ml_utils.py file. Each bug was investigated, tested, corrected and committed separately.

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels() |- What goes wrong: The program gives an error when the input contains capital letters or unwanted spaces.
- Cause: The function checks the input exactly as it is given, without cleaning it first.
- Fix: I removed extra spaces and converted the input into lowercase before checking it.
- How I found it: My test showed a KeyError before the correction and passed after I fixed the function.
| 2 | split_and_scale() | Explain how fitting the scaler before splitting causes data leakage. | The original StandardScaler was fitted on the complete dataset. | Split first and fit only on X_train. | Inspected the original code and checked that the transformed training mean was approximately zero. |
| 3 | apply_threshold() | A probability equal to the threshold was classified as 0. | The function used > instead of >=. | Changed the comparison to >=. | My tests returned [0] instead of [1] for 0.5. |
| 4 | confusion_counts() | False positives and false negatives were counted incorrectly. | The original conditions swapped FP and FN. | Corrected the actual and predicted label conditions. | Received (3, 2, 1, 2) instead of (3, 1, 2, 2). |
| 5 | precision_recall() | Division by zero caused an exception. | The denominators were not checked before division. | Return 0.0 when the denominator is zero. | My test produced ZeroDivisionError. |
| 6 | f1() | The F1 score was mathematically incorrect. | The original function used arithmetic mean instead of harmonic mean. | Implemented the harmonic mean formula. | Received 0.75 instead of the expected 0.667 for precision 1.0 and recall 0.5. |
