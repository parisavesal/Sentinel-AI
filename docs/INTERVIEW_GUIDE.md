# Interview guide

Before publishing, run the project yourself and understand each module. Be transparent about AI assistance and describe only work you actually performed.

**30-second explanation:** Sentinel AI is a predictive-maintenance portfolio prototype. It uses 24-hour multivariate sensor histories to estimate failure risk over the next 12 hours. It compares logistic regression, gradient boosting and a temporal CNN with disjoint machine groups, independent calibration and threshold selection. It serves calibrated predictions and sensitivity explanations through a local FastAPI service and dashboard. The data is synthetic.

**Why a group split?** Adjacent windows from one machine overlap substantially. Random window splitting would leak machine-specific information and inflate generalization metrics.

**Why average precision?** Positives are rare (about 7% in the test windows). AP summarizes precision across recall levels, and its no-skill reference is prevalence. ROC-AUC can look strong despite poor alert precision.

**How does a CNN work here?** Conv1d filters slide through time to learn local trends and interactions across six channels. Dilation expands the receptive field; pooling and linear layers produce a single logit. Weighted BCE addresses imbalance. The CNN did not beat the selected tree model on validation AP.

**What does calibration do?** It learns a sigmoid mapping from raw model logits to probabilities on separate machines. It is checked on held-out machines, and can still degrade under shift.

**Why threshold 0.11?** It maximized F2 on the validation group; F2 weights recall more heavily. It is not a universal maintenance threshold and would need real cost and safety constraints.

**What does the explanation mean?** Replace one sensor channel with its training median and measure how much estimated risk changes. This is perturbation sensitivity, not SHAP or a causal explanation.

**How did you test robustness?** Use a separate simulated fleet with extra noise and sensor offsets, without tuning the model. The selected model's AP fell from 0.671 to 0.606.

**What would you improve?** Evaluate on a public or real equipment benchmark, use grouped tuning and external temporal validation, add missing-data and sensor-drift monitoring, and model the actual cost of false alarms versus missed failures. Avoid calling it production-ready.

## Hands-on exercises before an interview

1. Re-run training and compare `artifacts/metrics.json` with the bundled results.
2. Change the CNN depth or learning rate and compare validation AP (keep test data untouched until final evaluation).
3. Use the dashboard to explain a high-risk and a low-risk machine. Inspect sensor history and perturbation scores.
4. Call the API using the supplied request JSON, change one sensor reading and observe the result.
5. Explain why more advanced algorithms do not necessarily perform better on small or structured datasets.
