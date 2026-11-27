# Model card — Sentinel AI v1

**Intended use:** educational demonstration of predictive maintenance and model selection; human inspection prioritization in a simulated environment. Not suitable for operational or safety-critical decisions.

**Data:** simulator in `sentinel/data.py`, 360 primary and 60 shifted machines, six hourly sensors, four failure modes (thermal, bearing, hydraulic, abrupt/weak precursor), and healthy histories. No real equipment data. The simulator includes machine-level heterogeneity, varying loads and benign transients. Failure prevalence in the simulated fleet is deliberately higher than many real fleets. Evaluation is at the window level unless specified.

**Selected estimator:** histogram gradient boosting, probability sigmoid calibration, alert threshold selected on separate validation group for F2. CNN and logistic regression are retained as comparators.

**Performance:** `artifacts/metrics.json` is the machine-readable reference. AP 0.671, ROC-AUC 0.876, Brier 0.036; shifted AP 0.606. Results are conditional on simulator assumptions and one fixed split. Machine-cluster bootstrap accounts for dependence among windows, not training variability.

**Interpretability:** replacing each complete channel history with its training median measures sensitivity of the selected estimator to that artificial perturbation. Positive deltas mean that replacement reduces the predicted risk. Negative deltas mean replacement increases risk. Neither is proof of physical causality. Correlated sensors may create unrealistic replacement inputs.

**Risk and limitations:** missed failures, false alarms, unknown external calibration, no handling of missing measurements, finite-input validation only, no safety assurance, no authentication, no automated shutdown. The offline dashboard is a fixed snapshot; its exploratory threshold does not change the API's validated threshold.

**Reproducibility:** simulator seed 42, split seed 7, shift seed 99, bootstrap seed 123, torch training seed 42. Exact floating-point results can vary by dependency version and platform. Reference run used Python 3.13.5 and CPU PyTorch 2.10.0. Docker and GitHub Actions recipes are provided but not executed in the reference environment.
