"""Plain-language vocabulary used by the explanation layer.

Everything here is *static* reference text (what an algorithm is, what a metric
means). Dataset-specific sentences are produced in ``views.py`` from the run's
own evidence.
"""
from __future__ import annotations

ALGORITHMS = {
    "logistic_regression": ("Logistic Regression", "Linear model",
        "Combines the input features with weights to estimate the probability of each class. Simple, fast and easy to interpret."),
    "naive_bayes": ("Naive Bayes", "Probabilistic model",
        "Uses class probabilities and assumes features act independently. Very fast, works well on small datasets."),
    "decision_tree": ("Decision Tree", "Tree model",
        "Asks a sequence of yes/no questions about the features to reach a prediction. Easy to read but can over-fit."),
    "random_forest": ("Random Forest", "Ensemble of trees",
        "Builds many decision trees on random samples and averages their answers. Robust and usually accurate."),
    "extra_trees": ("Extra Trees", "Ensemble of trees",
        "Like a random forest but with more randomness in how trees split, which can reduce over-fitting."),
    "gradient_boosting": ("Gradient Boosting", "Boosted trees",
        "Builds trees one after another, each correcting the mistakes of the previous ones. Often very accurate."),
    "hist_gradient_boosting": ("Hist Gradient Boosting", "Boosted trees",
        "scikit-learn's fast histogram-based boosting. Builds trees in sequence, each fixing the previous ones' mistakes; very strong on tabular data."),
    "voting_ensemble": ("Voting Ensemble", "Blend of models",
        "Combines Hist Gradient Boosting, Random Forest and Extra Trees and averages their predictions, which usually beats any single one."),
    "xgboost": ("XGBoost", "Boosted trees",
        "A fast, optimised gradient-boosting library that is popular for tabular data."),
    "lightgbm": ("LightGBM", "Boosted trees",
        "A fast gradient-boosting library that handles larger datasets efficiently."),
    "catboost": ("CatBoost", "Boosted trees",
        "A gradient-boosting library designed to work well with categorical features."),
    "svm": ("Support Vector Machine", "Kernel model",
        "Finds the boundary that best separates the classes, even when the boundary is curved."),
    "svr": ("Support Vector Regression", "Kernel model",
        "Fits a smooth curve that stays within a tolerance of the observed values."),
    "knn": ("K-Nearest Neighbours", "Distance-based model",
        "Predicts by looking at the most similar rows in the training data."),
    "linear_regression": ("Linear Regression", "Linear model",
        "Fits a straight-line (weighted-sum) relationship between the features and the target."),
    "ridge": ("Ridge Regression", "Linear model",
        "Linear regression with a penalty that keeps weights small, which helps when features overlap."),
    "lasso": ("Lasso Regression", "Linear model",
        "Linear regression that can shrink unhelpful features to zero, acting as built-in feature selection."),
    "elastic_net": ("Elastic Net", "Linear model",
        "A blend of Ridge and Lasso penalties for stable, sparse linear models."),
}

PARAMETERS = {
    "C": "How closely the model is allowed to follow the training data (higher = closer, but riskier).",
    "max_iter": "Maximum number of optimisation steps allowed.",
    "solver": "Optimisation method used to fit the model.",
    "n_estimators": "How many small decision trees are built and combined (more = steadier, but slower).",
    "max_depth": "How many questions deep each tree may go (None = no limit). Deeper trees notice more detail but can memorise noise.",
    "min_samples_leaf": "The fewest rows allowed at the end of a branch. Higher values keep the model simpler and less likely to memorise.",
    "learning_rate": "How big a step each new tree takes to fix earlier mistakes. Smaller steps are slower but safer.",
    "num_leaves": "Maximum number of leaves per tree.",
    "iterations": "Number of boosting rounds.",
    "depth": "Depth of each tree.",
    "n_neighbors": "How many similar rows are consulted for each prediction.",
    "weights": "Whether closer neighbours count more (distance) or equally (uniform).",
    "gamma": "How far the influence of a single training row reaches.",
    "epsilon": "Size of the error tolerance band.",
    "alpha": "Penalty strength (higher = simpler model).",
    "l1_ratio": "Mix between Lasso (1.0) and Ridge (0.0) penalties.",
    "var_smoothing": "Small value added for numerical stability.",
    "random_state": "A fixed starting number so you get the same result every time you re-run.",
    "kernel": "Shape of the decision boundary.",
    "subsample": "Share of rows used to grow each tree.",
    "colsample_bytree": "Share of columns used to grow each tree.",
    "max_iter": "How many rounds of learning are allowed.",
    "max_leaf_nodes": "The most end-points each tree may have (more = more detailed).",
    "l2_regularization": "A penalty that discourages over-complicated models.",
    "max_features": "How many columns each tree may look at when choosing a split.",
    "target_transform": "Whether the target is put on a log scale first (helps when a few values are huge).",
    "min_child_weight": "Minimum amount of data needed to make a new split (higher = more cautious).",
    "reg_lambda": "A penalty that discourages over-complicated models.",
}

METRICS = {
    "accuracy": ("Accuracy", "Share of all predictions that were correct."),
    "balanced_accuracy": ("Balanced accuracy", "Average accuracy across classes, so a rare class counts as much as a common one."),
    "f1": ("F1 score", "Balance between precision and recall (1.0 is perfect)."),
    "macro_f1": ("Macro F1", "F1 averaged over classes so every class counts equally."),
    "weighted_f1": ("Weighted F1", "F1 averaged over classes, weighted by how common each class is."),
    "precision": ("Precision", "When the model predicts the positive class, how often it is right."),
    "recall": ("Recall", "Of all real positive cases, how many the model found."),
    "roc_auc": ("ROC-AUC", "How well the model ranks positive cases above negative ones (0.5 = guessing, 1.0 = perfect)."),
    "average_precision": ("Average precision", "Quality of the ranking of positives, useful when the positive class is rare."),
    "log_loss": ("Log loss", "Penalises confident wrong predictions (lower is better)."),
    "rmse": ("RMSE", "Typical size of prediction errors, in the target's own units (lower is better)."),
    "mae": ("MAE", "Average absolute prediction error, in the target's own units (lower is better)."),
    "r2": ("R²", "How much of the ups and downs in the target the model can explain (1.0 = all of it, 0 = no better than always guessing the average)."),
}
LOWER_IS_BETTER = {"log_loss", "rmse", "mae"}

STAGES = [
    ("M3", "Data preprocessing", "Cleans the data, handles missing values and outliers, and encodes text columns."),
    ("M4", "Feature engineering & selection", "Decides which columns are useful and creates helpful new ones."),
    ("M5", "Algorithm selection", "Tests many algorithms fairly with cross-validation and ranks them."),
    ("M6", "Hyperparameter optimisation", "Tunes the settings of the most promising algorithms."),
    ("M7", "Model training", "Trains the chosen model on the training rows."),
    ("M8", "Evaluation", "Measures the final model on rows it has never seen."),
]


def algo_name(algorithm_id: str) -> str:
    return ALGORITHMS.get(str(algorithm_id), (str(algorithm_id).replace("_", " ").title(), "", ""))[0]


def algo_family(algorithm_id: str) -> str:
    return ALGORITHMS.get(str(algorithm_id), ("", "Model", ""))[1]


def algo_about(algorithm_id: str) -> str:
    return ALGORITHMS.get(str(algorithm_id), ("", "", ""))[2]


def metric_label(key: str) -> str:
    return METRICS.get(key, (str(key).replace("_", " ").title(), ""))[0]


def metric_about(key: str) -> str:
    return METRICS.get(key, ("", ""))[1]
