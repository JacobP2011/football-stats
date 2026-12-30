import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

MODELS = {
    "Goal difference": {
        "Linear regression": LinearRegression,
        "Random forest": lambda: RandomForestRegressor(n_estimators=50, random_state=42),
    },
    "Goals for": {
        "Linear regression": LinearRegression,
        "Random forest": lambda: RandomForestRegressor(n_estimators=50, random_state=42),
    },
    "Goals against": {
        "Linear regression": LinearRegression,
        "Random forest": lambda: RandomForestRegressor(n_estimators=50, random_state=42),
    },
    "Win": {
        "Logistic regression": lambda: LogisticRegression(max_iter=1000),
        "Random forest": lambda: RandomForestClassifier(n_estimators=50, random_state=42),
    },
}


def compare_models(data, features, target, model_names):
    """Fit independent estimators and score them on the same held-out matches."""
    labels = data[target]
    if target == "Win" and (labels.nunique() < 2 or labels.value_counts().min() < 2 or len(data) < 5):
        raise ValueError("Need at least five matches and two examples of each outcome for classification.")
    train, test = train_test_split(
        data, test_size=0.25, random_state=42, stratify=labels if target == "Win" else None,
    )
    actual = test[target]
    predictions = test[["Date", "Opponent", target]].rename(columns={target: "Actual"}).copy()
    scores = {}
    feature_contributions = {}
    for name in model_names:
        model = MODELS[target][name]()
        model.fit(train[features], train[target])
        predicted = model.predict(test[features])
        predictions[name] = predicted.round(2)
        if hasattr(model, "feature_importances_"):
            weights = model.feature_importances_
        elif hasattr(model, "coef_"):
            weights = model.coef_
            if target == "Win":
                weights = abs(weights)
            if weights.ndim > 1:
                weights = weights.mean(axis=0)
        else:
            weights = None
        if weights is not None:
            feature_contributions[name] = pd.Series(weights, index=features)
        if target == "Win":
            scores[name] = {"Accuracy": accuracy_score(actual, predicted),
                            "F1 (win)": f1_score(actual, predicted, zero_division=0)}
        else:
            scores[name] = {"MAE (goals)": mean_absolute_error(actual, predicted),
                            "MSE (goals²)": mean_squared_error(actual, predicted)}
    contributions = pd.DataFrame(feature_contributions).rename_axis("Feature")
    return (
        pd.DataFrame(scores).rename_axis("Metric"),
        predictions.sort_values("Date"),
        contributions,
    )
