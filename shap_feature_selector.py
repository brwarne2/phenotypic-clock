import shap
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

class SHAPFeatureSelector:
    def __init__(self, model, top_n=10, tune_top_n=False, scoring=accuracy_score):
        self.model = model
        self.top_n = top_n
        self.tune_top_n = tune_top_n
        self.scoring = scoring
        self.selected_features_ = []

    def fit(self, X, y):
        self.model.fit(X, y)
        self.explainer_ = shap.TreeExplainer(self.model)
        raw_shap_values = self.explainer_.shap_values(X)

        # Use the first output for binary/multiclass classifiers
        if isinstance(raw_shap_values, list):
            shap_vals = raw_shap_values[0]
        else:
            shap_vals = raw_shap_values

        self.X_ = X  # Save for plotting
        self.shap_values_ = shap.Explanation(
            values=shap_vals,
            data=X.values,
            feature_names=X.columns
        )

        shap_importance = np.mean(np.abs(shap_vals), axis=0)
        self.feature_ranks_ = np.argsort(shap_importance)[::-1]

        if self.tune_top_n:
            self.top_n = self._tune_top_features(X, y, self.feature_ranks_)

        self.selected_features_ = X.columns[self.feature_ranks_[:self.top_n]]


    def transform(self, X):
        return X[self.selected_features_]

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

    def _tune_top_features(self, X, y, ranked_indices):
        best_score = -np.inf
        best_n = self.top_n

        for n in range(5, min(100, len(ranked_indices)) + 1, 5):
            top_features = X.columns[ranked_indices[:n]]
            X_train, X_val, y_train, y_val = train_test_split(X[top_features], y, test_size=0.2, random_state=42)
            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_val)
            score = self.scoring(y_val, preds)

            if score > best_score:
                best_score = score
                best_n = n

        return best_n

    def plot_importance(self, max_display=40):
        """Plot bar and summary SHAP importance plots."""
        if not hasattr(self, 'shap_values_') or not hasattr(self, 'explainer_'):
            raise ValueError("You must call `fit` before plotting SHAP values.")

        print("SHAP Bar Plot (Mean Absolute Importance):")
        shap.plots.bar(self.shap_values_, max_display=max_display)
        plt.show()

        print("SHAP Summary Plot (Beeswarm):")
        shap.summary_plot(self.shap_values_, self.X_, plot_type="dot", max_display=max_display)

