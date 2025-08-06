import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    mean_squared_log_error,
)
from shap_feature_selector import SHAPFeatureSelector
from nhanes_preprocessor import NHANESPreprocessor
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings("ignore")


def plot_pred_vs_true(y_true, y_pred, model_name, sample_size=100):
    """
    Scatter plot of a random sample of true vs. predicted values,
    with a 45° reference line.
    """
    idx = np.random.choice(len(y_true), size=sample_size, replace=False)
    true_samp = y_true.iloc[idx] if hasattr(y_true, "iloc") else y_true[idx]
    pred_samp = y_pred[idx]

    mn = min(true_samp.min(), pred_samp.min())
    mx = max(true_samp.max(), pred_samp.max())

    plt.figure(figsize=(5, 5))
    plt.scatter(true_samp, pred_samp, alpha=0.7)
    plt.plot([mn, mx], [mn, mx], 'r--', linewidth=1)
    plt.xlabel("True Age")
    plt.ylabel("Predicted Age")
    plt.title(f"{model_name}: True vs Pred (n={sample_size})")
    plt.tight_layout()
    plt.show()


def main():
    # --- Load and preprocess data ---
    df = pd.read_csv('merged_2017_NHANES.csv')
    df = df[df['RIDAGEYR']>18]
    df = df.drop(columns=['WTSSGP2Y'])
    # good_features = [
    #     'LBXSAPSI','LBXSCR','LBXSGL','LBXSBU','LBXSCH','LBXSTR','LBXSTP','LBDSIRSI',
    #     'LBXSAL','BMXWT','LBXBPB','BMXWAIST','LBXGH','LBXBCD','BMXHT','BPXSY3',
    #     'URDACT','BPXCHR','RIDETH1','RIAGENDR','BPXML1','LBXVIDMS','BMXLEG',
    #     'LBDBCDLC','LBXTC','BPXDI3','BPXSY1','BPXPLS','LBXTHG','LBDTIB','LBXBMN',
    #     'URDACT_x','URXUCR_x','BPXHIP','LBXUIB','BMXBMI','LBXVE3MS','LBXHSCRP',
    #     'RIDRETH1','LBXIRN','LBDPCT','LBXBSE','LBDR','URXUCD','LBXEST','LBXSHBG',
    #     'LBXTST','LBXSOSSI','LBXBCO','LBXRDW','LBXSF4SI','LBXSTR','SSFIM',
    #     'URXCOTT','LBXSCH','LBXSGTSI'
    # ]
    # X = df.filter(items=good_features)
    X = df.iloc[:, :-1]
    X = df.drop(columns='RIDAGEYR')
    y = df['RIDAGEYR']

    preprocessor = NHANESPreprocessor()
    preprocessor.fit(X)
    X_clean = preprocessor.transform(X)

    # --- Define sklearn models ---
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": RidgeCV(),
        "Lasso": LassoCV(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "SVR": SVR(),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            random_state=42,
            early_stopping=True,
            activation="relu",
            solver='adam',
            batch_size=64,
            n_iter_no_change=10
        )
    }

    # --- K-Fold Cross-Validation ---
    k = 5
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    results = {name: [] for name in models}

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_clean)):
        print(f"\n==== Fold {fold+1}/{k} ====")
        X_train, X_test = X_clean.iloc[train_idx], X_clean.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # SHAP Feature Selector
        selector = SHAPFeatureSelector(
            model=RandomForestRegressor(),
            top_n=20,
            tune_top_n=False
        )
        selector.fit(X_train, y_train)
        X_train_sel = selector.transform(X_train)
        X_test_sel = selector.transform(X_test)
        selector.plot_importance()

        # --- PCA down to 3 components ---
        pca = PCA(n_components=5, random_state=42)
        X_train_sel = pca.fit_transform(X_train)
        X_test_sel  = pca.transform(X_test)

        # Train & evaluate each model
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train_sel, y_train)
            y_pred = model.predict(X_test_sel)

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            medae = median_absolute_error(y_test, y_pred)
            pearson_r, _ = pearsonr(y_test, y_pred)
            msle = (
                mean_squared_log_error(y_test, y_pred)
                if np.all(y_test >= 0) and np.all(y_pred >= 0)
                else None
            )

            results[name].append({
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "R2": r2,
                "MedianAE": medae,
                "PearsonR": pearson_r,
                "MSLE": msle
            })

            # visualize true vs. predicted on the last fold
            if fold == k - 1:
                plot_pred_vs_true(
                    y_test.reset_index(drop=True),
                    np.array(y_pred),
                    model_name=name,
                    sample_size=100
                )

    # --- Aggregate results ---
    summary = {
        name: pd.DataFrame(mets).mean()
        for name, mets in results.items()
    }
    summary_df = pd.DataFrame(summary).T

    print("\n=== Cross-Validated Performance ===")
    print(summary_df.round(3))

    # --- Plotting comparison bar plots ---
    metrics_to_plot = ["MAE", "RMSE", "R2", "PearsonR"]
    for metric in metrics_to_plot:
        plt.figure(figsize=(10, 5))
        sns.barplot(x=summary_df.index, y=summary_df[metric])
        plt.title(f'{metric} Comparison Across Models')
        plt.ylabel(metric)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()
