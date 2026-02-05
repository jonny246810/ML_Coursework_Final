from src.data import load_config, load_train
import pandas as pd
import numpy as np
import yaml

from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from catboost import CatBoostRegressor

data_config = load_config("config/data.yaml")
models_config = load_config("config/models.yaml")

df_train = load_train(data_config)

X = df_train.drop(columns=["outcome"])
y = df_train["outcome"]

categorical_cols = ["cut", "color", "clarity"]
numeric_cols = [c for c in X.columns if c not in categorical_cols]

X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
feature_names = X_encoded.columns.tolist()

print("EXPLORATORY DATA ANALYSIS")


print(f"\nDataset shape: {df_train.shape}")
print(f"Categorical columns: {categorical_cols}")
print(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")

print(f"\nMissing values:")
missing = df_train.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "  None")

print("CORRELATION WITH TARGET (outcome)")

correlations = df_train[numeric_cols + ["outcome"]].corr()["outcome"].drop("outcome").sort_values(key=abs, ascending=False)
for feat, corr in correlations.items():
    bar = "x" * int(abs(corr) * 40)
    sign = "+" if corr >= 0 else "-"
    print(f"  {feat:12s} {sign}{abs(corr):.4f}  {bar}")

print("POLYNOMIAL FEATURE POTENTIAL")


poly_hits = []
for col in numeric_cols:
    linear_corr = np.corrcoef(df_train[col], y)[0, 1]
    squared_corr = np.corrcoef(df_train[col]**2, y)[0, 1]
    cubed_corr = np.corrcoef(df_train[col]**3, y)[0, 1]

    best_poly = max(abs(squared_corr), abs(cubed_corr))
    if best_poly > abs(linear_corr):
        degree = "squared" if abs(squared_corr) > abs(cubed_corr) else "cubed"
        poly_hits.append((col, linear_corr, squared_corr, cubed_corr, degree))

if poly_hits:
    print(f"\n  {'Feature':<12s} {'Linear':>8s} {'Squared':>8s} {'Cubed':>8s}  Best")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8}  ----")
    for col, lin, sq, cu, degree in sorted(poly_hits, key=lambda x: max(abs(x[2]), abs(x[3])), reverse=True):
        print(f"  {col:<12s} {lin:>+8.4f} {sq:>+8.4f} {cu:>+8.4f}   {degree}")
else:
    print("\n  No polynomial relationships detected.")

print("TRAINING MODELS FOR FEATURE IMPORTANCE")

en_conf = models_config["elasticnet"]
rf_conf = models_config["random_forest"]
xgb_conf = models_config["xgboost"]
cb_conf = models_config.get("catboost", {})

models = {
    "ElasticNet": ElasticNet(
        alpha=en_conf["alpha"],
        l1_ratio=en_conf["l1_ratio"],
        random_state=en_conf.get("random_state", 123)
    ),
    "RandomForest": RandomForestRegressor(
        n_estimators=rf_conf["n_estimators"],
        max_depth=rf_conf.get("max_depth", None),
        min_samples_split=rf_conf.get("min_samples_split", 2),
        min_samples_leaf=rf_conf.get("min_samples_leaf", 1),
        random_state=rf_conf.get("random_state", 123),
        n_jobs=-1
    ),
    "XGBoost": xgb.XGBRegressor(
        n_estimators=xgb_conf["n_estimators"],
        max_depth=xgb_conf["max_depth"],
        learning_rate=xgb_conf["learning_rate"],
        subsample=xgb_conf.get("subsample", 1.0),
        colsample_bytree=xgb_conf.get("colsample_bytree", 1.0),
        random_state=xgb_conf.get("random_state", 123),
        verbosity=0,
        n_jobs=-1
    ),
    "CatBoost": CatBoostRegressor(
        iterations=cb_conf.get("iterations", 500),
        learning_rate=cb_conf.get("learning_rate", 0.05),
        depth=cb_conf.get("depth", 4),
        random_state=cb_conf.get("random_state", 123),
        verbose=0
    )
}

fitted = {}
for name, model in models.items():
    print(f"  Training {name}...", end="", flush=True)
    model.fit(X_encoded, y)
    fitted[name] = model
    print(" done")

print("FEATURE IMPORTANCE BY MODEL")


importances = {}

importances["ElasticNet"] = np.abs(fitted["ElasticNet"].coef_)

importances["RandomForest"] = fitted["RandomForest"].feature_importances_

importances["XGBoost"] = fitted["XGBoost"].feature_importances_

importances["CatBoost"] = fitted["CatBoost"].feature_importances_

normalised = {}
for name, imp in importances.items():
    max_val = imp.max()
    normalised[name] = imp / max_val if max_val > 0 else imp

importance_df = pd.DataFrame({
    "feature": feature_names,
    "ElasticNet": normalised["ElasticNet"],
    "RandomForest": normalised["RandomForest"],
    "XGBoost": normalised["XGBoost"],
    "CatBoost": normalised["CatBoost"],
})

importance_df["avg_importance"] = importance_df[["ElasticNet", "RandomForest", "XGBoost", "CatBoost"]].mean(axis=1)
importance_df = importance_df.sort_values("avg_importance", ascending=False).reset_index(drop=True)


print(f"\n  Top 15 features \n")
print(f"  {'#':<3s} {'Feature':<14s} {'ElasticNet':>10s} {'RF':>10s} {'XGB':>10s} {'CatBoost':>10s} {'Avg':>8s}")
print(f"  {'---'} {'-'*14} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")

for i, row in importance_df.head(15).iterrows():
    print(f"  {i+1:<3d} {row['feature']:<14s} {row['ElasticNet']:>10.4f} {row['RandomForest']:>10.4f} {row['XGBoost']:>10.4f} {row['CatBoost']:>10.4f} {row['avg_importance']:>8.4f}")

print("AGREEMENT ANALYSIS")

top_n = 10
top_per_model = {}
for model_name in ["ElasticNet", "RandomForest", "XGBoost", "CatBoost"]:
    top_per_model[model_name] = set(
        importance_df.nlargest(top_n, model_name)["feature"].tolist()
    )

all_agree = top_per_model["ElasticNet"] & top_per_model["RandomForest"] & top_per_model["XGBoost"] & top_per_model["CatBoost"]

three_agree = set()
for feat in feature_names:
    count = sum(feat in tops for tops in top_per_model.values())
    if count >= 3:
        three_agree.add(feat)

print(f"\n  Features in ALL 4 models' top {top_n}:")
if all_agree:
    for f in sorted(all_agree):
        print(f"     {f}")
else:
    print(f"    None")

print(f"\n  Features in at least 3 models top {top_n}:")
for f in sorted(three_agree - all_agree):
    print(f"     {f}")

print("MODEL DISAGREEMENTS")
print(f"  Features where models rank very differently\n")

importance_df["spread"] = importance_df[["ElasticNet", "RandomForest", "XGBoost", "CatBoost"]].max(axis=1) - importance_df[["ElasticNet", "RandomForest", "XGBoost", "CatBoost"]].min(axis=1)
disagreements = importance_df.nlargest(8, "spread")

print(f"  {'Feature':<14s} {'ElasticNet':>10s} {'RF':>10s} {'XGB':>10s} {'CatBoost':>10s} {'Spread':>8s}")
print(f"  {'-'*14} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
for _, row in disagreements.iterrows():
    print(f"  {row['feature']:<14s} {row['ElasticNet']:>10.4f} {row['RandomForest']:>10.4f} {row['XGBoost']:>10.4f} {row['CatBoost']:>10.4f} {row['spread']:>8.4f}")

