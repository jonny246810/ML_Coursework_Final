from src.data import load_config, load_train, load_test, PROJECT_ROOT
from src.pipeline import make_pipelines
from sklearn.model_selection import cross_val_score
import numpy as np
import yaml
import pandas as pd
import pickle

def main():
    data_config = load_config("config/data.yaml")
    models_config = load_config("config/models.yaml")
    
    cv_folds = data_config.get("cv_folds", 7)
    
    print("Loading training data")
    df_train = load_train(data_config)
    X_train = df_train.drop(columns=["outcome"])
    y_train = df_train["outcome"]
    
    categorical_cols = ["cut", "color", "clarity"]
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]
    
    print("Building pipelines")
    pipelines = make_pipelines(data_config, models_config, categorical_cols, numeric_cols)
    
    results = {}
    for name, pipe in pipelines.items():
        print(f"Evaluating {name}", end="", flush=True)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring="r2")
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        results[name] = mean_score
        print(f"\r{name:12s}: mean R² = {mean_score:.4f} (±{std_score:.4f})")
    
    best_model_name = max(results, key=results.get)
    print(f"\nBest model: {best_model_name} with mean R² = {results[best_model_name]:.4f}")
    
    print(f"\n Training Best Model ({best_model_name}) on Full Dataset")
    best_pipeline = pipelines[best_model_name]
    best_pipeline.fit(X_train, y_train)
    
    print("\nLoading test data")
    df_test = load_test(data_config)
    X_test = df_test.drop(columns=["outcome"], errors="ignore")
    
    print(f"\n Generating Predictions with {best_model_name}")
    y_pred = best_pipeline.predict(X_test)
    
    submission_path = PROJECT_ROOT / data_config["submission_file"]
    pd.DataFrame({"yhat": y_pred}).to_csv(submission_path, index=False)
    print(f"Saved predictions to '{submission_path}'")
    
    model_path = PROJECT_ROOT / data_config["model_file"]
    with open(model_path, "wb") as f:
        pickle.dump(best_pipeline, f)
    print(f"Saved trained model to '{model_path}'")
    
    best_model_log_path = PROJECT_ROOT / data_config["best_model_log"]
    with open(best_model_log_path, "w") as f:
        f.write(best_model_name)

if __name__ == "__main__":
    main()