from src.data import load_config, load_train, PROJECT_ROOT
from src.pipeline import make_pipelines
from diagnostics import plot_learning_curves, plot_cv_scores, plot_residuals, diagnose_ceiling
from sklearn.model_selection import train_test_split
import yaml

def main():
    data_config = load_config("config/data.yaml") 
    models_config = load_config("config/models.yaml")
    
    df_train = load_train(data_config)
    X = df_train.drop(columns=["outcome"])
    y = df_train["outcome"]
    
    categorical_cols = ["cut", "color", "clarity"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=123
    )
    
    print("Building pipelines")
    all_pipelines = make_pipelines(data_config, models_config, categorical_cols, numeric_cols)
    
    pipelines = {
        "elasticnet": all_pipelines["elasticnet"],
        "xgb": all_pipelines["xgb"],
        "catboost": all_pipelines["catboost"],
        "rf": all_pipelines["rf"]
    }
    
    print(f"\nEvaluating 4 models: {', '.join(pipelines.keys())}")
    
    diagnostics_dir = PROJECT_ROOT / "diagnostics"
 
    print("1: Cross-Validation Score Analysis")

    cv_scores = plot_cv_scores(pipelines, X, y, cv=7, save_dir=diagnostics_dir)
    
    print("2: Learning Curve Analysis")

    
    learning_results = {}
    for model_name in pipelines.keys():
        score = cv_scores[model_name]['val'].mean()
        print(f"Analyzing {model_name} (CV R²={score:.4f})...")
        model = pipelines[model_name]
        results = plot_learning_curves(model, X, y, model_name, cv=5, save_dir=diagnostics_dir)
        learning_results[model_name] = results
    
    print("3: Residual Analysis")
    
    mean_scores = {name: scores['val'].mean() for name, scores in cv_scores.items()}
    best_model_name = max(mean_scores.items(), key=lambda x: x[1])[0]
    
    print(f"\nAnalyzing residuals for best model: {best_model_name}")
    best_model = pipelines[best_model_name]
    
    residual_results = plot_residuals(
        best_model, X_train, y_train, X_val, y_val, 
        best_model_name,
        save_dir=diagnostics_dir
    )
    
    print("4: Ceiling Diagnosis")
    
    best_learning_results = learning_results[best_model_name]
    diagnose_ceiling(best_learning_results)
    
    print("SUMMARY")
    
    print(f"\nModel Rankings by CV R²:")
    sorted_models = sorted(mean_scores.items(), key=lambda x: x[1], reverse=True)
    for i, (name, score) in enumerate(sorted_models, 1):
        print(f"  {i}. {name:12s}: {score:.4f}")
    
    print(f"\nBest Model: {best_model_name}")
    print(f"  CV R²:       {mean_scores[best_model_name]:.4f}")
    print(f"  Train R²:    {best_learning_results['final_train']:.4f}")
    print(f"  Val R²:      {best_learning_results['final_val']:.4f}")
    print(f"  Overfit gap: {best_learning_results['gap']:.4f}")
    
    print("DIAGNOSTIC REVIEW")
    
    gap = best_learning_results['gap']
    val_score = best_learning_results['final_val']
    
    if gap > 0.15:
        print("  HIGH OVERFITTING ")
    elif gap > 0.05:
        print("  MILD OVERFITTING DETECTED")
    else:
        print("  No significant overfitting")
    
    if val_score < 0.50:
        print("  LOW VALIDATION SCORE")
        print("    Possible data ceiling or underfitting")
    elif val_score < 0.65:
        print("  MODERATE VALIDATION SCORE")
    else:
        print("  Good validation performance")
    

if __name__ == "__main__":
    main()