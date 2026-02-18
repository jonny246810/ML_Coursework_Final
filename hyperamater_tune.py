import os
import warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

from src.data import load_config, load_train, PROJECT_ROOT
from src.preprocess import make_preprocessor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
import xgboost as xgb
import numpy as np
import json
from datetime import datetime
import lightgbm as lgb
from catboost import CatBoostRegressor


def tune_xgboost(config, X, y, categorical_cols, numeric_cols, n_iter=100):
    print(" XGBoost", flush=True, end="")
    
    preprocessor = make_preprocessor(config, categorical_cols, numeric_cols, use_feature_engineering=True)
    
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", xgb.XGBRegressor(
            random_state=42, 
            device='cuda',
            tree_method='hist',
            verbosity=0
        ))
    ])
    
    param_dist = {
        'model__n_estimators': [100, 200, 300, 500],
        'model__max_depth': [3, 5, 7, 9],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__subsample': [0.8, 0.9, 1.0],
        'model__colsample_bytree': [0.8, 0.9, 1.0],
        'model__min_child_weight': [1, 3, 5],
        'model__gamma': [0, 0.1, 0.2],
        'model__reg_alpha': [0, 0.1, 1.0],
        'model__reg_lambda': [1.0, 2.0, 5.0]
    }
    
    search = RandomizedSearchCV(
        pipeline,
        param_dist,
        n_iter=n_iter,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    
    search.fit(X, y)
    print(f" R² = {search.best_score_:.4f}")
    
    return search.best_params_, search.best_score_


def tune_lightgbm(config, X, y, categorical_cols, numeric_cols, n_iter=100):
    
    print(" LightGBM", flush=True, end="")
    
    preprocessor = make_preprocessor(config, categorical_cols, numeric_cols, use_feature_engineering=True)
    
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", lgb.LGBMRegressor(
            random_state=42,
            device='gpu',
            verbose=-1,
            force_col_wise=True
        ))
    ])
    
    param_dist = {
        'model__n_estimators': [100, 200, 300, 500],
        'model__max_depth': [3, 5, 7, -1],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__num_leaves': [31, 50, 100],
        'model__min_child_samples': [20, 40],
        'model__subsample': [0.8, 1.0],
        'model__colsample_bytree': [0.8, 1.0],
        'model__reg_alpha': [0, 0.1, 1.0],
        'model__reg_lambda': [0, 1.0, 2.0]
    }
    
    search = RandomizedSearchCV(
        pipeline,
        param_dist,
        n_iter=n_iter,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    
    search.fit(X, y)
    print(f" R² = {search.best_score_:.4f}")
    
    return search.best_params_, search.best_score_


def tune_catboost(config, X, y, categorical_cols, numeric_cols, n_iter=100):
    print(" CatBoost", flush=True, end="")
    
    preprocessor = make_preprocessor(config, categorical_cols, numeric_cols, use_feature_engineering=True)
    
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", CatBoostRegressor(
            random_state=42,
            task_type='GPU',
            verbose=0,
            allow_writing_files=False
        ))
    ])
    
    param_dist = {
        'model__iterations': [100, 200, 300, 500],
        'model__depth': [4, 6, 8],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__l2_leaf_reg': [1, 3, 5],
        'model__border_count': [32, 128],
        'model__bagging_temperature': [0, 1.0]
    }
    
    search = RandomizedSearchCV(
        pipeline,
        param_dist,
        n_iter=n_iter,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    
    search.fit(X, y)
    print(f" R² = {search.best_score_:.4f}")
    
    return search.best_params_, search.best_score_


if __name__ == '__main__':
    data_config = load_config("config/data.yaml")
    df_train = load_train(data_config)

    X = df_train.drop(columns=["outcome"])
    y = df_train["outcome"]

    categorical_cols = ["cut", "color", "clarity"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Running 100 iterations x 3 folds = 300 fits per model\n")

    results = {}
    N_ITER = 100

    try:
        best_params_xgb, best_score_xgb = tune_xgboost(data_config, X, y, categorical_cols, numeric_cols, n_iter=N_ITER)
        if best_score_xgb is not None:
            results['xgboost'] = {'best_score': best_score_xgb, 'best_params': best_params_xgb}
    except Exception as e:
        print(f" FAILED: {e}")

    try:
        best_params_lgb, best_score_lgb = tune_lightgbm(data_config, X, y, categorical_cols, numeric_cols, n_iter=N_ITER)
        if best_score_lgb is not None:
            results['lightgbm'] = {'best_score': best_score_lgb, 'best_params': best_params_lgb}
    except Exception as e:
        print(f" FAILED: {e}")

    try:
        best_params_cat, best_score_cat = tune_catboost(data_config, X, y, categorical_cols, numeric_cols, n_iter=N_ITER)
        if best_score_cat is not None:
            results['catboost'] = {'best_score': best_score_cat, 'best_params': best_params_cat}
    except Exception as e:
        print(f" FAILED: {e}")

    def convert_numpy(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        return obj

    results_clean = convert_numpy(results)

    print(" RESULTS")
    
    if results_clean:
        for model_name, result in sorted(results_clean.items(), key=lambda x: x[1]['best_score'], reverse=True):
            print(f"{model_name.upper()}: R² = {result['best_score']:.4f}")
            for param, value in result['best_params'].items():
                print(f"  {param}: {value}")
            print()

        best = max(results_clean.items(), key=lambda x: x[1]['best_score'])
        print(f"WINNER: {best[0].upper()} (R² = {best[1]['best_score']:.4f})")
       

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        json_file = PROJECT_ROOT / f"results_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(results_clean, f, indent=4)
        
        print(f"\n Saved: {json_file}\n")
    else:
        print(" No models completed successfully")