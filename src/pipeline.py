from sklearn.pipeline import Pipeline
from src.preprocess import make_preprocessor
from src.models import make_rf, make_xgb, make_stacking, make_elasticnet, make_catboost

def make_pipelines(data_config, model_config, categorical_cols, numeric_cols):
    use_clustering = data_config.get("clustering", {}).get("enabled", False)
    
    preprocessor = make_preprocessor(
        data_config, 
        categorical_cols, 
        numeric_cols, 
        use_feature_engineering=True,
        use_clustering=use_clustering,
        use_power_transform=False 
    )

    pipelines = {
        "elasticnet": Pipeline([
            ("preprocess", preprocessor),
            ("model", make_elasticnet(model_config))
        ]),
        "catboost": Pipeline([
            ("preprocess", preprocessor),
            ("model", make_catboost(model_config))
        ]),
        "rf": Pipeline([
            ("preprocess", preprocessor),
            ("model", make_rf(model_config))
        ]),
        "xgb": Pipeline([
            ("preprocess", preprocessor),
            ("model", make_xgb(model_config))
        ]),
        #"stacking": Pipeline([
        #    ("preprocess", preprocessor),
         #   ("model", make_stacking(model_config))
        #])
    }
    
    return pipelines