from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
import xgboost as xgb
from sklearn.neighbors import KNeighborsRegressor
from catboost import CatBoostRegressor 

def make_elasticnet(config):
    en_conf = config["elasticnet"]
    return ElasticNet(
        alpha=en_conf["alpha"],
        l1_ratio=en_conf["l1_ratio"],
        random_state=en_conf["random_state"]
    )

def make_rf(config):
    rf_conf = config["random_forest"]
    return RandomForestRegressor(
        n_estimators=rf_conf["n_estimators"],
        max_depth=rf_conf.get("max_depth", 20),
        min_samples_split=rf_conf.get("min_samples_split", 10),
        min_samples_leaf=rf_conf.get("min_samples_leaf", 4),
        random_state=rf_conf["random_state"],
        n_jobs=-1
    )

def make_xgb(config):
    xgb_conf = config["xgboost"]
    return xgb.XGBRegressor(
        n_estimators=xgb_conf["n_estimators"],
        max_depth=xgb_conf["max_depth"],
        learning_rate=xgb_conf["learning_rate"],
        gamma=xgb_conf.get("gamma", 0),
        min_child_weight=xgb_conf.get("min_child_weight", 5),
        reg_alpha=xgb_conf.get("reg_alpha", 0),
        reg_lambda=xgb_conf.get("reg_lambda", 1),
        subsample=xgb_conf.get("subsample", 1.0),
        colsample_bytree=xgb_conf.get("colsample_bytree", 1.0),
        random_state=xgb_conf["random_state"],
        verbosity=0,
        n_jobs=-1
    )

def make_catboost(config):
    cb_conf = config.get("catboost", {})
    return CatBoostRegressor(
        iterations=cb_conf.get("iterations", 250),
        learning_rate=cb_conf.get("learning_rate", 0.05),
        depth=cb_conf.get("depth", 4),
        random_state=cb_conf.get("random_state", 123),
        l2_leaf_reg=cb_conf.get("l2_leaf_reg", 3),
        border_count=cb_conf.get("border_count", 128),
        bagging_temperature=cb_conf.get("bagging_temperature", 1.0),
        verbose=0
    )

def make_stacking(config):
    base_models = [
        ('rf', make_rf(config)),
        ('xgb', make_xgb(config)),
        ('cat', make_catboost(config)),
        ('elasticnet', make_elasticnet(config))
    ]
    
    stack_conf = config["stacking"]
    
    # Option 1: Use CatBoost as meta
    meta_model = CatBoostRegressor(
        iterations=100,  # Keep it small to avoid overfitting
        learning_rate=0.05,
        depth=3,  # Shallow
        verbose=0,
        random_state=stack_conf["meta_model"]["random_state"]
    )
    
    # Option 2: Keep ElasticNet
    # meta_model = ElasticNet(...)
    
    return StackingRegressor(
        estimators=base_models,
        final_estimator=meta_model,
        cv=stack_conf["cv"],
        n_jobs=-1
    )