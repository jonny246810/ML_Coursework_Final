from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
import numpy as np
import warnings

class DataQualityCheck(BaseEstimator, TransformerMixin):
    def __init__(self, check_missing=True):
        self.check_missing = check_missing
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        if self.check_missing:
            if hasattr(X, "isnull"):
                missing = X.isnull().sum().sum()
                total = X.size
            else:
                missing = np.isnan(X).sum()
                total = X.size
                
            if missing > 0:
                warnings.warn(f"DataQualityCheck: Detected {missing} missing values ({missing/total:.2%}) in input data.")
        return X

class ClusteringFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, config=None):
        self.config = config if config is not None else {}
        self.kmeans = None
        self.scaler = StandardScaler()
        
    def fit(self, X, y=None):
        cluster_conf = self.config.get("clustering", {})
        n_clusters = cluster_conf.get("n_clusters", 5)
        
        fe_conf = self.config.get("feature_engineering", {})
        indices = fe_conf.get("indices", {})
        
        idx_depth = indices.get("depth", 1)
        idx_a1 = indices.get("a1", 7)
        idx_a4 = indices.get("a4", 10)
        idx_b1 = indices.get("b1", 12)
        idx_b3 = indices.get("b3", 14)
        
        important_indices = [idx_depth, idx_a1, idx_a4, idx_b1, idx_b3]
        
        if X.shape[1] >= max(important_indices) + 1:
            X_important = X[:, important_indices]
            X_scaled = self.scaler.fit_transform(X_important)
            
            self.kmeans = KMeans(
                n_clusters=n_clusters, 
                random_state=123, 
                n_init=10
            )
            self.kmeans.fit(X_scaled)
        
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        
        fe_conf = self.config.get("feature_engineering", {})
        cluster_conf = self.config.get("clustering", {})
        
        indices = fe_conf.get("indices", {})
        thresholds = fe_conf.get("thresholds", {})
        n_clusters = cluster_conf.get("n_clusters", 5)
        
        idx_depth = indices.get("depth", 1)
        idx_table = indices.get("table", 2)
        idx_a1 = indices.get("a1", 7)
        idx_a3 = indices.get("a3", 9)
        idx_a4 = indices.get("a4", 10)
        idx_b1 = indices.get("b1", 12)
        idx_b3 = indices.get("b3", 14)
        
        thr_depth = thresholds.get("depth_high", 61.7)
        
        if X.shape[1] >= max(idx_depth, idx_a1, idx_a4, idx_b1, idx_b3) + 1:
            depth = X_copy[:, idx_depth]
            table = X_copy[:, idx_table] if idx_table < X.shape[1] else np.ones(len(X))
            a1 = X_copy[:, idx_a1]
            a3 = X_copy[:, idx_a3] if idx_a3 < X.shape[1] else np.zeros(len(X))
            a4 = X_copy[:, idx_a4] if idx_a4 < X.shape[1] else np.zeros(len(X))
            b1 = X_copy[:, idx_b1]
            b3 = X_copy[:, idx_b3]
            
            if self.kmeans is not None:
                important_indices = [idx_depth, idx_a1, idx_a4, idx_b1, idx_b3]
                X_important = X[:, important_indices]
                X_scaled = self.scaler.transform(X_important)
                
                cluster_labels = self.kmeans.predict(X_scaled)
                cluster_distances = self.kmeans.transform(X_scaled)
                
                cluster_onehot = np.zeros((len(X), n_clusters))
                cluster_onehot[np.arange(len(X)), cluster_labels] = 1
            else:
                cluster_onehot = np.zeros((len(X), n_clusters))
                cluster_distances = np.zeros((len(X), n_clusters))
            
            depth_high = (depth > thr_depth).astype(float)
            
            # Polynomials - all 6 agreed features
            depth_sq = depth ** 2
            b3_sq = b3 ** 2
            b1_sq = b1 ** 2
            a1_sq = a1 ** 2
            a4_sq = a4 ** 2
            a3_cubed = a3 ** 3
            
            # Interactions - depth with all agreed features
            depth_b3 = depth * b3
            depth_b1 = depth * b1
            depth_a1 = depth * a1
            depth_a4 = depth * a4
            depth_high_b3 = depth_high * b3
            
            # Interactions - among the agreed features
            b3_b1 = b3 * b1
            b3_a1 = b3 * a1
            b3_a4 = b3 * a4
            b1_a1 = b1 * a1
            b1_a4 = b1 * a4
            a1_a4 = a1 * a4
            a3_a4 = a3 * a4
            
            # Cluster interactions
            depth_cluster = depth.reshape(-1, 1) * cluster_onehot
            b3_cluster = b3.reshape(-1, 1) * cluster_onehot
            
            new_features = np.column_stack([
                X_copy,
                # Cluster features
                cluster_onehot,
                cluster_distances,
                # Indicator
                depth_high,
                # Polynomials
                depth_sq,
                b3_sq,
                b1_sq,
                a1_sq,
                a4_sq,
                a3_cubed,
                # Depth interactions
                depth_b3,
                depth_b1,
                depth_a1,
                depth_a4,
                depth_high_b3,
                # Feature interactions
                b3_b1,
                b3_a1,
                b3_a4,
                b1_a1,
                b1_a4,
                a1_a4,
                a3_a4,
                # Cluster interactions
                depth_cluster,
                b3_cluster
            ])
            
            return new_features
        
        return X_copy

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, config=None):
        self.config = config if config is not None else {}
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_copy = X.copy()
        
        fe_conf = self.config.get("feature_engineering", {})
        indices = fe_conf.get("indices", {})
        thresholds = fe_conf.get("thresholds", {})
        
        idx_depth = indices.get("depth", 1)
        idx_a1 = indices.get("a1", 7)
        idx_a3 = indices.get("a3", 9)
        idx_a4 = indices.get("a4", 10)
        idx_b1 = indices.get("b1", 12)
        idx_b3 = indices.get("b3", 14)
        thr_depth = thresholds.get("depth_high", 61.7)

        if X.shape[1] >= max(idx_depth, idx_a1, idx_a3, idx_a4, idx_b1, idx_b3) + 1: 
            depth = X_copy[:, idx_depth]
            a1 = X_copy[:, idx_a1]
            a3 = X_copy[:, idx_a3]
            a4 = X_copy[:, idx_a4]
            b1 = X_copy[:, idx_b1]
            b3 = X_copy[:, idx_b3]
            
            # Indicator
            depth_high = (depth > thr_depth).astype(float)
            
            # Polynomials
            depth_sq = depth ** 2
            b3_sq = b3 ** 2
            b1_sq = b1 ** 2
            a1_sq = a1 ** 2
            a4_sq = a4 ** 2
            a3_cubed = a3 ** 3
            
            # Depth interactions
            depth_b3 = depth * b3
            depth_b1 = depth * b1
            depth_a1 = depth * a1
            depth_a4 = depth * a4
            depth_high_b3 = depth_high * b3
            
            # Feature interactions
            b3_b1 = b3 * b1
            b3_a1 = b3 * a1
            b3_a4 = b3 * a4
            b1_a1 = b1 * a1
            b1_a4 = b1 * a4
            a1_a4 = a1 * a4
            a3_a4 = a3 * a4
            
            new_features = np.column_stack([
                X_copy,
                # Indicator
                depth_high,
                # Polynomials
                depth_sq,
                b3_sq,
                b1_sq,
                a1_sq,
                a4_sq,
                a3_cubed,
                # Depth interactions
                depth_b3,
                depth_b1,
                depth_a1,
                depth_a4,
                depth_high_b3,
                # Feature interactions
                b3_b1,
                b3_a1,
                b3_a4,
                b1_a1,
                b1_a4,
                a1_a4,
                a3_a4
            ])
            
            return new_features
            
        return X_copy

def make_preprocessor(config, categorical_cols, numeric_cols, use_feature_engineering=True, use_clustering=False, use_power_transform=True):
    categorical_transformer = Pipeline(steps=[
        ("quality_check", DataQualityCheck()),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])
    
    if use_clustering:
        if use_power_transform:
            numeric_transformer = Pipeline(steps=[
                ("quality_check", DataQualityCheck()),
                ("imputer", SimpleImputer(strategy="median")),
                ("power", PowerTransformer(method='yeo-johnson')),  
                ("engineer", ClusteringFeatureEngineer(config)),
                ("scaler", StandardScaler())
            ])
        else:
            numeric_transformer = Pipeline(steps=[
                ("quality_check", DataQualityCheck()),
                ("imputer", SimpleImputer(strategy="median")),
                ("engineer", ClusteringFeatureEngineer(config)),
                ("scaler", StandardScaler())
            ])
    else:
        if use_power_transform:
            numeric_transformer = Pipeline(steps=[
                ("quality_check", DataQualityCheck()),
                ("imputer", SimpleImputer(strategy="median")),
                ("power", PowerTransformer(method='yeo-johnson')),  
                ("engineer", FeatureEngineer(config)),
                ("scaler", StandardScaler())
            ])
        else:
            numeric_transformer = Pipeline(steps=[
                ("quality_check", DataQualityCheck()),
                ("imputer", SimpleImputer(strategy="median")),
                ("engineer", FeatureEngineer(config)),
                ("scaler", StandardScaler())
            ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, categorical_cols),
            ("num", numeric_transformer, numeric_cols),
        ]
    )
    
    return preprocessor