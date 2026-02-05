import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import learning_curve, cross_validate, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pandas as pd
from pathlib import Path

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def plot_learning_curves(model, X, y, model_name, cv=5, save_dir="diagnostics"):
    Path(save_dir).mkdir(exist_ok=True)
    
    print(f"\n LEARNING CURVE ANALYSIS: {model_name}")
    
    train_sizes = np.linspace(0.1, 1.0, 10)
    
    print("   Computing learning curves", end="", flush=True)
    train_sizes_abs, train_scores, val_scores = learning_curve(
        model, X, y,
        train_sizes=train_sizes,
        cv=cv,
        scoring='r2',
        n_jobs=-1,
        verbose=0
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training score', linewidth=2)
    ax.fill_between(train_sizes_abs, 
                     train_mean - train_std, 
                     train_mean + train_std, 
                     alpha=0.2, color='blue')
    
    ax.plot(train_sizes_abs, val_mean, 'o-', color='red', label='Validation score', linewidth=2)
    ax.fill_between(train_sizes_abs, 
                     val_mean - val_std, 
                     val_mean + val_std, 
                     alpha=0.2, color='red')
    
    ax.set_xlabel('Training Set Size', fontsize=12)
    ax.set_ylabel('R² Score', fontsize=12)
    ax.set_title(f'Learning Curves: {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = Path(save_dir) / f"{model_name}_learning_curve.png"
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"    Saved: {filepath}")
    plt.close()
    
    final_train = train_mean[-1]
    final_val = val_mean[-1]
    gap = final_train - final_val
    
    print(f"\n   Results:")
    print(f"    Final train R²: {final_train:.4f}")
    print(f"    Final val R²:   {final_val:.4f}")
    print(f"    Gap:            {gap:.4f}")
    
    if gap > 0.15:
        print(f"     OVERFITTING detected ")
    elif gap > 0.05:
        print(f"     Mild overfitting ")
    else:
        print(f"     No significant overfitting")
    
    if final_val < 0.50:
        print(f"     Low validation score ({final_val:.4f})")
        print(f"       Model may be underfitting OR at data ceiling")
    
    return {
        'train_mean': train_mean,
        'val_mean': val_mean,
        'final_train': final_train,
        'final_val': final_val,
        'gap': gap
    }

def plot_cv_scores(models_dict, X, y, cv=5, save_dir="diagnostics"):
    Path(save_dir).mkdir(exist_ok=True)
    
    print(f"\n CROSS-VALIDATION SCORE ANALYSIS")
    print(f"   Models: {', '.join(models_dict.keys())}\n")
    
    all_scores = {}
    
    for name, model in models_dict.items():
        print(f"   Evaluating {name:12s}...", end="", flush=True)
        cv_results = cross_validate(
            model, X, y, 
            cv=cv, 
            scoring='r2',
            return_train_score=True,
            n_jobs=-1
        )
        all_scores[name] = {
            'train': cv_results['train_score'],
            'val': cv_results['test_score']
        }
        train_mean = np.mean(cv_results['train_score'])
        val_mean = np.mean(cv_results['test_score'])
        print(f" train={train_mean:.4f}, val={val_mean:.4f}")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    val_data = [scores['val'] for scores in all_scores.values()]
    positions = np.arange(len(models_dict))
    
    bp1 = ax1.boxplot(val_data, positions=positions, labels=list(models_dict.keys()),
                       patch_artist=True, showmeans=True)
    for patch in bp1['boxes']:
        patch.set_facecolor('lightblue')
    
    ax1.set_ylabel('R² Score', fontsize=12)
    ax1.set_title('Validation Scores (5-Fold CV)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.axhline(y=0.70, color='green', linestyle='--', label='Target (0.70)', alpha=0.5)
    ax1.legend()
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    gaps = [np.mean(scores['train']) - np.mean(scores['val']) for scores in all_scores.values()]
    colors = ['red' if gap > 0.10 else 'orange' if gap > 0.05 else 'green' for gap in gaps]
    
    ax2.bar(positions, gaps, color=colors, alpha=0.7)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(list(models_dict.keys()))
    ax2.set_ylabel('Train - Val Gap', fontsize=12)
    ax2.set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
    ax2.axhline(y=0.10, color='red', linestyle='--', label='High overfitting', alpha=0.5)
    ax2.axhline(y=0.05, color='orange', linestyle='--', label='Mild overfitting', alpha=0.5)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.legend()
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    filepath = Path(save_dir) / "cv_scores_comparison.png"
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"\n    Saved: {filepath}")
    plt.close()
    
    return all_scores

def plot_residuals(model, X_train, y_train, X_val, y_val, model_name, save_dir="diagnostics"):
    Path(save_dir).mkdir(exist_ok=True)
    
    print(f"\n RESIDUAL ANALYSIS: {model_name}")
    
    print("   Fitting model", end="", flush=True)
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    print(" ✓")
    
    train_residuals = y_train - y_train_pred
    val_residuals = y_val - y_val_pred
    
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Predicted vs Actual (Train)
    axes[0, 0].scatter(y_train, y_train_pred, alpha=0.5, s=20)
    axes[0, 0].plot([y_train.min(), y_train.max()], 
                     [y_train.min(), y_train.max()], 
                     'r--', lw=2, label='Perfect fit')
    axes[0, 0].set_xlabel('Actual', fontsize=10)
    axes[0, 0].set_ylabel('Predicted', fontsize=10)
    axes[0, 0].set_title(f'Train: Predicted vs Actual (R²={train_r2:.4f})', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Predicted vs Actual (Val)
    axes[0, 1].scatter(y_val, y_val_pred, alpha=0.5, s=20, color='orange')
    axes[0, 1].plot([y_val.min(), y_val.max()], 
                     [y_val.min(), y_val.max()], 
                     'r--', lw=2, label='Perfect fit')
    axes[0, 1].set_xlabel('Actual', fontsize=10)
    axes[0, 1].set_ylabel('Predicted', fontsize=10)
    axes[0, 1].set_title(f'Val: Predicted vs Actual (R²={val_r2:.4f})', fontsize=12)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Residuals vs Predicted (Train)
    axes[1, 0].scatter(y_train_pred, train_residuals, alpha=0.5, s=20)
    axes[1, 0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 0].set_xlabel('Predicted', fontsize=10)
    axes[1, 0].set_ylabel('Residuals', fontsize=10)
    axes[1, 0].set_title(f'Train: Residual Plot (RMSE={train_rmse:.4f})', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Residuals vs Predicted (Val)
    axes[1, 1].scatter(y_val_pred, val_residuals, alpha=0.5, s=20, color='orange')
    axes[1, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 1].set_xlabel('Predicted', fontsize=10)
    axes[1, 1].set_ylabel('Residuals', fontsize=10)
    axes[1, 1].set_title(f'Val: Residual Plot (RMSE={val_rmse:.4f})', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Residual Analysis: {model_name}', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filepath = Path(save_dir) / f"{model_name}_residuals.png"
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"    Saved: {filepath}")
    plt.close()
    
    print(f"\n   Metrics:")
    print(f"    Train R²:   {train_r2:.4f}")
    print(f"    Val R²:     {val_r2:.4f}")
    print(f"    Train RMSE: {train_rmse:.4f}")
    print(f"    Val RMSE:   {val_rmse:.4f}")
    
    print(f"\n   Residual Check:")
    if abs(np.mean(val_residuals)) > 1.0:
        print(f"    Biased predictions (mean residual = {np.mean(val_residuals):.4f})")
    else:
        print(f"    Unbiased predictions")
    
    return {
        'train_r2': train_r2,
        'val_r2': val_r2,
        'train_rmse': train_rmse,
        'val_rmse': val_rmse
    }

def diagnose_ceiling(learning_curve_results):
    print(f"\n CEILING DIAGNOSIS")
    
    train_mean = learning_curve_results['train_mean']
    val_mean = learning_curve_results['val_mean']
    
    last_5_val = val_mean[-5:]
    val_trend = np.polyfit(range(len(last_5_val)), last_5_val, 1)[0]
    
    print(f"\n   Validation score trend (last 5 points): {val_trend:.6f}")
    
    if abs(val_trend) < 0.001:
        print(f"     Curves have PLATEAUED - likely at ceiling")
        print(f"       Current approach may be maxed out")
    else:
        print(f"     Curves still changing - NOT at ceiling yet")
    
    gap = learning_curve_results['gap']
    if gap > 0.10:
        print(f"\n     High train-val gap suggests overfitting, not ceiling")
    elif learning_curve_results['final_val'] < 0.50:
        print(f"\n     Low validation score suggests fundamental limitation")