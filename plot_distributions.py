import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from src.data import load_config, load_train, PROJECT_ROOT
import os

def plot_distributions():
    data_config = load_config("config/data.yaml")
    df = load_train(data_config)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    output_dir = PROJECT_ROOT / "distributions"
    output_dir.mkdir(exist_ok=True)
        
    print(f"Plotting distributions for {len(numeric_cols)} numeric features")
    
    for col in numeric_cols:
        plt.figure(figsize=(10, 6))
        
        sns.histplot(df[col], kde=False, stat="density", label="Data Distribution", color="skyblue")
        
        mu, std = norm.fit(df[col])
        xmin, xmax = plt.xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        
        plt.plot(x, p, 'r', linewidth=2, label=f"Normal Curve\n($\mu={mu:.2f}, \sigma={std:.2f}$)")
        
        plt.title(f"Distribution of {col}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(output_dir / f"{col}_distribution.png")
        plt.close()
        
    print(f"All plots saved to '{output_dir}/' directory.")

if __name__ == "__main__":
    plot_distributions()