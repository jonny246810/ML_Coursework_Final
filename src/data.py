import pandas as pd
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_config(config_path="config/data.yaml"):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_train(config):
    data_dir = PROJECT_ROOT / config["data_dir"]
    path = data_dir / config["train_file"]
    return pd.read_csv(path)

def load_test(config):
    data_dir = PROJECT_ROOT / config["data_dir"]
    path = data_dir / config["test_file"]
    return pd.read_csv(path)
