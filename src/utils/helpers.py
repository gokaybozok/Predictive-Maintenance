"""
Helper utility functions

Author: Gökay
"""

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================
# Logging Setup
# ============================================
def setup_logging(log_file: str = "bedas.log", level: int = logging.INFO):
    """
    Setup logging configuration.
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('bedas')


# ============================================
# File I/O Helpers
# ============================================
def load_json(filepath: str) -> Dict:
    """Load JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Dict, filepath: str):
    """Save data to JSON file"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load data from CSV or Excel file.
    """
    filepath = Path(filepath)
    
    if filepath.suffix == '.csv':
        return pd.read_csv(filepath)
    elif filepath.suffix in ['.xlsx', '.xls']:
        return pd.read_excel(filepath)
    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")


# ============================================
# Data Validation Helpers
# ============================================
def validate_dga_input(data: Dict) -> bool:
    """
    Validate DGA input data has required fields.
    """
    required_fields = ['Hydrogen', 'Methane', 'Ethylene', 'Ethane', 'Acetylene']
    
    missing = [f for f in required_fields if f not in data]
    
    if missing:
        print(f"⚠️ Missing fields: {missing}")
        return False
    
    # Check for valid numeric values
    for field in required_fields:
        if not isinstance(data[field], (int, float)):
            print(f"⚠️ Invalid value for {field}: {data[field]}")
            return False
        if data[field] < 0:
            print(f"⚠️ Negative value for {field}: {data[field]}")
            return False
    
    return True


def check_data_quality(df: pd.DataFrame) -> Dict:
    """
    Check data quality and return report.
    """
    report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_pct': (df.isnull().sum() / len(df) * 100).to_dict(),
        'duplicates': df.duplicated().sum(),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
    }
    
    # Check for outliers using IQR
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers = {}
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outlier_count = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
        outliers[col] = int(outlier_count)
    
    report['outliers'] = outliers
    
    return report


# ============================================
# Time Series Helpers
# ============================================
def create_time_features(df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
    """
    Create time-based features from datetime column.
    """
    df = df.copy()
    
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        
        df['hour'] = df[date_col].dt.hour
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['day_of_month'] = df[date_col].dt.day
        df['month'] = df[date_col].dt.month
        df['quarter'] = df[date_col].dt.quarter
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Cyclical encoding for hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Cyclical encoding for day of week
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df


def create_lag_features(df: pd.DataFrame, 
                       target_col: str,
                       lags: List[int] = [1, 2, 3, 6, 12, 24]) -> pd.DataFrame:
    """
    Create lag features for time series.
    """
    df = df.copy()
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    return df


def create_rolling_features(df: pd.DataFrame,
                           target_col: str,
                           windows: List[int] = [6, 12, 24]) -> pd.DataFrame:
    """
    Create rolling statistics features.
    """
    df = df.copy()
    
    for window in windows:
        df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window).mean()
        df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window).std()
        df[f'{target_col}_rolling_min_{window}'] = df[target_col].rolling(window).min()
        df[f'{target_col}_rolling_max_{window}'] = df[target_col].rolling(window).max()
    
    return df


# ============================================
# Display Helpers
# ============================================
def print_separator(char: str = "=", length: int = 60):
    """Print a separator line"""
    print(char * length)


def print_header(title: str):
    """Print a formatted header"""
    print_separator()
    print(f"  {title}")
    print_separator()


def format_duration(minutes: float) -> str:
    """Format duration in minutes to human readable string"""
    if minutes < 60:
        return f"{minutes:.0f} dakika"
    elif minutes < 1440:
        hours = minutes / 60
        return f"{hours:.1f} saat"
    else:
        days = minutes / 1440
        return f"{days:.1f} gün"


def format_number(num: float, precision: int = 2) -> str:
    """Format number with thousand separators"""
    if num >= 1_000_000:
        return f"{num / 1_000_000:.{precision}f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"


# ============================================
# Model Helpers
# ============================================
def get_model_size(model_path: str) -> str:
    """Get model file size in human readable format"""
    size_bytes = os.path.getsize(model_path)
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    
    return f"{size_bytes:.2f} TB"


def generate_report_filename(model_name: str, report_type: str = "metrics") -> str:
    """Generate timestamped report filename"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{model_name}_{report_type}_{timestamp}"


if __name__ == "__main__":
    # Test helpers
    print("Helper functions loaded successfully!")
    
    # Test formatting
    print(f"Duration: {format_duration(125)}")
    print(f"Number: {format_number(1234567)}")
