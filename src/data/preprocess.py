"""
Data Preprocessing Pipeline
Handles loading, cleaning, and splitting of all datasets

Author: Gökay
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, Tuple, Optional, List

from .feature_engineering import engineer_dga_features


# ============================================
# Configuration
# ============================================
DATA_RAW_DIR = Path("data/raw")
DATA_PROCESSED_DIR = Path("data/processed")
DATA_SPLITS_DIR = Path("data/splits")

RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_directories():
    """Create necessary directories if they don't exist"""
    for d in [DATA_PROCESSED_DIR, DATA_SPLITS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ============================================
# Dataset 1: Transformer DGA
# ============================================
def preprocess_transformer_dga() -> Dict:
    """
    Preprocess the Transformer DGA dataset.
    
    Returns:
        Dictionary with train/test splits and metadata
    """
    print("📊 Processing Dataset #1: Transformer DGA...")
    
    # Find the file (handle different possible names)
    possible_names = [
        "transformer_dga.csv",
        "DGA_data.csv",
        "failure_analysis.csv",
        "transformers.csv",
        "Failure_Analysis_in_Power_Transofrmers.csv",  # Actual file name
        "Failure_Analysis_in_Power_Transformers.csv",
    ]
    
    filepath = None
    for name in possible_names:
        if (DATA_RAW_DIR / name).exists():
            filepath = DATA_RAW_DIR / name
            break
    
    if filepath is None:
        print("  ❌ Transformer DGA dataset not found!")
        return None
    
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Apply feature engineering
    df = engineer_dga_features(df)
    
    # Identify target column (common names)
    target_cols = ['Health_index', 'health_index', 'HealthIndex', 'Target']
    target_col = None
    for col in target_cols:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        print("  ⚠️ No target column found, using calculated health index")
        from .feature_engineering import calculate_health_index
        df['Health_index'] = calculate_health_index(df)
        target_col = 'Health_index'
    
    # Features for training
    exclude_cols = [target_col, 'duval_fault_type', 'rogers_fault_type', 'Life_expectation']
    feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Create stratified bins for regression stratification
    y_bins = pd.cut(y, bins=[0, 50, 75, 100], labels=['Low', 'Medium', 'High'])
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_bins
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_cols,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_cols,
        index=X_test.index
    )
    
    # Save splits
    splits = {
        'X_train': X_train,
        'X_test': X_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_cols,
        'scaler': scaler
    }
    
    joblib.dump(splits, DATA_SPLITS_DIR / 'dataset1_dga_splits.pkl')
    
    print(f"  ✅ Saved splits: {len(X_train)} train, {len(X_test)} test")
    return splits


# ============================================
# Dataset 2: ETDataset (Time Series)
# ============================================
def preprocess_etdataset() -> Dict:
    """
    Preprocess the ETDataset for time-series prediction.
    
    Returns:
        Dictionary with sequence data for LSTM
    """
    print("📊 Processing Dataset #2: ETDataset...")
    
    # Find ETDataset folder
    etdata_path = DATA_RAW_DIR / "ETDataset"
    possible_files = [
        etdata_path / "ETT-small" / "ETTh1.csv",
        etdata_path / "ETTh1.csv",
        DATA_RAW_DIR / "ETTh1.csv"
    ]
    
    filepath = None
    for path in possible_files:
        if path.exists():
            filepath = path
            break
    
    if filepath is None:
        print("  ❌ ETDataset not found!")
        return None
    
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Parse date column
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
    
    # Features for prediction
    feature_cols = [col for col in df.columns if col not in ['date']]
    
    # Create target: predict if load will exceed threshold (overload)
    if 'OT' in df.columns:
        target_col = 'OT'  # Oil Temperature
    else:
        target_col = feature_cols[-1]  # Use last column as target
    
    # Create binary overload target (above 75th percentile)
    threshold = df[target_col].quantile(0.75)
    df['overload'] = (df[target_col] > threshold).astype(int)
    
    # Scale features
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df[feature_cols]),
        columns=feature_cols,
        index=df.index
    )
    
    # Create sequences for LSTM
    def create_sequences(data: pd.DataFrame, target: pd.Series, 
                        window_size: int = 96, forecast_horizon: int = 1):
        """Create sliding window sequences"""
        X, y = [], []
        
        for i in range(len(data) - window_size - forecast_horizon + 1):
            X.append(data.iloc[i:i+window_size].values)
            y.append(target.iloc[i + window_size + forecast_horizon - 1])
        
        return np.array(X), np.array(y)
    
    X_seq, y_seq = create_sequences(
        df_scaled,
        df['overload'],
        window_size=96,  # 24 hours at 15-min intervals
        forecast_horizon=12  # Predict 3 hours ahead
    )
    
    # Train/test split (temporal - no shuffling)
    split_idx = int(len(X_seq) * 0.8)
    X_train = X_seq[:split_idx]
    X_test = X_seq[split_idx:]
    y_train = y_seq[:split_idx]
    y_test = y_seq[split_idx:]
    
    # Save
    splits = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_cols,
        'scaler': scaler,
        'window_size': 96,
        'forecast_horizon': 12
    }
    
    joblib.dump(splits, DATA_SPLITS_DIR / 'dataset2_etdataset_splits.pkl')
    
    print(f"  ✅ Saved sequences: {len(X_train)} train, {len(X_test)} test")
    print(f"     Shape: ({X_train.shape[1]} timesteps, {X_train.shape[2]} features)")
    return splits


# ============================================
# Dataset 3: AI4I 2020 (Baseline)
# ============================================
def preprocess_ai4i() -> Dict:
    """
    Preprocess the AI4I 2020 Predictive Maintenance dataset.
    
    Returns:
        Dictionary with train/test splits
    """
    print("📊 Processing Dataset #3: AI4I 2020...")
    
    filepath = DATA_RAW_DIR / "ai4i_2020.csv"
    
    if not filepath.exists():
        # Try alternative names
        for alt in ["ai4i2020.csv", "AI4I_2020.csv", "predictive_maintenance.csv"]:
            if (DATA_RAW_DIR / alt).exists():
                filepath = DATA_RAW_DIR / alt
                break
    
    if not filepath.exists():
        # Try to download from UCI
        try:
            from ucimlrepo import fetch_ucirepo
            dataset = fetch_ucirepo(id=601)
            X = dataset.data.features
            y = dataset.data.targets['Machine failure']
            print("  Downloaded from UCI ML Repository")
            # Continue with downloaded data
            feature_cols = list(X.columns)
            X = X.fillna(X.median())
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
            )
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
            X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)
            splits = {
                'X_train': X_train, 'X_test': X_test,
                'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
                'y_train': y_train, 'y_test': y_test,
                'feature_names': feature_cols, 'scaler': scaler
            }
            joblib.dump(splits, DATA_SPLITS_DIR / 'dataset3_ai4i_splits.pkl')
            print(f"  ✅ Saved splits: {len(X_train)} train, {len(X_test)} test")
            return splits
        except Exception as e:
            print(f"  ❌ AI4I dataset not found and could not download! {e}")
            return None
    
    # Load from file
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Identify target
    target_col = None
    for col in ['Machine failure', 'machine_failure', 'Target', 'failure']:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        # Look for binary target
        for col in df.columns:
            if df[col].nunique() == 2 and df[col].dtype in [np.int64, np.float64]:
                target_col = col
                break
    
    if target_col is None:
        print("  ❌ Could not identify target column!")
        return None
    
    # Features
    exclude_cols = [target_col, 'UDI', 'Product ID', 'id', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Handle categorical columns
    categorical_cols = df[feature_cols].select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Update feature_cols to only numeric
    feature_cols = [col for col in feature_cols if df[col].dtype in [np.float64, np.int64]]
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Train/test split (stratified for imbalanced data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    # Save
    splits = {
        'X_train': X_train,
        'X_test': X_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': list(X.columns),
        'scaler': scaler
    }
    
    joblib.dump(splits, DATA_SPLITS_DIR / 'dataset3_ai4i_splits.pkl')
    
    print(f"  ✅ Saved splits: {len(X_train)} train, {len(X_test)} test")
    print(f"     Class balance: {y_train.value_counts().to_dict()}")
    return splits


# ============================================
# Dataset 4: Power System Faults
# ============================================
def preprocess_power_faults() -> Dict:
    """
    Preprocess the Power System Faults dataset.
    
    Returns:
        Dictionary with train/test splits for multi-class classification
    """
    print("📊 Processing Dataset #4: Power System Faults...")
    
    filepath = DATA_RAW_DIR / "power_faults.csv"
    
    if not filepath.exists():
        # Try alternative names
        alternatives = [
            "classData.csv", 
            "power_system_faults.csv", 
            "faults.csv",
            "Power System Faults Dataset.csv",  # Actual file name with spaces
        ]
        for alt in alternatives:
            if (DATA_RAW_DIR / alt).exists():
                filepath = DATA_RAW_DIR / alt
                break
    
    if not filepath.exists():
        print("  ❌ Power Faults dataset not found!")
        return None
    
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Identify target (fault type)
    target_col = None
    for col in ['Fault Type', 'fault_type', 'Fault', 'fault', 'class', 'label']:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        # Use last column as target
        target_col = df.columns[-1]
    
    # Encode target if string
    le = LabelEncoder()
    if df[target_col].dtype == 'object':
        df[target_col + '_encoded'] = le.fit_transform(df[target_col])
        y = df[target_col + '_encoded']
    else:
        y = df[target_col]
    
    # Features
    feature_cols = [col for col in df.columns if col not in [target_col, target_col + '_encoded']]
    feature_cols = [col for col in feature_cols if df[col].dtype in [np.float64, np.int64]]
    
    X = df[feature_cols]
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_cols,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_cols,
        index=X_test.index
    )
    
    # Save
    splits = {
        'X_train': X_train,
        'X_test': X_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_cols,
        'scaler': scaler,
        'label_encoder': le,
        'class_names': list(le.classes_) if hasattr(le, 'classes_') else None
    }
    
    joblib.dump(splits, DATA_SPLITS_DIR / 'dataset4_faults_splits.pkl')
    
    print(f"  ✅ Saved splits: {len(X_train)} train, {len(X_test)} test")
    print(f"     Classes: {y_train.nunique()}")
    return splits


# ============================================
# Dataset 5: İBB Outages (Visualization only)
# ============================================
def preprocess_ibb_outages() -> pd.DataFrame:
    """
    Preprocess İBB outage data for visualization.
    
    Returns:
        Cleaned DataFrame
    """
    print("📊 Processing Dataset #5: İBB Outages...")
    
    # Try different file names and extensions
    possible_files = [
        DATA_RAW_DIR / "ibb_outages.csv",
        DATA_RAW_DIR / "ibb_outages.xlsx",
        DATA_RAW_DIR / "avrupa-plansz-elektrik-kesintileri.csv",
        DATA_RAW_DIR / "avrupa-plansz-elektrik-kesintileri.xlsx",
    ]
    
    # Also search for any xlsx file with 'elektrik' or 'kesinti' in name
    for f in DATA_RAW_DIR.glob("*.xlsx"):
        if 'elektrik' in f.stem.lower() or 'kesinti' in f.stem.lower():
            possible_files.insert(0, f)
    
    for f in DATA_RAW_DIR.glob("*.csv"):
        if 'elektrik' in f.stem.lower() or 'kesinti' in f.stem.lower():
            possible_files.insert(0, f)
    
    filepath = None
    for f in possible_files:
        if f.exists():
            filepath = f
            break
    
    if filepath is None:
        print("  ❌ İBB outages dataset not found!")
        return None
    
    # Load based on extension
    if filepath.suffix == '.xlsx':
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)
    
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Save processed version
    df.to_csv(DATA_PROCESSED_DIR / "ibb_outages_processed.csv", index=False)
    
    print(f"  ✅ Saved processed İBB data")
    return df


# ============================================
# Main Preprocessing Function
# ============================================
def preprocess_all_datasets():
    """
    Run preprocessing on all available datasets.
    """
    ensure_directories()
    
    print("\n" + "=" * 60)
    print("🔧 BEDAŞ Data Preprocessing Pipeline")
    print("=" * 60)
    
    results = {}
    
    # Process each dataset
    results['dga'] = preprocess_transformer_dga()
    results['etdataset'] = preprocess_etdataset()
    results['ai4i'] = preprocess_ai4i()
    results['faults'] = preprocess_power_faults()
    results['ibb'] = preprocess_ibb_outages()
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 PREPROCESSING SUMMARY")
    print("=" * 60)
    
    for name, result in results.items():
        status = "✅" if result is not None else "❌"
        print(f"  {status} {name}")
    
    print("\n✅ Preprocessing complete!")
    return results


if __name__ == "__main__":
    preprocess_all_datasets()
