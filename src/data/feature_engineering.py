"""
Feature Engineering for DGA Analysis
Based on Rogers Ratio and Duval Triangle methods

Author: Gökay
"""

import numpy as np
import pandas as pd
from typing import Optional


def engineer_dga_features(df: pd.DataFrame, epsilon: float = 1e-6) -> pd.DataFrame:
    """
    Create derived features for Dissolved Gas Analysis (DGA).
    
    Implements:
    - Rogers Four Ratio Method
    - Duval Triangle Method
    - Total Dissolved Combustible Gases (TDCG)
    - Fault type indicators
    
    Args:
        df: DataFrame with gas concentration columns
        epsilon: Small value to avoid division by zero
    
    Returns:
        DataFrame with additional engineered features
    
    Expected columns:
        Hydrogen, Methane, Ethylene, Ethane, Acetylene, CO, CO2
    """
    df = df.copy()
    
    # Standardize column names (handle variations)
    column_mapping = {
        'h2': 'Hydrogen',
        'hydrogen': 'Hydrogen',
        'ch4': 'Methane',
        'methane': 'Methane',
        'c2h4': 'Ethylene',
        'ethylene': 'Ethylene',
        'c2h6': 'Ethane',
        'ethane': 'Ethane',
        'c2h2': 'Acetylene',
        'acetylene': 'Acetylene',
        'co': 'CO',
        'co2': 'CO2',
    }
    
    df.columns = [column_mapping.get(col.lower(), col) for col in df.columns]
    
    # Ensure required columns exist
    required_cols = ['Hydrogen', 'Methane', 'Ethylene', 'Ethane', 'Acetylene']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"⚠️ Warning: Missing columns: {missing_cols}")
        # Create missing columns with zeros
        for col in missing_cols:
            df[col] = 0
    
    # ========================================
    # Rogers Four Ratios
    # ========================================
    df['CH4_H2_ratio'] = df['Methane'] / (df['Hydrogen'] + epsilon)
    df['C2H4_C2H6_ratio'] = df['Ethylene'] / (df['Ethane'] + epsilon)
    df['C2H2_C2H4_ratio'] = df['Acetylene'] / (df['Ethylene'] + epsilon)
    df['C2H2_CH4_ratio'] = df['Acetylene'] / (df['Methane'] + epsilon)
    
    # ========================================
    # Total Dissolved Combustible Gases (TDCG)
    # ========================================
    df['TDCG'] = (
        df['Hydrogen'] + 
        df['Methane'] + 
        df['Ethane'] + 
        df['Ethylene'] + 
        df['Acetylene']
    )
    
    # ========================================
    # Duval Triangle Percentages
    # ========================================
    triangle_sum = df['Methane'] + df['Ethylene'] + df['Acetylene'] + epsilon
    df['pct_CH4'] = 100 * df['Methane'] / triangle_sum
    df['pct_C2H4'] = 100 * df['Ethylene'] / triangle_sum
    df['pct_C2H2'] = 100 * df['Acetylene'] / triangle_sum
    
    # ========================================
    # Fault Indicators
    # ========================================
    # Thermal fault indicator (higher = hotter thermal fault)
    df['thermal_indicator'] = df['C2H4_C2H6_ratio']
    
    # Arcing indicator (higher = more severe arcing)
    df['arcing_indicator'] = df['C2H2_C2H4_ratio']
    
    # Partial discharge indicator (hydrogen-dominant)
    df['partial_discharge_indicator'] = df['Hydrogen'] / (df['TDCG'] + epsilon)
    
    # ========================================
    # CO/CO2 Ratio (Cellulose degradation)
    # ========================================
    if 'CO' in df.columns and 'CO2' in df.columns:
        df['CO_CO2_ratio'] = df['CO'] / (df['CO2'] + epsilon)
    
    # ========================================
    # Duval Triangle Fault Classification
    # ========================================
    df['duval_fault_type'] = df.apply(classify_duval_triangle, axis=1)
    
    # ========================================
    # Rogers Ratio Fault Classification
    # ========================================
    df['rogers_fault_type'] = df.apply(classify_rogers_ratio, axis=1)
    
    return df


def classify_duval_triangle(row: pd.Series) -> str:
    """
    Classify fault type using Duval Triangle method.
    
    Returns one of:
    - PD: Partial Discharge
    - D1: Discharge of low energy
    - D2: Discharge of high energy
    - T1: Thermal fault < 300°C
    - T2: Thermal fault 300-700°C
    - T3: Thermal fault > 700°C
    - DT: Mix of electrical and thermal
    """
    pct_ch4 = row.get('pct_CH4', 33.33)
    pct_c2h4 = row.get('pct_C2H4', 33.33)
    pct_c2h2 = row.get('pct_C2H2', 33.33)
    
    # Simplified Duval Triangle zones
    if pct_c2h2 > 29:
        if pct_c2h4 < 23:
            return 'D1'  # Low energy discharge
        else:
            return 'D2'  # High energy discharge
    elif pct_c2h4 > 50:
        if pct_ch4 < 20:
            return 'T3'  # Thermal > 700°C
        else:
            return 'T2'  # Thermal 300-700°C
    elif pct_ch4 > 98:
        return 'PD'  # Partial discharge
    elif pct_ch4 > 50:
        return 'T1'  # Thermal < 300°C
    else:
        return 'DT'  # Mixed


def classify_rogers_ratio(row: pd.Series) -> str:
    """
    Classify fault type using Rogers Four Ratio method.
    
    Returns fault type string.
    """
    r1 = row.get('CH4_H2_ratio', 1)
    r2 = row.get('C2H2_C2H4_ratio', 0)
    r3 = row.get('C2H4_C2H6_ratio', 1)
    
    # Rogers ratio interpretation
    if r2 > 3:
        return 'Partial_Discharge'
    elif r2 > 1 and row.get('C2H2_CH4_ratio', 0) > 1:
        return 'Arc_Discharge'
    elif r3 > 3:
        return 'High_Temperature_Thermal'
    elif r3 > 1 and r1 > 1:
        return 'Low_Medium_Thermal'
    else:
        return 'Normal'


def calculate_health_index(df: pd.DataFrame) -> pd.Series:
    """
    Calculate transformer health index (0-100) based on DGA readings.
    
    Higher score = healthier transformer.
    
    Args:
        df: DataFrame with engineered DGA features
    
    Returns:
        Series with health index values
    """
    # Normalize key indicators
    tdcg_score = 100 - np.clip(df['TDCG'] / 1000 * 100, 0, 100)
    arcing_score = 100 - np.clip(df['arcing_indicator'] * 20, 0, 100)
    thermal_score = 100 - np.clip(df['thermal_indicator'] * 10, 0, 100)
    pd_score = 100 - np.clip(df['partial_discharge_indicator'] * 100, 0, 100)
    
    # Weighted average
    health_index = (
        0.3 * tdcg_score +
        0.25 * arcing_score +
        0.25 * thermal_score +
        0.2 * pd_score
    )
    
    return health_index.clip(0, 100)


def get_maintenance_priority(health_index: float) -> str:
    """
    Convert health index to maintenance priority.
    
    Args:
        health_index: Value from 0-100
    
    Returns:
        Priority string: 'Critical', 'High', 'Medium', or 'Low'
    """
    if health_index < 40:
        return 'Critical'
    elif health_index < 60:
        return 'High'
    elif health_index < 80:
        return 'Medium'
    else:
        return 'Low'
