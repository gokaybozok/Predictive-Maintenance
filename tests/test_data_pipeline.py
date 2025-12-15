"""
Tests for data pipeline
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestFeatureEngineering:
    """Tests for DGA feature engineering"""
    
    def test_engineer_dga_features(self):
        """Test that DGA features are created correctly"""
        from src.data.feature_engineering import engineer_dga_features
        
        # Sample data
        df = pd.DataFrame({
            'Hydrogen': [100, 200, 150],
            'Methane': [50, 100, 75],
            'Ethylene': [30, 60, 45],
            'Ethane': [10, 20, 15],
            'Acetylene': [5, 10, 7],
            'CO': [400, 500, 450],
            'CO2': [2000, 2500, 2250]
        })
        
        result = engineer_dga_features(df)
        
        # Check new columns exist
        assert 'CH4_H2_ratio' in result.columns
        assert 'C2H4_C2H6_ratio' in result.columns
        assert 'TDCG' in result.columns
        assert 'pct_CH4' in result.columns
        assert 'duval_fault_type' in result.columns
        
        # Check TDCG calculation
        expected_tdcg = df['Hydrogen'] + df['Methane'] + df['Ethane'] + df['Ethylene'] + df['Acetylene']
        np.testing.assert_array_almost_equal(result['TDCG'], expected_tdcg)
    
    def test_classify_duval_triangle(self):
        """Test Duval Triangle classification"""
        from src.data.feature_engineering import classify_duval_triangle
        
        # High acetylene = discharge
        row = pd.Series({'pct_CH4': 20, 'pct_C2H4': 50, 'pct_C2H2': 30})
        assert classify_duval_triangle(row) == 'D1'
        
        # High ethylene = thermal
        row = pd.Series({'pct_CH4': 10, 'pct_C2H4': 70, 'pct_C2H2': 20})
        assert classify_duval_triangle(row) == 'T3'


class TestPreprocessing:
    """Tests for data preprocessing"""
    
    def test_check_data_quality(self):
        """Test data quality check function"""
        from src.utils.helpers import check_data_quality
        
        df = pd.DataFrame({
            'A': [1, 2, None, 4],
            'B': [1, 2, 3, 4],
            'C': ['x', 'y', 'z', 'w']
        })
        
        report = check_data_quality(df)
        
        assert report['total_rows'] == 4
        assert report['total_columns'] == 3
        assert report['missing_values']['A'] == 1
        assert report['duplicates'] == 0


class TestHelpers:
    """Tests for helper functions"""
    
    def test_format_duration(self):
        """Test duration formatting"""
        from src.utils.helpers import format_duration
        
        assert 'dakika' in format_duration(30)
        assert 'saat' in format_duration(90)
        assert 'gün' in format_duration(1500)
    
    def test_format_number(self):
        """Test number formatting"""
        from src.utils.helpers import format_number
        
        assert 'K' in format_number(1500)
        assert 'M' in format_number(1500000)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
