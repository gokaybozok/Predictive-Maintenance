"""
Tests for ML models
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestModels:
    """Tests for model functions"""
    
    def test_evaluate_binary_classifier(self):
        """Test binary classifier evaluation"""
        from src.evaluation.metrics import evaluate_binary_classifier
        
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.4, 0.3, 0.9])
        
        results = evaluate_binary_classifier(y_true, y_pred, y_proba)
        
        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1' in results
        assert 'roc_auc' in results
        assert 0 <= results['accuracy'] <= 1
    
    def test_evaluate_regressor(self):
        """Test regressor evaluation"""
        from src.evaluation.metrics import evaluate_regressor
        
        y_true = np.array([10, 20, 30, 40, 50])
        y_pred = np.array([12, 18, 32, 38, 52])
        
        results = evaluate_regressor(y_true, y_pred)
        
        assert 'r2' in results
        assert 'mae' in results
        assert 'rmse' in results
        assert results['mae'] > 0
    
    def test_saidi_calculation(self):
        """Test SAIDI metric calculation"""
        from src.evaluation.metrics import calculate_saidi
        
        df = pd.DataFrame({
            'duration_minutes': [60, 30, 45],
            'customers_affected': [100, 200, 150],
            'total_customers': [10000, 10000, 10000]
        })
        
        saidi = calculate_saidi(df)
        
        # Total customer-minutes = 60*100 + 30*200 + 45*150 = 6000 + 6000 + 6750 = 18750
        # SAIDI = 18750 / 10000 = 1.875
        assert saidi == pytest.approx(1.875, rel=0.01)
    
    def test_saifi_calculation(self):
        """Test SAIFI metric calculation"""
        from src.evaluation.metrics import calculate_saifi
        
        df = pd.DataFrame({
            'customers_affected': [100, 200, 150],
            'total_customers': [10000, 10000, 10000]
        })
        
        saifi = calculate_saifi(df)
        
        # Total interrupted = 100 + 200 + 150 = 450
        # SAIFI = 450 / 10000 = 0.045
        assert saifi == pytest.approx(0.045, rel=0.01)


class TestEnsemblePipeline:
    """Tests for ensemble pipeline"""
    
    def test_pipeline_initialization(self):
        """Test pipeline can be initialized without errors"""
        from src.models.ensemble import BEDASPredictionPipeline
        
        # Should not raise error even without models
        pipeline = BEDASPredictionPipeline(models_dir="nonexistent")
        
        assert pipeline is not None
        assert hasattr(pipeline, 'models')
        assert hasattr(pipeline, 'predict_transformer_health')
    
    def test_health_prediction_structure(self):
        """Test health prediction returns correct structure"""
        from src.models.ensemble import BEDASPredictionPipeline
        
        pipeline = BEDASPredictionPipeline()
        
        result = pipeline.predict_transformer_health({
            'Hydrogen': 100,
            'Methane': 50,
            'Ethylene': 30,
            'Ethane': 10,
            'Acetylene': 5,
            'CO': 400,
            'CO2': 2000
        })
        
        # Should return dict with expected keys (even if model not loaded)
        assert isinstance(result, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
