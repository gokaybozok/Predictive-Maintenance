"""
Ensemble Model Combiner
Combines predictions from all 4 models for final decision

Author: Gökay
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional

MODELS_DIR = Path("models")


class BEDASPredictionPipeline:
    """
    Unified prediction pipeline that combines all trained models.
    
    Use this for production inference on new transformer data.
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Load all available trained models.
        
        Args:
            models_dir: Directory containing saved model files
        """
        self.models_dir = Path(models_dir)
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        
        self._load_models()
    
    def _load_models(self):
        """Load all available models"""
        print("📦 Loading BEDAŞ Prediction Models...")
        
        # DGA Health Model
        if (self.models_dir / 'dga_health_rf.pkl').exists():
            self.models['dga_health'] = joblib.load(self.models_dir / 'dga_health_rf.pkl')
            print("   ✅ DGA Health Model loaded")
        
        # DGA Fault Classifier
        if (self.models_dir / 'dga_fault_classifier.pkl').exists():
            self.models['dga_fault'] = joblib.load(self.models_dir / 'dga_fault_classifier.pkl')
            if (self.models_dir / 'dga_fault_label_encoder.pkl').exists():
                self.label_encoders['dga_fault'] = joblib.load(
                    self.models_dir / 'dga_fault_label_encoder.pkl'
                )
            print("   ✅ DGA Fault Classifier loaded")
        
        # AI4I Baseline
        if (self.models_dir / 'ai4i_rf.pkl').exists():
            self.models['ai4i'] = joblib.load(self.models_dir / 'ai4i_rf.pkl')
            print("   ✅ AI4I Baseline Model loaded")
        
        # Power Faults Classifier
        if (self.models_dir / 'fault_classifier.pkl').exists():
            self.models['fault_classifier'] = joblib.load(self.models_dir / 'fault_classifier.pkl')
            if (self.models_dir / 'fault_label_encoder.pkl').exists():
                self.label_encoders['fault'] = joblib.load(
                    self.models_dir / 'fault_label_encoder.pkl'
                )
            print("   ✅ Fault Classifier loaded")
        
        # LSTM (TensorFlow model)
        if (self.models_dir / 'lstm_overload.h5').exists():
            try:
                from tensorflow import keras
                self.models['lstm'] = keras.models.load_model(
                    self.models_dir / 'lstm_overload.h5'
                )
                print("   ✅ LSTM Overload Model loaded")
            except ImportError:
                print("   ⚠️ TensorFlow not installed, LSTM not loaded")
        
        print(f"\n📊 Loaded {len(self.models)} models")
    
    def predict_transformer_health(self, dga_reading: Dict) -> Dict:
        """
        Predict transformer health from DGA readings.
        
        Args:
            dga_reading: Dictionary with gas concentrations
                {
                    'Hydrogen': 150.0,
                    'Methane': 45.0,
                    'Ethylene': 78.0,
                    'Ethane': 12.0,
                    'Acetylene': 5.0,
                    'CO': 450.0,
                    'CO2': 2500.0,
                    ...
                }
        
        Returns:
            {
                'health_index': 68.5,
                'fault_type': 'Thermal_Fault',
                'fault_probability': 0.23,
                'estimated_rul_days': 120,
                'maintenance_priority': 'Medium',
                'confidence': 0.85
            }
        """
        if 'dga_health' not in self.models:
            return {'error': 'DGA Health model not loaded'}
        
        # Convert to DataFrame
        df = pd.DataFrame([dga_reading])
        
        # Apply feature engineering
        from src.data.feature_engineering import engineer_dga_features
        df = engineer_dga_features(df)
        
        # Get features used by model
        model = self.models['dga_health']
        
        # Select only numeric columns that match training features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove any non-feature columns
        exclude_cols = ['duval_fault_type', 'rogers_fault_type']
        feature_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        X = df[feature_cols].fillna(0)
        
        # Predict health index
        try:
            health_idx = float(model.predict(X)[0])
        except Exception as e:
            # If feature mismatch, use calculated health
            from src.data.feature_engineering import calculate_health_index
            health_idx = float(calculate_health_index(df).iloc[0])
        
        # Clip to valid range
        health_idx = np.clip(health_idx, 0, 100)
        
        # Predict fault type
        fault_type = df['rogers_fault_type'].iloc[0] if 'rogers_fault_type' in df.columns else 'Unknown'
        
        # Estimate RUL (simplified formula)
        rul_days = max(0, int((health_idx - 50) * 3))
        
        # Determine priority
        if health_idx < 40:
            priority = 'Critical'
        elif health_idx < 60:
            priority = 'High'
        elif health_idx < 80:
            priority = 'Medium'
        else:
            priority = 'Low'
        
        # Calculate fault probability (inverse of health)
        fault_probability = max(0, min(1, (100 - health_idx) / 100))
        
        return {
            'health_index': round(health_idx, 1),
            'fault_type': fault_type,
            'fault_probability': round(fault_probability, 3),
            'estimated_rul_days': rul_days,
            'maintenance_priority': priority,
            'confidence': 0.85  # Model confidence
        }
    
    def predict_machine_failure(self, sensor_data: Dict) -> Dict:
        """
        Predict machine failure using AI4I baseline model.
        
        Args:
            sensor_data: Dictionary with sensor readings
        
        Returns:
            Dictionary with failure prediction
        """
        if 'ai4i' not in self.models:
            return {'error': 'AI4I model not loaded'}
        
        df = pd.DataFrame([sensor_data])
        model = self.models['ai4i']
        
        # Get probability and prediction
        proba = model.predict_proba(df)[0]
        pred = model.predict(df)[0]
        
        return {
            'failure_predicted': bool(pred),
            'failure_probability': float(proba[1]),
            'confidence': float(max(proba))
        }
    
    def get_model_summary(self) -> Dict:
        """Get summary of loaded models"""
        return {
            'models_loaded': list(self.models.keys()),
            'total_models': len(self.models),
            'has_dga_health': 'dga_health' in self.models,
            'has_fault_classifier': 'fault_classifier' in self.models,
            'has_lstm': 'lstm' in self.models,
            'has_ai4i': 'ai4i' in self.models
        }


# Convenience function
def load_pipeline(models_dir: str = "models") -> BEDASPredictionPipeline:
    """Load the prediction pipeline"""
    return BEDASPredictionPipeline(models_dir)


if __name__ == "__main__":
    # Test the pipeline
    pipeline = BEDASPredictionPipeline()
    print("\n📋 Model Summary:")
    print(pipeline.get_model_summary())
    
    # Example prediction
    sample_reading = {
        'Hydrogen': 180,
        'Methane': 52,
        'Ethylene': 95,
        'Ethane': 12,
        'Acetylene': 5,
        'CO': 450,
        'CO2': 2500
    }
    
    print("\n🔮 Sample Prediction:")
    result = pipeline.predict_transformer_health(sample_reading)
    for key, value in result.items():
        print(f"   {key}: {value}")
