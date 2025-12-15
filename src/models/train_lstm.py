"""
LSTM Model Training for Overload Prediction
NOTE: This script is meant for reference - use Colab notebook for GPU training

Author: Gökay
"""

import joblib
import numpy as np
from pathlib import Path

# Paths
SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results/metrics")


def build_lstm_model(input_shape: tuple, output_units: int = 1):
    """
    Build Bidirectional LSTM model for time-series prediction.
    
    Args:
        input_shape: (timesteps, features)
        output_units: Number of output units (1 for binary classification)
    
    Returns:
        Compiled Keras model
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        print("❌ TensorFlow not installed!")
        print("   For LSTM training, use Google Colab notebook.")
        return None
    
    model = keras.Sequential([
        # First Bidirectional LSTM layer
        layers.Bidirectional(
            layers.LSTM(128, return_sequences=True, dropout=0.3),
            input_shape=input_shape
        ),
        layers.BatchNormalization(),
        
        # Second Bidirectional LSTM layer
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=False, dropout=0.3)
        ),
        layers.BatchNormalization(),
        
        # Dense layers
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(output_units, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    return model


def train_lstm_overload():
    """
    Train LSTM model for overload prediction.
    
    ⚠️ This should be run on GPU (use Colab notebook instead)
    """
    print("\n" + "=" * 60)
    print("🤖 TRAINING: LSTM Overload Predictor")
    print("=" * 60)
    
    print("\n⚠️  WARNING: LSTM training is resource-intensive!")
    print("   For best results, use the Colab notebook with GPU.")
    print("   Notebook: notebooks/03_dataset2_lstm_training.ipynb")
    
    # Load preprocessed data
    splits_file = SPLITS_DIR / "dataset2_etdataset_splits.pkl"
    
    if not splits_file.exists():
        print("\n❌ Preprocessed splits not found!")
        print("   Run: python main.py --mode preprocess")
        return None
    
    data = joblib.load(splits_file)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"\n📊 Data loaded:")
    print(f"   Train sequences: {len(X_train)}")
    print(f"   Test sequences: {len(X_test)}")
    print(f"   Sequence shape: {X_train.shape[1:]} (timesteps, features)")
    
    # Build model
    model = build_lstm_model(input_shape=X_train.shape[1:])
    
    if model is None:
        return None
    
    print("\n📋 Model Summary:")
    model.summary()
    
    # Ask user before training
    print("\n" + "=" * 60)
    print("⏳ Ready to train. This may take 30-60 minutes on CPU.")
    print("   Consider using Colab notebook for faster GPU training.")
    print("=" * 60)
    
    response = input("\nProceed with CPU training? (y/n): ").strip().lower()
    
    if response != 'y':
        print("Training cancelled. Use Colab notebook instead.")
        return None
    
    # Train
    try:
        from tensorflow import keras
        
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=50,
            batch_size=64,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    patience=10, 
                    restore_best_weights=True,
                    monitor='val_auc',
                    mode='max'
                ),
                keras.callbacks.ReduceLROnPlateau(
                    factor=0.5,
                    patience=5,
                    monitor='val_loss'
                )
            ],
            verbose=1
        )
        
        # Evaluate
        print("\n📈 Final Evaluation:")
        results = model.evaluate(X_test, y_test, verbose=0)
        print(f"   Loss: {results[0]:.4f}")
        print(f"   Accuracy: {results[1]:.4f}")
        print(f"   AUC: {results[2]:.4f}")
        
        # Save model
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(MODELS_DIR / 'lstm_overload.h5')
        print(f"\n💾 Saved: models/lstm_overload.h5")
        
        # Save metrics
        import json
        metrics = {
            'model': 'LSTM_Overload',
            'loss': float(results[0]),
            'accuracy': float(results[1]),
            'auc': float(results[2]),
            'epochs_trained': len(history.history['loss']),
            'sequence_length': int(X_train.shape[1]),
            'n_features': int(X_train.shape[2])
        }
        
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_DIR / 'lstm_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print("\n✅ LSTM training complete!")
        
        return {
            'model': model,
            'history': history.history,
            'metrics': metrics
        }
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        print("   Please use Colab notebook for GPU training.")
        return None


if __name__ == "__main__":
    train_lstm_overload()
