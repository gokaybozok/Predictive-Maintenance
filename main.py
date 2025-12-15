"""
BEDAŞ Predictive Maintenance System
Main orchestrator script for training and evaluation

Author: Gökay
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def setup_directories():
    """Create all required directories"""
    dirs = [
        "data/raw",
        "data/processed",
        "data/splits",
        "models",
        "results/metrics",
        "results/plots",
        "results/reports",
    ]
    
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        gitkeep = Path(d) / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()
    
    print("✅ Directory structure created!")


def check_datasets():
    """Check if required datasets are present"""
    required_files = {
        "Transformer DGA": "data/raw/transformer_dga.csv",
        "ETDataset": "data/raw/ETDataset",
        "AI4I 2020": "data/raw/ai4i_2020.csv",
        "Power Faults": "data/raw/power_faults.csv",
        "İBB Outages": ["data/raw/ibb_outages.csv", "data/raw/ibb_outages.xlsx"],
    }
    
    print("\n📊 Checking datasets...")
    all_present = True
    
    for name, path in required_files.items():
        if isinstance(path, list):
            found = any(Path(p).exists() for p in path)
        else:
            found = Path(path).exists()
        
        status = "✅" if found else "❌"
        print(f"  {status} {name}")
        
        if not found:
            all_present = False
    
    return all_present


def preprocess_data():
    """Run data preprocessing pipeline"""
    print("\n🔧 Preprocessing data...")
    
    from src.data.preprocess import preprocess_all_datasets
    preprocess_all_datasets()
    
    print("✅ Data preprocessing complete!")


def train_all_models():
    """Train all ML models"""
    print("\n🤖 Training models...")
    print("⚠️  Note: For GPU training, use the Colab notebooks instead!")
    
    from src.models.train_baseline import train_baseline_ai4i
    from src.models.train_dga import train_dga_models
    from src.models.train_faults import train_fault_classifier
    
    # Train CPU-friendly models
    print("\n[1/3] Training AI4I Baseline...")
    train_baseline_ai4i()
    
    print("\n[2/3] Training DGA Models...")
    train_dga_models()
    
    print("\n[3/3] Training Fault Classifier...")
    train_fault_classifier()
    
    print("\n⚠️  LSTM model should be trained on Colab with GPU!")
    print("✅ CPU model training complete!")


def evaluate_models():
    """Evaluate all trained models"""
    print("\n📈 Evaluating models...")
    
    from src.evaluation.metrics import evaluate_all_models
    evaluate_all_models()
    
    print("✅ Model evaluation complete!")


def run_dashboard():
    """Launch the Streamlit dashboard"""
    print("\n🚀 Launching dashboard...")
    import subprocess
    subprocess.run(["streamlit", "run", "dashboard/app.py"])


def main():
    parser = argparse.ArgumentParser(
        description="BEDAŞ Predictive Maintenance System"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["setup", "check", "preprocess", "train", "evaluate", "dashboard", "all"],
        default="check",
        help="Operation mode"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🔌 BEDAŞ Predictive Maintenance System")
    print("=" * 60)
    
    if args.mode == "setup":
        setup_directories()
    
    elif args.mode == "check":
        setup_directories()
        check_datasets()
    
    elif args.mode == "preprocess":
        if not check_datasets():
            print("\n❌ Missing datasets! Please add them to data/raw/")
            return
        preprocess_data()
    
    elif args.mode == "train":
        train_all_models()
    
    elif args.mode == "evaluate":
        evaluate_models()
    
    elif args.mode == "dashboard":
        run_dashboard()
    
    elif args.mode == "all":
        setup_directories()
        if check_datasets():
            preprocess_data()
            train_all_models()
            evaluate_models()
            print("\n🎉 All steps complete! Run with --mode dashboard to view results.")
        else:
            print("\n❌ Missing datasets! Please add them to data/raw/")


if __name__ == "__main__":
    main()
