#!/usr/bin/env python3
"""
Simple script to run the complete movie genre prediction training pipeline
"""

import os
import sys
import subprocess

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"{'='*60}")
    print(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✓ Command completed successfully!")
        if result.stdout:
            print("Output:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Command failed with exit code {e.returncode}")
        if e.stdout:
            print("Stdout:")
            print(e.stdout)
        if e.stderr:
            print("Stderr:")
            print(e.stderr)
        return False

def main():
    """Run the complete training pipeline"""
    print("🎬 MOVIE GENRE PREDICTION - COMPLETE TRAINING PIPELINE")
    print("=" * 70)
    
    # Check if virtual environment is activated
    if not os.environ.get('VIRTUAL_ENV'):
        print("⚠️  Warning: Virtual environment not detected.")
        print("   Make sure to activate your virtual environment first:")
        print("   source movie_genre_env/bin/activate")
        print()
    
    # Step 1: Data Preprocessing
    if not run_command("python src/data_preprocessing.py", "Data Preprocessing"):
        print("❌ Data preprocessing failed. Stopping pipeline.")
        return False
    
    # Step 2: Model Training
    if not run_command("python src/model_training.py", "Model Training"):
        print("❌ Model training failed. Stopping pipeline.")
        return False
    
    # Step 3: Model Evaluation
    if not run_command("python src/evaluation.py", "Model Evaluation"):
        print("❌ Model evaluation failed.")
        print("   You can still try inference with the trained model.")
    
    # Step 4: Test Inference
    print(f"\n{'='*60}")
    print("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print("\nYour model is ready! You can now:")
    print("1. Test interactive inference: python src/inference.py --interactive")
    print("2. Make predictions on a file: python src/inference.py --file your_file.txt")
    print("3. Make a single prediction: python src/inference.py --text 'Your dialogue here'")
    
    print("\nModel files are saved in: models/fine_tuned/")
    print("Evaluation results are saved in: models/fine_tuned/")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
