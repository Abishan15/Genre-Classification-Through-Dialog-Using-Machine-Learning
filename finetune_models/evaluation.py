#!/usr/bin/env python3
"""
Evaluation script for movie genre prediction model
Analyzes model performance and generates detailed metrics
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

class MovieGenreEvaluator:
    def __init__(self, model_path="models/fine_tuned"):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Load genre mapping
        with open("data/train_test_split/genre_mapping.json", "r") as f:
            self.genre_mapping = json.load(f)
        
        self.reverse_genre_mapping = {v: k for k, v in self.genre_mapping.items()}
        self.genres = list(self.reverse_genre_mapping.values())
        
    def load_test_data(self):
        """Load test data for evaluation"""
        test_df = pd.read_csv("data/train_test_split/test.csv")
        print(f"Loaded test data: {len(test_df)} samples")
        return test_df
    
    def predict_genres(self, texts):
        """Predict genres for given texts"""
        predictions = []
        
        for text in tqdm(texts, desc="Making predictions"):
            # Tokenize
            inputs = self.tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int().cpu().numpy()
            
            predictions.append(preds[0])
        
        return np.array(predictions)
    
    def evaluate_model(self, test_df):
        """Evaluate model performance"""
        print("Evaluating model performance...")
        
        # Get genre columns
        genre_cols = [col for col in test_df.columns if col not in ['movie_name', 'dialogue', 'clean_dialogue', 'genre', 'genre_list']]
        
        # Get true labels
        true_labels = test_df[genre_cols].values.astype(int)
        
        # Get predictions
        texts = test_df['clean_dialogue'].tolist()
        predictions = self.predict_genres(texts)
        
        # Calculate metrics for each genre
        results = {}
        for i, genre in enumerate(self.genres):
            genre_preds = predictions[:, i]
            genre_labels = true_labels[:, i]
            
            # Basic metrics
            accuracy = accuracy_score(genre_labels, genre_preds)
            precision = precision_score(genre_labels, genre_preds, zero_division=0)
            recall = recall_score(genre_labels, genre_preds, zero_division=0)
            f1 = f1_score(genre_labels, genre_preds, zero_division=0)
            
            # ROC AUC (if we have probabilities)
            try:
                auc = roc_auc_score(genre_labels, predictions[:, i])
            except:
                auc = 0.0
            
            results[genre] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'predictions': genre_preds,
                'true_labels': genre_labels
            }
        
        # Overall metrics
        overall_metrics = {
            'accuracy': np.mean([r['accuracy'] for r in results.values()]),
            'precision': np.mean([r['precision'] for r in results.values()]),
            'recall': np.mean([r['recall'] for r in results.values()]),
            'f1_score': np.mean([r['f1_score'] for r in results.values()]),
            'auc': np.mean([r['auc'] for r in results.values()])
        }
        
        results['overall'] = overall_metrics
        
        return results, predictions, true_labels
    
    def print_results(self, results):
        """Print evaluation results"""
        print("\n" + "="*60)
        print("MOVIE GENRE PREDICTION EVALUATION RESULTS")
        print("="*60)
        
        # Overall results
        overall = results['overall']
        print(f"\nOVERALL PERFORMANCE:")
        print(f"Accuracy:  {overall['accuracy']:.4f}")
        print(f"Precision: {overall['precision']:.4f}")
        print(f"Recall:    {overall['recall']:.4f}")
        print(f"F1-Score:  {overall['f1_score']:.4f}")
        print(f"AUC:       {overall['auc']:.4f}")
        
        # Per-genre results
        print(f"\nPER-GENRE PERFORMANCE:")
        print("-" * 60)
        print(f"{'Genre':<15} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-" * 60)
        
        for genre in self.genres:
            result = results[genre]
            print(f"{genre:<15} {result['accuracy']:<10.4f} {result['precision']:<10.4f} "
                  f"{result['recall']:<10.4f} {result['f1_score']:<10.4f}")
    
    def create_confusion_matrices(self, results, output_dir="models/fine_tuned"):
        """Create and save confusion matrices"""
        os.makedirs(output_dir, exist_ok=True)
        
        n_genres = len(self.genres)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, genre in enumerate(self.genres):
            if i < len(axes):
                result = results[genre]
                cm = confusion_matrix(result['true_labels'], result['predictions'])
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                axes[i].set_title(f'{genre} Confusion Matrix\nAccuracy: {result["accuracy"]:.3f}')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/detailed_confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrices saved to {output_dir}/detailed_confusion_matrices.png")
    
    def create_metrics_plot(self, results, output_dir="models/fine_tuned"):
        """Create metrics comparison plot"""
        os.makedirs(output_dir, exist_ok=True)
        
        genres = self.genres
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(genres))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [results[genre][metric] for genre in genres]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Genres')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance by Genre')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(genres, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/genre_performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Performance comparison plot saved to {output_dir}/genre_performance_comparison.png")
    
    def save_detailed_results(self, results, output_dir="models/fine_tuned"):
        """Save detailed evaluation results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results as JSON
        detailed_results = {}
        for genre, result in results.items():
            if genre != 'overall':
                detailed_results[genre] = {
                    'accuracy': float(result['accuracy']),
                    'precision': float(result['precision']),
                    'recall': float(result['recall']),
                    'f1_score': float(result['f1_score']),
                    'auc': float(result['auc'])
                }
            else:
                detailed_results[genre] = {
                    'accuracy': float(result['accuracy']),
                    'precision': float(result['precision']),
                    'recall': float(result['recall']),
                    'f1_score': float(result['f1_score']),
                    'auc': float(result['auc'])
                }
        
        with open(f"{output_dir}/detailed_evaluation_results.json", "w") as f:
            json.dump(detailed_results, f, indent=2)
        
        print(f"Detailed results saved to {output_dir}/detailed_evaluation_results.json")
    
    def run_evaluation(self):
        """Run complete evaluation pipeline"""
        print("Starting model evaluation...")
        
        # Load test data
        test_df = self.load_test_data()
        
        # Evaluate model
        results, predictions, true_labels = self.evaluate_model(test_df)
        
        # Print results
        self.print_results(results)
        
        # Create visualizations
        self.create_confusion_matrices(results)
        self.create_metrics_plot(results)
        
        # Save results
        self.save_detailed_results(results)
        
        print("\nEvaluation completed!")
        return results

def main():
    """Main function to run evaluation"""
    evaluator = MovieGenreEvaluator()
    results = evaluator.run_evaluation()
    
    print("\nEvaluation Summary:")
    print("=" * 50)
    print(f"Model evaluated: {evaluator.model_path}")
    print(f"Number of genres: {len(evaluator.genres)}")
    print(f"Genres: {evaluator.genres}")
    print(f"Overall accuracy: {results['overall']['accuracy']:.4f}")

if __name__ == "__main__":
    main()
