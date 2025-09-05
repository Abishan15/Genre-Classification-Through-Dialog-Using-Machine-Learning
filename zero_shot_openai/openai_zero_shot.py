#!/usr/bin/env python3
"""
OpenAI Zero-Shot Movie Genre Classification
Uses GPT models to classify movie genres from dialogue without fine-tuning
"""

import os
import json
import time
import pandas as pd
import numpy as np
from openai import OpenAI
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class OpenAIZeroShotClassifier:
    def __init__(self, model="gpt-4o-mini"):
        """
        Initialize OpenAI Zero-Shot Classifier (API key removed for security)
        Args:
            model (str): OpenAI model to use (gpt-4o-mini, gpt-4o, gpt-3.5-turbo)
        """
        # self.client = OpenAI(api_key=api_key)  # API key removed
        self.model = model
        self.genres = ['comedy', 'crime', 'drama', 'horror', 'romance', 'thriller']
        # System prompt for genre classification
        self.system_prompt = """You are a movie genre classification expert. 
Your task is to analyze movie dialogue and classify it into one or more genres from the following list:
- comedy: humorous, funny, light-hearted content
- crime: criminal activities, law enforcement, heists
- drama: emotional, character-driven, serious content
- horror: frightening, scary, supernatural content
- romance: love, relationships, romantic content
- thriller: suspenseful, exciting, edge-of-seat content

A single dialogue can belong to multiple genres. Respond with ONLY the genre names separated by commas, no explanations.
Example: "I love you forever"  romance,drama
Example: "The killer is in the house"  horror,thriller
Example: "That was hilarious!"  comedy"""

    def classify_dialogue(self, dialogue, max_retries=3):
        """
        Classify a single dialogue using OpenAI
        
        Args:
            dialogue (str): Movie dialogue text
            max_retries (int): Maximum number of retry attempts
            
        Returns:
            list: List of predicted genres
        """
        user_prompt = f"Classify this movie dialogue: '{dialogue}'"
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=50,
                    temperature=0.1,  # Low temperature for consistent results
                    timeout=30
                )
                
                # Extract and parse response
                content = response.choices[0].message.content.strip().lower()
                predicted_genres = [genre.strip() for genre in content.split(',')]
                
                # Validate genres
                valid_genres = [g for g in predicted_genres if g in self.genres]
                
                if valid_genres:
                    return valid_genres
                else:
                    print(f"Warning: Invalid genres in response: {content}")
                    return []
                    
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    print(f"Failed after {max_retries} attempts: {e}")
                    return []
        
        return []

    def classify_batch(self, dialogues, batch_size=10):
        """
        Classify multiple dialogues in batches
        
        Args:
            dialogues (list): List of dialogue texts
            batch_size (int): Number of dialogues to process in each batch
            
        Returns:
            list: List of predicted genre lists
        """
        all_predictions = []
        
        for i in tqdm(range(0, len(dialogues), batch_size), desc="Classifying dialogues"):
            batch = dialogues[i:i + batch_size]
            batch_predictions = []
            
            for dialogue in batch:
                prediction = self.classify_dialogue(dialogue)
                batch_predictions.append(prediction)
                time.sleep(0.1)  # Rate limiting
            
            all_predictions.extend(batch_predictions)
        
        return all_predictions

    def evaluate_predictions(self, y_true, y_pred):
        """
        Evaluate predictions using multiple metrics
        
        Args:
            y_true (list): List of actual genre lists
            y_true (list): List of predicted genre lists
            
        Returns:
            dict: Evaluation results
        """
        # Convert to binary format for evaluation
        mlb = MultiLabelBinarizer(classes=self.genres)
        y_true_binary = mlb.fit_transform(y_true)
        y_pred_binary = mlb.transform(y_pred)
        
        results = {}
        
        # Overall metrics
        overall_accuracy = accuracy_score(y_true_binary.flatten(), y_pred_binary.flatten())
        overall_precision = precision_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
        overall_recall = recall_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
        overall_f1 = f1_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
        
        results['overall'] = {
            'accuracy': overall_accuracy,
            'precision': overall_precision,
            'recall': overall_recall,
            'f1_score': overall_f1
        }
        
        # Per-genre metrics
        for i, genre in enumerate(self.genres):
            genre_accuracy = accuracy_score(y_true_binary[:, i], y_pred_binary[:, i])
            genre_precision = precision_score(y_true_binary[:, i], y_pred_binary[:, i], zero_division=0)
            genre_recall = recall_score(y_true_binary[:, i], y_pred_binary[:, i], zero_division=0)
            genre_f1 = f1_score(y_true_binary[:, i], y_pred_binary[:, i], zero_division=0)
            
            results[genre] = {
                'accuracy': genre_accuracy,
                'precision': genre_precision,
                'recall': genre_recall,
                'f1_score': genre_f1
            }
        
        return results, y_true_binary, y_pred_binary

    def print_results(self, results):
        """Print evaluation results in a formatted way"""
        print("\n" + "="*80)
        print("OPENAI ZERO-SHOT MOVIE GENRE CLASSIFICATION RESULTS")
        print("="*80)
        
        # Overall results
        overall = results['overall']
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"{'Metric':<15} {'Value':<15}")
        print("-" * 30)
        print(f"{'Accuracy':<15} {overall['accuracy']:<15.4f}")
        print(f"{'Precision':<15} {overall['precision']:<15.4f}")
        print(f"{'Recall':<15} {overall['recall']:<15.4f}")
        print(f"{'F1-Score':<15} {overall['f1_score']:<15.4f}")
        
        # Per-genre results
        print(f"\n🎭 PER-GENRE PERFORMANCE:")
        print("-" * 80)
        print(f"{'Genre':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 80)
        
        for genre in self.genres:
            result = results[genre]
            print(f"{genre:<15} {result['accuracy']:<12.4f} {result['precision']:<12.4f} "
                  f"{result['recall']:<12.4f} {result['f1_score']:<12.4f}")

    def create_visualizations(self, results, y_true, y_pred, output_dir="."):
        """Create performance visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Confusion matrices for each genre
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, genre in enumerate(self.genres):
            if i < len(axes):
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(y_true[:, i], y_pred[:, i])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                axes[i].set_title(f'{genre} Confusion Matrix\nF1: {results[genre]["f1_score"]:.3f}')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/openai_confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Performance comparison plot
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
        ax.set_title('OpenAI Zero-Shot Performance by Genre')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(genres)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/openai_performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Visualizations saved to {output_dir}/")

    def save_results(self, results, y_true, y_pred, output_dir="."):
        """Save evaluation results and predictions"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results
        with open(f"{output_dir}/openai_evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        # Save predictions for comparison
        predictions_data = {
            'genre': self.genres,
            'predictions': y_pred.tolist(),
            'actual': y_true.tolist()
        }
        
        with open(f"{output_dir}/openai_predictions.json", "w") as f:
            json.dump(predictions_data, f, indent=2)
        
        print(f"💾 Results saved to {output_dir}/")

def main():
    """Main execution function"""
    print("🚀 Starting OpenAI Zero-Shot Movie Genre Classification")
    print("="*80)
    
    # Initialize classifier (API key removed for security)
    # classifier = OpenAIZeroShotClassifier(api_key, model="gpt-4o-mini")
    print("[INFO] OpenAIZeroShotClassifier instantiation skipped: API key removed.")
    
    # Load test data
    print("📂 Loading test data...")
    test_df = pd.read_csv('../data/train_test_split/test.csv')
    
    # Prepare data
    dialogues = test_df['clean_dialogue'].values.tolist()
    actual_genres = test_df['genre_list'].apply(eval).values.tolist()  # Convert string back to list
    
    print(f"📊 Test set: {len(dialogues)} dialogues")
    print(f"🎭 Genres: {classifier.genres}")
    
    # Classify dialogues
    print("\n🤖 Running OpenAI zero-shot classification...")
    predicted_genres = classifier.classify_batch(dialogues, batch_size=5)
    
    # Evaluate results
    print("\n📈 Evaluating results...")
    results, y_true, y_pred = classifier.evaluate_predictions(actual_genres, predicted_genres)
    
    # Print results
    classifier.print_results(results)
    
    # Create visualizations
    print("\n🎨 Creating visualizations...")
    classifier.create_visualizations(results, y_true, y_pred)
    
    # Save results
    print("\n💾 Saving results...")
    classifier.save_results(results, y_true, y_pred)
    
    print("\n🎉 OpenAI Zero-Shot Pipeline Completed Successfully!")
    print("="*80)
    
    return results, predicted_genres

if __name__ == "__main__":
    main()
