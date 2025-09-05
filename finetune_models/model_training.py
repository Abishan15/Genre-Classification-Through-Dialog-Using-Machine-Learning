#!/usr/bin/env python3
"""
Model training script for movie genre prediction
Fine-tunes a transformer model on dialogue data
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

class MovieGenreTrainer:
    def __init__(self, model_name="distilbert-base-uncased", num_labels=6):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        
        # Load genre mapping
        with open("data/train_test_split/genre_mapping.json", "r") as f:
            self.genre_mapping = json.load(f)
        
        self.reverse_genre_mapping = {v: k for k, v in self.genre_mapping.items()}
        
    def load_data(self):
        """Load processed data splits"""
        print("Loading processed data...")
        
        train_df = pd.read_csv("data/train_test_split/train.csv")
        val_df = pd.read_csv("data/train_test_split/val.csv")
        test_df = pd.read_csv("data/train_test_split/test.csv")
        
        print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def tokenize_data(self, texts):
        """Tokenize the dialogue texts"""
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
    
    def prepare_dataset(self, df):
        """Prepare dataset for training"""
        # Get genre columns (excluding metadata columns)
        genre_cols = [col for col in df.columns if col not in ['movie_name', 'dialogue', 'clean_dialogue', 'genre', 'genre_list']]
        
        # Prepare texts and labels
        texts = df['clean_dialogue'].tolist()
        labels = df[genre_cols].values.astype(np.float32)
        
        # Tokenize
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Create dataset
        dataset = Dataset.from_dict({
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels': labels
        })
        
        return dataset
    
    def train_model(self, train_dataset, val_dataset, output_dir="models/fine_tuned"):
        """Train the model"""
        print("Starting model training...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=2,
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
        )
        
        # Train the model
        trainer.train()
        
        # Save the final model
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"Model saved to {output_dir}")
        return trainer
    
    def evaluate_model(self, test_dataset, trainer):
        """Evaluate the model on test set"""
        print("Evaluating model...")
        
        # Get predictions
        predictions = trainer.predict(test_dataset)
        preds = predictions.predictions
        labels = predictions.label_ids
        
        # Convert logits to predictions
        pred_labels = (preds > 0).astype(int)
        
        # Calculate metrics for each genre
        results = {}
        for i, genre in enumerate(self.reverse_genre_mapping.values()):
            genre_preds = pred_labels[:, i]
            genre_labels = labels[:, i]
            
            accuracy = accuracy_score(genre_labels, genre_preds)
            results[genre] = {
                'accuracy': accuracy,
                'predictions': genre_preds,
                'true_labels': genre_labels
            }
        
        # Overall accuracy
        overall_accuracy = np.mean([r['accuracy'] for r in results.values()])
        print(f"Overall accuracy: {overall_accuracy:.4f}")
        
        # Print per-genre results
        for genre, result in results.items():
            print(f"{genre}: {result['accuracy']:.4f}")
        
        return results
    
    def save_results(self, results, output_dir="models/fine_tuned"):
        """Save evaluation results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results as JSON
        with open(f"{output_dir}/evaluation_results.json", "w") as f:
            json.dump({k: {'accuracy': float(v['accuracy'])} for k, v in results.items()}, f, indent=2)
        
        # Create confusion matrix plots
        self.plot_confusion_matrices(results, output_dir)
    
    def plot_confusion_matrices(self, results, output_dir):
        """Plot confusion matrices for each genre"""
        n_genres = len(results)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, (genre, result) in enumerate(results.items()):
            if i < len(axes):
                cm = confusion_matrix(result['true_labels'], result['predictions'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                axes[i].set_title(f'{genre} Confusion Matrix')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrices saved to {output_dir}/confusion_matrices.png")
    
    def run_training(self):
        """Run complete training pipeline"""
        print("Starting movie genre prediction training pipeline...")
        
        # Load data
        train_df, val_df, test_df = self.load_data()
        
        # Prepare datasets
        print("Preparing datasets...")
        train_dataset = self.prepare_dataset(train_df)
        val_dataset = self.prepare_dataset(val_df)
        test_dataset = self.prepare_dataset(test_df)
        
        # Train model
        trainer = self.train_model(train_dataset, val_dataset)
        
        # Evaluate model
        results = self.evaluate_model(test_dataset, trainer)
        
        # Save results
        self.save_results(results)
        
        print("Training pipeline completed!")
        return trainer, results

def main():
    """Main function to run training"""
    trainer = MovieGenreTrainer()
    model, results = trainer.run_training()
    
    print("\nTraining Summary:")
    print("=" * 50)
    print(f"Model: {trainer.model_name}")
    print(f"Number of genres: {trainer.num_labels}")
    print(f"Genres: {list(trainer.reverse_genre_mapping.values())}")
    
    print("\nFinal Results:")
    for genre, result in results.items():
        print(f"{genre}: {result['accuracy']:.4f}")

if __name__ == "__main__":
    main()
