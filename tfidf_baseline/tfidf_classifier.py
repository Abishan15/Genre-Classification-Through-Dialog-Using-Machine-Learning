#!/usr/bin/env python3
"""
TF-IDF based Movie Genre Classifier
Traditional ML approach using TF-IDF features and multiple classifiers
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pickle
import warnings
warnings.filterwarnings('ignore')

class TFIDFGenreClassifier:
    def __init__(self, data_dir="../data/train_test_split"):
        self.data_dir = data_dir
        self.vectorizer = None
        self.classifier = None
        self.mlb = None
        self.genres = None
        self.best_model = None
        self.best_score = 0
        
    def load_data(self):
        """Load the processed data splits"""
        print("Loading processed data...")
        
        train_df = pd.read_csv(f"{self.data_dir}/train.csv")
        val_df = pd.read_csv(f"{self.data_dir}/val.csv")
        test_df = pd.read_csv(f"{self.data_dir}/test.csv")
        
        print(f"Train: {len(train_df)}, Val: {len(train_df)}, Test: {len(test_df)}")
        
        # Load genre mapping
        with open(f"{self.data_dir}/genre_mapping.json", "r") as f:
            genre_mapping = json.load(f)
        
        self.genres = [genre_mapping[str(i)] for i in range(len(genre_mapping))]
        print(f"Genres: {self.genres}")
        
        return train_df, val_df, test_df
    
    def prepare_data(self, df):
        """Prepare data for TF-IDF classification"""
        # Get genre columns (excluding metadata columns)
        genre_cols = [col for col in df.columns if col not in ['movie_name', 'dialogue', 'clean_dialogue', 'genre', 'genre_list']]
        
        # Prepare texts and labels
        texts = df['clean_dialogue'].tolist()
        labels = df[genre_cols].values.astype(int)
        
        return texts, labels
    
    def create_tfidf_features(self, train_texts, val_texts, test_texts):
        """Create TF-IDF features"""
        print("Creating TF-IDF features...")
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,  # Limit features to prevent overfitting
            ngram_range=(1, 2),  # Unigrams and bigrams
            min_df=2,           # Minimum document frequency
            max_df=0.95,        # Maximum document frequency
            stop_words='english',
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Fit on training data
        X_train = self.vectorizer.fit_transform(train_texts)
        X_val = self.vectorizer.transform(val_texts)
        X_test = self.vectorizer.transform(test_texts)
        
        print(f"TF-IDF features created:")
        print(f"  Training shape: {X_train.shape}")
        print(f"  Validation shape: {X_val.shape}")
        print(f"  Test shape: {X_test.shape}")
        print(f"  Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        return X_train, X_val, X_test
    
    def train_classifiers(self, X_train, y_train, X_val, y_val):
        """Train multiple classifiers and find the best one"""
        print("Training multiple classifiers...")
        
        classifiers = {
            'LogisticRegression': {
                'classifier': MultiOutputClassifier(LogisticRegression(random_state=42, max_iter=1000)),
                'params': {
                    'classifier__estimator__C': [0.1, 1.0, 10.0],
                    'classifier__estimator__penalty': ['l1', 'l2'],
                    'classifier__estimator__solver': ['liblinear']
                }
            },
            'RandomForest': {
                'classifier': MultiOutputClassifier(RandomForestClassifier(random_state=42, n_jobs=-1)),
                'params': {
                    'classifier__estimator__n_estimators': [50, 100],
                    'classifier__estimator__max_depth': [10, 20, None],
                    'classifier__estimator__min_samples_split': [2, 5]
                }
            },
            'NaiveBayes': {
                'classifier': MultiOutputClassifier(MultinomialNB()),
                'params': {
                    'classifier__estimator__alpha': [0.1, 0.5, 1.0, 2.0]
                }
            }
        }
        
        best_score = 0
        best_model = None
        best_name = None
        
        for name, config in classifiers.items():
            print(f"\nTraining {name}...")
            
            # Create pipeline
            pipeline = Pipeline([
                ('classifier', config['classifier'])
            ])
            
            # Grid search for hyperparameter tuning
            grid_search = GridSearchCV(
                pipeline, 
                config['params'], 
                cv=3, 
                scoring='f1_macro',
                n_jobs=-1,
                verbose=0
            )
            
            # Train the model
            grid_search.fit(X_train, y_train)
            
            # Evaluate on validation set
            y_pred = grid_search.predict(X_val)
            score = f1_score(y_val, y_pred, average='macro')
            
            print(f"  {name} - Best F1 Score: {score:.4f}")
            print(f"  Best params: {grid_search.best_params_}")
            
            if score > best_score:
                best_score = score
                best_model = grid_search.best_estimator_
                best_name = name
        
        print(f"\n🏆 Best classifier: {best_name} with F1 score: {best_score:.4f}")
        
        self.best_model = best_model
        self.best_score = best_score
        
        return best_model
    
    def evaluate_model(self, model, X_test, y_test, X_val, y_val):
        """Evaluate the best model"""
        print("\nEvaluating best model...")
        
        # Get probability scores for threshold optimization
        if hasattr(model, 'predict_proba'):
            prob_test = model.predict_proba(X_test)
            prob_val = model.predict_proba(X_val)
            
            # Convert list of arrays to single array for easier handling
            if isinstance(prob_test, list):
                prob_test_array = np.array([prob[:, 1] for prob in prob_test]).T
                prob_val_array = np.array([prob[:, 1] for prob in prob_val]).T
            else:
                prob_test_array = prob_test[:, 1]
                prob_val_array = prob_val[:, 1]
        else:
            # Fallback to regular predictions if no predict_proba
            y_pred_test = model.predict(X_test)
            y_pred_val = model.predict(X_val)
            prob_test_array = None
            prob_val_array = None
        
        # Find optimal threshold using validation set
        if prob_val_array is not None:
            print("Finding optimal threshold...")
            best_threshold = 0.5
            best_f1 = 0
            
            for threshold in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
                predictions = (prob_val_array > threshold).astype(int)
                
                # Calculate average F1 score across all genres
                f1_scores = []
                for i in range(y_val.shape[1]):
                    f1 = f1_score(y_val[:, i], predictions[:, i], zero_division=0)
                    f1_scores.append(f1)
                
                avg_f1 = np.mean(f1_scores)
                print(f"  Threshold {threshold:.2f}: F1 = {avg_f1:.4f}")
                
                if avg_f1 > best_f1:
                    best_f1 = avg_f1
                    best_threshold = threshold
            
            print(f"🏆 Optimal threshold: {best_threshold:.2f} (F1 = {best_f1:.4f})")
            
            # Use optimal threshold for test set predictions
            y_pred_test = (prob_test_array > best_threshold).astype(int)
            y_pred_val = (prob_val_array > best_threshold).astype(int)
        else:
            # Use regular predictions if no probabilities
            y_pred_test = model.predict(X_test)
            y_pred_val = model.predict(X_val)
        
        # Ensure predictions are 2D arrays
        if y_pred_test.ndim == 1:
            y_pred_test = y_pred_test.reshape(-1, 1)
        if y_pred_val.ndim == 1:
            y_pred_val = y_pred_val.reshape(-1, 1)
        
        # Calculate metrics for each genre
        results = {}
        for i, genre in enumerate(self.genres):
            # Test set metrics
            test_accuracy = accuracy_score(y_test[:, i], y_pred_test[:, i])
            test_precision = precision_score(y_test[:, i], y_pred_test[:, i], zero_division=0)
            test_recall = recall_score(y_test[:, i], y_pred_test[:, i], zero_division=0)
            test_f1 = f1_score(y_test[:, i], y_pred_test[:, i], zero_division=0)
            
            # Validation set metrics
            val_accuracy = accuracy_score(y_val[:, i], y_pred_val[:, i])
            val_precision = precision_score(y_val[:, i], y_pred_val[:, i], zero_division=0)
            val_recall = recall_score(y_val[:, i], y_pred_val[:, i], zero_division=0)
            val_f1 = f1_score(y_val[:, i], y_pred_val[:, i], zero_division=0)
            
            results[genre] = {
                'test': {
                    'accuracy': test_accuracy,
                    'precision': test_precision,
                    'recall': test_recall,
                    'f1_score': test_f1
                },
                'validation': {
                    'accuracy': val_accuracy,
                    'precision': val_precision,
                    'recall': val_recall,
                    'f1_score': val_f1
                }
            }
        
        # Overall metrics
        overall_test = {
            'accuracy': np.mean([r['test']['accuracy'] for r in results.values()]),
            'precision': np.mean([r['test']['precision'] for r in results.values()]),
            'recall': np.mean([r['test']['recall'] for r in results.values()]),
            'f1_score': np.mean([r['test']['f1_score'] for r in results.values()])
        }
        
        overall_val = {
            'accuracy': np.mean([r['validation']['accuracy'] for r in results.values()]),
            'precision': np.mean([r['validation']['precision'] for r in results.values()]),
            'recall': np.mean([r['validation']['recall'] for r in results.values()]),
            'f1_score': np.mean([r['validation']['f1_score'] for r in results.values()])
        }
        
        results['overall'] = {
            'test': overall_test,
            'validation': overall_val
        }
        
        return results, y_pred_test, y_test
    
    def print_results(self, results):
        """Print evaluation results"""
        print("\n" + "="*80)
        print("TF-IDF MOVIE GENRE CLASSIFICATION RESULTS")
        print("="*80)
        
        # Overall results
        overall_test = results['overall']['test']
        overall_val = results['overall']['validation']
        
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"{'Metric':<15} {'Test':<15} {'Validation':<15}")
        print("-" * 50)
        print(f"{'Accuracy':<15} {overall_test['accuracy']:<15.4f} {overall_val['accuracy']:<15.4f}")
        print(f"{'Precision':<15} {overall_test['precision']:<15.4f} {overall_val['precision']:<15.4f}")
        print(f"{'Recall':<15} {overall_test['recall']:<15.4f} {overall_val['recall']:<15.4f}")
        print(f"{'F1-Score':<15} {overall_test['f1_score']:<15.4f} {overall_val['f1_score']:<15.4f}")
        
        # Per-genre results
        print(f"\n🎭 PER-GENRE PERFORMANCE (Test Set):")
        print("-" * 80)
        print(f"{'Genre':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 80)
        
        for genre in self.genres:
            result = results[genre]['test']
            print(f"{genre:<15} {result['accuracy']:<12.4f} {result['precision']:<12.4f} "
                  f"{result['recall']:<12.4f} {result['f1_score']:<12.4f}")
    
    def create_visualizations(self, results, y_pred, y_true, output_dir="."):
        """Create performance visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Confusion matrices for each genre
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, genre in enumerate(self.genres):
            if i < len(axes):
                cm = confusion_matrix(y_true[:, i], y_pred[:, i])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                axes[i].set_title(f'{genre} Confusion Matrix\nF1: {results[genre]["test"]["f1_score"]:.3f}')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/tfidf_confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Performance comparison plot
        genres = self.genres
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(genres))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [results[genre]['test'][metric] for genre in genres]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Genres')
        ax.set_ylabel('Score')
        ax.set_title('TF-IDF Model Performance by Genre')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(genres, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/tfidf_performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualizations saved to {output_dir}")
    
    def save_results(self, results, output_dir="."):
        """Save evaluation results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results as JSON
        with open(f"{output_dir}/tfidf_evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save the best model
        with open(f"{output_dir}/tfidf_best_model.pkl", "wb") as f:
            pickle.dump(self.best_model, f)
        
        # Save the vectorizer
        with open(f"{output_dir}/tfidf_vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        
        print(f"Results and model saved to {output_dir}")
    
    def run_complete_pipeline(self):
        """Run the complete TF-IDF classification pipeline"""
        print("🚀 Starting TF-IDF Movie Genre Classification Pipeline")
        print("=" * 70)
        
        # Load data
        train_df, val_df, test_df = self.load_data()
        
        # Prepare data
        train_texts, train_labels = self.prepare_data(train_df)
        val_texts, val_labels = self.prepare_data(val_df)
        test_texts, test_labels = self.prepare_data(test_df)
        
        # Create TF-IDF features
        X_train, X_val, X_test = self.create_tfidf_features(train_texts, val_texts, test_texts)
        
        # Train classifiers
        best_model = self.train_classifiers(X_train, train_labels, X_val, val_labels)
        
        # Evaluate model
        results, y_pred, y_true = self.evaluate_model(best_model, X_test, test_labels, X_val, val_labels)
        
        # Print results
        self.print_results(results)
        
        # Create visualizations
        self.create_visualizations(results, y_pred, y_true)
        
        # Save results
        self.save_results(results)
        
        print("\n🎉 TF-IDF Pipeline Completed Successfully!")
        return results

def main():
    """Main function to run TF-IDF classification"""
    classifier = TFIDFGenreClassifier()
    results = classifier.run_complete_pipeline()
    
    print("\n" + "="*70)
    print("TF-IDF CLASSIFICATION SUMMARY")
    print("="*70)
    print(f"Best model: {classifier.best_model}")
    print(f"Best validation F1: {classifier.best_score:.4f}")
    print(f"Test set accuracy: {results['overall']['test']['accuracy']:.4f}")
    print(f"Test set F1-score: {results['overall']['test']['f1_score']:.4f}")

if __name__ == "__main__":
    main()
