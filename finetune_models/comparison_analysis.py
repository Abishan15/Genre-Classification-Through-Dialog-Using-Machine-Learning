#!/usr/bin/env python3
"""
Comparison Analysis: TF-IDF vs Transformer Models
Analyzes and compares the performance of traditional ML vs modern transformer approaches
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class ModelComparison:
    def __init__(self):
        self.transformer_results = None
        self.tfidf_results = None
        self.genres = None
        
    def load_results(self):
        """Load results from both models"""
        print("Loading model results for comparison...")
        
        # Load transformer results
        transformer_path = "../models/fine_tuned/detailed_evaluation_results.json"
        if os.path.exists(transformer_path):
            with open(transformer_path, 'r') as f:
                self.transformer_results = json.load(f)
            print("✓ Transformer results loaded")
        else:
            print("✗ Transformer results not found")
            return False
        
        # Load TF-IDF results
        tfidf_path = "tfidf_evaluation_results.json"
        if os.path.exists(tfidf_path):
            with open(tfidf_path, 'r') as f:
                self.tfidf_results = json.load(f)
            print("✓ TF-IDF results loaded")
        else:
            print("✗ TF-IDF results not found")
            return False
        
        # Get genres from transformer results and map to text names
        genre_mapping = {
            '0': 'comedy', '1': 'crime', '2': 'drama', 
            '3': 'horror', '4': 'romance', '5': 'thriller'
        }
        self.genres = [genre_mapping[k] for k in self.transformer_results.keys() if k != 'overall']
        print(f"Genres: {self.genres}")
        
        # Create reverse mapping for accessing transformer results
        self.reverse_genre_mapping = {v: k for k, v in genre_mapping.items()}
        
        return True
    
    def create_comparison_table(self):
        """Create a comprehensive comparison table"""
        print("\n" + "="*100)
        print("MODEL COMPARISON: TF-IDF vs TRANSFORMER")
        print("="*100)
        
        # Overall comparison
        tf_overall = self.transformer_results['overall']
        tfidf_overall = self.tfidf_results['overall']['test']
        
        print(f"\n📊 OVERALL PERFORMANCE COMPARISON:")
        print("-" * 80)
        print(f"{'Metric':<15} {'TF-IDF':<15} {'Transformer':<15} {'Difference':<15} {'Winner':<10}")
        print("-" * 80)
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        for metric in metrics:
            tfidf_val = tfidf_overall[metric]
            tf_val = tf_overall[metric]
            diff = tfidf_val - tf_val
            winner = "TF-IDF" if tfidf_val > tf_val else "Transformer" if tf_val > tfidf_val else "Tie"
            
            print(f"{metric.title():<15} {tfidf_val:<15.4f} {tf_val:<15.4f} {diff:<+15.4f} {winner:<10}")
        
        # Per-genre comparison
        print(f"\n🎭 PER-GENRE PERFORMANCE COMPARISON:")
        print("-" * 100)
        print(f"{'Genre':<15} {'Metric':<12} {'TF-IDF':<12} {'Transformer':<12} {'Difference':<12} {'Winner':<10}")
        print("-" * 100)
        
        for genre in self.genres:
            if genre in self.tfidf_results and self.reverse_genre_mapping[genre] in self.transformer_results:
                tfidf_genre = self.tfidf_results[genre]['test']
                tf_genre = self.transformer_results[self.reverse_genre_mapping[genre]]
                
                for metric in metrics:
                    tfidf_val = tfidf_genre[metric]
                    tf_val = tf_genre[metric]
                    diff = tfidf_val - tf_val
                    winner = "TF-IDF" if tfidf_val > tf_val else "Transformer" if tf_val > tfidf_val else "Tie"
                    
                    print(f"{genre:<15} {metric.title():<12} {tfidf_val:<12.4f} {tf_val:<12.4f} {diff:<+12.4f} {winner:<10}")
    
    def create_comparison_plots(self):
        """Create comparison visualizations"""
        print("\nCreating comparison visualizations...")
        
        # 1. Overall performance comparison
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        tfidf_values = [self.tfidf_results['overall']['test'][m] for m in metrics]
        transformer_values = [self.transformer_results['overall'][m] for m in metrics]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, tfidf_values, width, label='TF-IDF', color='skyblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, transformer_values, width, label='Transformer', color='lightcoral', alpha=0.8)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Score')
        ax.set_title('Overall Performance: TF-IDF vs Transformer')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig("model_comparison_overall.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Per-genre F1-score comparison
        genres = self.genres
        tfidf_f1 = [self.tfidf_results[g]['test']['f1_score'] for g in genres]
        transformer_f1 = [self.transformer_results[self.reverse_genre_mapping[g]]['f1_score'] for g in genres]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(genres))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, tfidf_f1, width, label='TF-IDF', color='skyblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, transformer_f1, width, label='Transformer', color='lightcoral', alpha=0.8)
        
        ax.set_xlabel('Genres')
        ax.set_ylabel('F1-Score')
        ax.set_title('F1-Score by Genre: TF-IDF vs Transformer')
        ax.set_xticks(x)
        ax.set_xticklabels(genres, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig("model_comparison_genres.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Comparison plots saved")
    
    def statistical_analysis(self):
        """Perform statistical analysis of the comparison"""
        print("\n📈 STATISTICAL ANALYSIS:")
        print("-" * 50)
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        for metric in metrics:
            tfidf_values = [self.tfidf_results[g]['test'][metric] for g in self.genres]
            transformer_values = [self.transformer_results[self.reverse_genre_mapping[g]][metric] for g in self.genres]
            
            tfidf_mean = np.mean(tfidf_values)
            transformer_mean = np.mean(transformer_values)
            tfidf_std = np.std(tfidf_values)
            transformer_std = np.std(transformer_values)
            
            print(f"\n{metric.title()}:")
            print(f"  TF-IDF:      Mean = {tfidf_mean:.4f}, Std = {tfidf_std:.4f}")
            print(f"  Transformer: Mean = {transformer_mean:.4f}, Std = {transformer_std:.4f}")
            print(f"  Difference:  {tfidf_mean - transformer_mean:+.4f}")
            
            # Determine winner
            if tfidf_mean > transformer_mean:
                print(f"  Winner: TF-IDF (by {tfidf_mean - transformer_mean:.4f})")
            elif transformer_mean > tfidf_mean:
                print(f"  Winner: Transformer (by {transformer_mean - tfidf_mean:.4f})")
            else:
                print("  Winner: Tie")
    
    def create_summary_report(self):
        """Create a summary comparison report"""
        print("\n" + "="*100)
        print("COMPARISON SUMMARY REPORT")
        print("="*100)
        
        # Count wins for each model
        tfidf_wins = 0
        transformer_wins = 0
        ties = 0
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        for metric in metrics:
            tfidf_val = self.tfidf_results['overall']['test'][metric]
            tf_val = self.transformer_results['overall'][metric]
            
            if tfidf_val > tf_val:
                tfidf_wins += 1
            elif tf_val > tfidf_val:
                transformer_wins += 1
            else:
                ties += 1
        
        print(f"\n🏆 OVERALL WINNER ANALYSIS:")
        print(f"  TF-IDF Wins:     {tfidf_wins}")
        print(f"  Transformer Wins: {transformer_wins}")
        print(f"  Ties:            {ties}")
        
        if tfidf_wins > transformer_wins:
            print(f"  🎉 OVERALL WINNER: TF-IDF")
        elif transformer_wins > tfidf_wins:
            print(f"  🎉 OVERALL WINNER: Transformer")
        else:
            print(f"  🤝 OVERALL RESULT: Tie")
        
        # Key insights
        print(f"\n🔍 KEY INSIGHTS:")
        
        tfidf_f1 = self.tfidf_results['overall']['test']['f1_score']
        tf_f1 = self.transformer_results['overall']['f1_score']
        
        if tfidf_f1 > tf_f1:
            print(f"  • TF-IDF shows better F1-score ({tfidf_f1:.4f} vs {tf_f1:.4f})")
            print(f"  • Traditional ML approach may be more balanced for this dataset")
        else:
            print(f"  • Transformer shows better F1-score ({tf_f1:.4f} vs {tfidf_f1:.4f})")
            print(f"  • Deep learning approach captures more complex patterns")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        if tfidf_f1 > tf_f1:
            print(f"  • Consider using TF-IDF for production if interpretability is important")
            print(f"  • Transformer model could benefit from threshold tuning")
            print(f"  • Hybrid approach: Use TF-IDF as baseline, Transformer for edge cases")
        else:
            print(f"  • Transformer model shows superior performance")
            print(f"  • Consider TF-IDF only for lightweight applications")
            print(f"  • Focus on improving Transformer's threshold sensitivity")
    
    def run_comparison(self):
        """Run the complete comparison analysis"""
        print("🔍 Starting Model Comparison Analysis...")
        
        if not self.load_results():
            print("❌ Failed to load results. Please run both models first.")
            return
        
        # Create comparison table
        self.create_comparison_table()
        
        # Create comparison plots
        self.create_comparison_plots()
        
        # Statistical analysis
        self.statistical_analysis()
        
        # Summary report
        self.create_summary_report()
        
        print("\n🎉 Comparison analysis completed successfully!")
        print("Files created:")
        print("  - model_comparison_overall.png")
        print("  - model_comparison_genres.png")

def main():
    """Main function to run comparison"""
    comparison = ModelComparison()
    comparison.run_comparison()

if __name__ == "__main__":
    main()
