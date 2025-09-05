#!/usr/bin/env python3
"""
Three-Way Model Comparison: TF-IDF vs Transformer vs OpenAI Zero-Shot
Comprehensive evaluation of all three approaches for movie genre classification
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class ThreeWayComparison:
    def __init__(self):
        """Initialize the comparison analysis"""
        self.models = ['TF-IDF', 'Transformer', 'OpenAI Zero-Shot']
        self.genres = ['comedy', 'crime', 'drama', 'horror', 'romance', 'thriller']
        self.metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
    def load_results(self):
        """Load results from all three models"""
        results = {}
        
        # Load TF-IDF results
        try:
            with open('../tfidf_baseline/tfidf_evaluation_results.json', 'r') as f:
                results['TF-IDF'] = json.load(f)
            print("✅ TF-IDF results loaded")
        except FileNotFoundError:
            print("❌ TF-IDF results not found")
            results['TF-IDF'] = None
        
        # Load Transformer results
        try:
            with open('../models/fine_tuned/detailed_evaluation_results.json', 'r') as f:
                results['Transformer'] = json.load(f)
            print("✅ Transformer results loaded")
        except FileNotFoundError:
            print("❌ Transformer results not found")
            results['Transformer'] = None
        
        # Load OpenAI results
        try:
            with open('openai_evaluation_results.json', 'r') as f:
                results['OpenAI Zero-Shot'] = json.load(f)
            print("✅ OpenAI results loaded")
        except FileNotFoundError:
            print("❌ OpenAI results not found")
            results['OpenAI Zero-Shot'] = None
        
        return results
    
    def create_comparison_table(self, results):
        """Create a comprehensive comparison table"""
        print("\n" + "="*100)
        print("THREE-WAY MODEL COMPARISON: TF-IDF vs TRANSFORMER vs OPENAI ZERO-SHOT")
        print("="*100)
        
        # Overall performance comparison
        print("\n📊 OVERALL PERFORMANCE COMPARISON:")
        print("-" * 100)
        print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 100)
        
        for model in self.models:
            if results[model] is not None:
                if 'overall' in results[model]:
                    overall = results[model]['overall']
                    print(f"{model:<20} {overall.get('accuracy', 0):<12.4f} "
                          f"{overall.get('precision', 0):<12.4f} "
                          f"{overall.get('recall', 0):<12.4f} "
                          f"{overall.get('f1_score', 0):<12.4f}")
                else:
                    # Handle transformer results format
                    if model == 'Transformer':
                        # Calculate overall from genre results
                        accuracies = [results[model][genre]['accuracy'] for genre in self.genres if genre in results[model]]
                        precisions = [results[model][genre]['precision'] for genre in self.genres if genre in results[model]]
                        recalls = [results[model][genre]['recall'] for genre in self.genres if genre in results[model]]
                        f1s = [results[model][genre]['f1_score'] for genre in self.genres if genre in results[model]]
                        
                        if accuracies:
                            print(f"{model:<20} {np.mean(accuracies):<12.4f} "
                                  f"{np.mean(precisions):<12.4f} "
                                  f"{np.mean(recalls):<12.4f} "
                                  f"{np.mean(f1s):<12.4f}")
        
        # Per-genre comparison
        print(f"\n🎭 PER-GENRE PERFORMANCE COMPARISON:")
        print("-" * 100)
        
        for genre in self.genres:
            print(f"\n{genre.upper()} GENRE:")
            print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
            print("-" * 80)
            
            for model in self.models:
                if results[model] is not None and genre in results[model]:
                    result = results[model][genre]
                    print(f"{model:<20} {result.get('accuracy', 0):<12.4f} "
                          f"{result.get('precision', 0):<12.4f} "
                          f"{result.get('recall', 0):<12.4f} "
                          f"{result.get('f1_score', 0):<12.4f}")
    
    def create_comparison_plots(self, results):
        """Create comprehensive comparison visualizations"""
        print("\n🎨 Creating comparison visualizations...")
        
        # 1. Overall performance comparison
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(self.metrics):
            values = []
            labels = []
            
            for model in self.models:
                if results[model] is not None:
                    if 'overall' in results[model]:
                        values.append(results[model]['overall'].get(metric, 0))
                    else:
                        # Handle transformer results
                        if model == 'Transformer':
                            metric_values = [results[model][genre][metric] for genre in self.genres if genre in results[model]]
                            values.append(np.mean(metric_values) if metric_values else 0)
                        else:
                            values.append(0)
                    labels.append(model)
            
            if values:
                bars = axes[i].bar(labels, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
                axes[i].set_title(f'Overall {metric.replace("_", " ").title()}')
                axes[i].set_ylabel('Score')
                axes[i].set_ylim(0, 1)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('three_way_overall_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Per-genre F1-score comparison
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(self.genres))
        width = 0.25
        
        for i, model in enumerate(self.models):
            if results[model] is not None:
                f1_scores = []
                for genre in self.genres:
                    if genre in results[model]:
                        f1_scores.append(results[model][genre].get('f1_score', 0))
                    else:
                        f1_scores.append(0)
                
                ax.bar(x + i * width, f1_scores, width, label=model, alpha=0.8)
        
        ax.set_xlabel('Genres')
        ax.set_ylabel('F1-Score')
        ax.set_title('F1-Score Comparison by Genre')
        ax.set_xticks(x + width)
        ax.set_xticklabels(self.genres)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('three_way_genre_f1_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Radar chart for overall performance
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Prepare data for radar chart
        angles = np.linspace(0, 2 * np.pi, len(self.metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        for model in self.models:
            if results[model] is not None:
                if 'overall' in results[model]:
                    overall = results[model]['overall']
                    values = [overall.get(metric, 0) for metric in self.metrics]
                else:
                    # Handle transformer results
                    if model == 'Transformer':
                        values = []
                        for metric in self.metrics:
                            metric_values = [results[model][genre][metric] for genre in self.genres if genre in results[model]]
                            values.append(np.mean(metric_values) if metric_values else 0)
                    else:
                        values = [0] * len(self.metrics)
                
                values += values[:1]  # Complete the circle
                ax.plot(angles, values, 'o-', linewidth=2, label=model, alpha=0.8)
                ax.fill(angles, values, alpha=0.1)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([metric.replace('_', ' ').title() for metric in self.metrics])
        ax.set_ylim(0, 1)
        ax.set_title('Overall Performance Radar Chart', size=16, y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig('three_way_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("📊 Comparison visualizations saved!")
    
    def generate_summary_report(self, results):
        """Generate a comprehensive summary report"""
        print("\n📋 Generating summary report...")
        
        report = {
            'summary': 'Three-Way Model Comparison: TF-IDF vs Transformer vs OpenAI Zero-Shot',
            'models_evaluated': [],
            'overall_rankings': {},
            'genre_rankings': {},
            'key_insights': [],
            'recommendations': []
        }
        
        # Collect model performance data
        model_performance = {}
        for model in self.models:
            if results[model] is not None:
                if 'overall' in results[model]:
                    overall = results[model]['overall']
                    model_performance[model] = {
                        'accuracy': overall.get('accuracy', 0),
                        'precision': overall.get('precision', 0),
                        'recall': overall.get('recall', 0),
                        'f1_score': overall.get('f1_score', 0)
                    }
                else:
                    # Handle transformer results
                    if model == 'Transformer':
                        accuracies = [results[model][genre]['accuracy'] for genre in self.genres if genre in results[model]]
                        precisions = [results[model][genre]['precision'] for genre in self.genres if genre in results[model]]
                        recalls = [results[model][genre]['recall'] for genre in self.genres if genre in results[model]]
                        f1s = [results[model][genre]['f1_score'] for genre in self.genres if genre in results[model]]
                        
                        if accuracies:
                            model_performance[model] = {
                                'accuracy': np.mean(accuracies),
                                'precision': np.mean(precisions),
                                'recall': np.mean(recalls),
                                'f1_score': np.mean(f1s)
                            }
        
        # Overall rankings
        for metric in self.metrics:
            sorted_models = sorted(model_performance.items(), key=lambda x: x[1][metric], reverse=True)
            report['overall_rankings'][metric] = [model for model, _ in sorted_models]
        
        # Genre rankings
        for genre in self.genres:
            genre_f1s = []
            for model in self.models:
                if results[model] is not None and genre in results[model]:
                    genre_f1s.append((model, results[model][genre].get('f1_score', 0)))
            
            if genre_f1s:
                sorted_genre = sorted(genre_f1s, key=lambda x: x[1], reverse=True)
                report['genre_rankings'][genre] = [model for model, _ in sorted_genre]
        
        # Key insights
        if model_performance:
            best_f1_model = max(model_performance.items(), key=lambda x: x[1]['f1_score'])
            best_accuracy_model = max(model_performance.items(), key=lambda x: x[1]['accuracy'])
            
            report['key_insights'].extend([
                f"Best F1-Score: {best_f1_model[0]} ({best_f1_model[1]['f1_score']:.3f})",
                f"Best Accuracy: {best_accuracy_model[0]} ({best_accuracy_model[1]['accuracy']:.3f})",
                f"Model Count: {len(model_performance)} models evaluated"
            ])
        
        # Recommendations
        report['recommendations'].extend([
            "Use TF-IDF for interpretable, fast, and cost-effective solutions",
            "Use Transformer for maximum accuracy when computational resources allow",
            "Use OpenAI Zero-Shot for quick prototyping and when no training data is available",
            "Consider ensemble approaches combining multiple models for best performance"
        ])
        
        # Save report
        with open('three_way_comparison_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print("📋 Summary report saved as 'three_way_comparison_report.json'")
        
        # Print summary
        print("\n" + "="*80)
        print("SUMMARY REPORT")
        print("="*80)
        
        print(f"\n🏆 OVERALL RANKINGS:")
        for metric in self.metrics:
            if metric in report['overall_rankings']:
                print(f"{metric.replace('_', ' ').title()}: {' > '.join(report['overall_rankings'][metric])}")
        
        print(f"\n🎭 GENRE-SPECIFIC RANKINGS (F1-Score):")
        for genre in self.genres:
            if genre in report['genre_rankings']:
                print(f"{genre.title()}: {' > '.join(report['genre_rankings'][genre])}")
        
        print(f"\n💡 KEY INSIGHTS:")
        for insight in report['key_insights']:
            print(f"  • {insight}")
        
        print(f"\n🎯 RECOMMENDATIONS:")
        for rec in report['recommendations']:
            print(f"  • {rec}")
    
    def run_comparison(self):
        """Run the complete comparison analysis"""
        print("🚀 Starting Three-Way Model Comparison")
        print("="*80)
        
        # Load results
        results = self.load_results()
        
        if not any(results.values()):
            print("❌ No model results found. Please run the models first.")
            return
        
        # Create comparison table
        self.create_comparison_table(results)
        
        # Create comparison plots
        self.create_comparison_plots(results)
        
        # Generate summary report
        self.generate_summary_report(results)
        
        print("\n🎉 Three-Way Comparison Completed Successfully!")
        print("="*80)

def main():
    """Main execution function"""
    comparator = ThreeWayComparison()
    comparator.run_comparison()

if __name__ == "__main__":
    main()
