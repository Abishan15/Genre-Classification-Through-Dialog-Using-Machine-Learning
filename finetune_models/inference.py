#!/usr/bin/env python3
"""
Inference script for movie genre prediction
Makes predictions on new dialogue samples
"""

import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import argparse

class MovieGenrePredictor:
    def __init__(self, model_path="models/fine_tuned"):
        # Always resolve model_path relative to this script's directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        abs_model_path = os.path.join(script_dir, os.path.normpath(model_path))
        self.model_path = abs_model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(abs_model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(abs_model_path)
        self.model.to(self.device)
        self.model.eval()

        # Load genre mapping
        genre_map_path = os.path.join(script_dir, "..", "data", "train_test_split", "genre_mapping.json")
        with open(genre_map_path, "r") as f:
            self.genre_mapping = json.load(f)

        self.genres = [self.genre_mapping[str(i)] for i in range(len(self.genre_mapping))]
        print(f"Loaded model with {len(self.genres)} genres: {self.genres}")
    
    def predict_single(self, text, threshold=0.5):
        """Predict genres for a single text"""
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
            preds = (probs > threshold).int().cpu().numpy()
            confidence_scores = probs.cpu().numpy()
        
        # Get predicted genres
        predicted_genres = []
        for i, pred in enumerate(preds[0]):
            if pred == 1:
                genre = self.genres[i]
                confidence = confidence_scores[0][i]
                predicted_genres.append({
                    'genre': genre,
                    'confidence': float(confidence)
                })
        
        # Sort by confidence
        predicted_genres.sort(key=lambda x: x['confidence'], reverse=True)
        
        return {
            'text': text,
            'predicted_genres': predicted_genres,
            'all_probabilities': {
                genre: float(confidence_scores[0][i]) 
                for i, genre in enumerate(self.genres)
            }
        }
    
    def predict_batch(self, texts, threshold=0.5):
        """Predict genres for multiple texts"""
        results = []
        
        for text in texts:
            result = self.predict_single(text, threshold)
            results.append(result)
        
        return results
    
    def print_prediction(self, result):
        """Print prediction results in a formatted way"""
        print("\n" + "="*80)
        print("MOVIE GENRE PREDICTION")
        print("="*80)
        
        # Print input text (truncated if too long)
        text = result['text']
        if len(text) > 100:
            text = text[:100] + "..."
        print(f"Input Text: {text}")
        
        # Print predicted genres
        if result['predicted_genres']:
            print(f"\nPredicted Genres:")
            for pred in result['predicted_genres']:
                print(f"  • {pred['genre']:<15} (Confidence: {pred['confidence']:.3f})")
        else:
            print(f"\nNo genres predicted above threshold")
        
        # Print all probabilities
        print(f"\nAll Genre Probabilities:")
        print("-" * 50)
        for genre, prob in result['all_probabilities'].items():
            status = "✓" if prob > 0.5 else " "
            print(f"  {status} {genre:<15} {prob:.3f}")
    
    def interactive_mode(self):
        """Run interactive prediction mode"""
        print("\nInteractive Movie Genre Prediction")
        print("Enter dialogue text to predict genres (type 'quit' to exit)")
        print("-" * 60)
        
        while True:
            try:
                text = input("\nEnter dialogue text: ").strip()
                
                if text.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not text:
                    print("Please enter some text.")
                    continue
                
                # Make prediction
                result = self.predict_single(text)
                self.print_prediction(result)
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def predict_from_file(self, file_path, output_file=None):
        """Predict genres for texts from a file"""
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return
        
        # Read file
        with open(file_path, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        print(f"Loaded {len(texts)} texts from {file_path}")
        
        # Make predictions
        results = self.predict_batch(texts)
        
        # Save results
        if output_file is None:
            output_file = file_path.replace('.txt', '_predictions.json')
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Predictions saved to {output_file}")
        
        # Print summary
        print(f"\nPrediction Summary:")
        print(f"Total texts: {len(texts)}")
        
        genre_counts = {}
        for result in results:
            for pred in result['predicted_genres']:
                genre = pred['genre']
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        print(f"Genre distribution:")
        for genre, count in sorted(genre_counts.items()):
            print(f"  {genre}: {count}")

def main():
    parser = argparse.ArgumentParser(description="Movie Genre Prediction Inference")
    parser.add_argument("--model_path", default="models/fine_tuned", 
                       help="Path to the fine-tuned model")
    parser.add_argument("--text", help="Single text to predict")
    parser.add_argument("--file", help="File containing texts to predict")
    parser.add_argument("--output", help="Output file for predictions")
    parser.add_argument("--interactive", action="store_true", 
                       help="Run in interactive mode")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Confidence threshold for predictions")
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = MovieGenrePredictor(args.model_path)
    
    if args.text:
        # Single text prediction
        result = predictor.predict_single(args.text, args.threshold)
        predictor.print_prediction(result)
    
    elif args.file:
        # File-based prediction
        predictor.predict_from_file(args.file, args.output)
    
    elif args.interactive:
        # Interactive mode
        predictor.interactive_mode()
    
    else:
        # Default to interactive mode
        predictor.interactive_mode()

if __name__ == "__main__":
    main()
