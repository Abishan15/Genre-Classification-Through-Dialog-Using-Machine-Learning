#!/usr/bin/env python3
"""
TF-IDF Model Inference Script
Makes genre predictions using the trained TF-IDF classifier
"""

import os
import json
import pickle
import numpy as np
import argparse
from sklearn.feature_extraction.text import TfidfVectorizer

class TFIDFInference:
    def __init__(self, model_dir="."):
        self.model_dir = model_dir
        self.model = None
        self.vectorizer = None
        self.genres = None
        
        # Load the trained model and vectorizer
        self.load_model()
    
    def load_model(self):
        """Load the trained TF-IDF model and vectorizer"""
        try:
            # Use absolute paths to avoid directory issues
            current_file_dir = os.path.dirname(os.path.abspath(__file__))
            
            # Load model
            model_path = os.path.join(current_file_dir, "tfidf_best_model.pkl")
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            
            # Load vectorizer
            vectorizer_path = os.path.join(current_file_dir, "tfidf_vectorizer.pkl")
            with open(vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            
            # Load genre mapping
            genre_mapping_path = os.path.join(current_file_dir, "..", "data", "train_test_split", "genre_mapping.json")
            with open(genre_mapping_path, "r") as f:
                genre_mapping = json.load(f)
            
            self.genres = [genre_mapping[str(i)] for i in range(len(genre_mapping))]
            
            print(f"✓ TF-IDF model loaded successfully")
            print(f"  Model: {type(self.model).__name__}")
            print(f"  Genres: {self.genres}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Please ensure you have run the TF-IDF training first")
    
    def preprocess_text(self, text):
        """
        Preprocesses the input text for vectorization.
        """
        if not text:
            return ""
        
        import re
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\'\"]', '', text)
        
        # Basic text normalization
        text = text.strip()
        
        return text
    
    def predict_simple(self, text, threshold=None):
        """
        Predict genres for a given text with intelligent thresholding
        
        Args:
            text (str): Input dialogue text
            threshold (float): Probability threshold for positive prediction (if None, uses dynamic threshold)
        
        Returns:
            dict: Genre predictions in format {genre: {'predicted': bool, 'probability': float}}
        """
        if self.model is None or self.vectorizer is None:
            print("Model not loaded. Please check your setup.")
            # Return empty results instead of None
            return {genre: {'predicted': False, 'probability': 0.0} for genre in self.genres}
        
        try:
            # Preprocess text
            text_clean = self.preprocess_text(text)
            
            # Vectorize text
            text_vectorized = self.vectorizer.transform([text_clean])
            
            # Get predictions
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(text_vectorized)
                if isinstance(probabilities, list):
                    # MultiOutputClassifier returns list of arrays
                    probabilities = np.array([prob[:, 1] for prob in probabilities]).T
                
                # Dynamic threshold if none provided
                if threshold is None:
                    # Use adaptive threshold based on the text content
                    max_prob = np.max(probabilities[0])
                    
                    if max_prob > 0.8:
                        # High confidence text - use higher threshold
                        threshold = 0.6
                    elif max_prob > 0.5:
                        # Medium confidence text - use medium threshold
                        threshold = 0.3
                    elif max_prob > 0.3:
                        # Lower confidence text - use lower threshold
                        threshold = 0.2
                    else:
                        # Very low confidence - use very low threshold
                        threshold = 0.15
                
                # Apply threshold and get predictions
                predictions = (probabilities > threshold).astype(int)
                
                # If no genres detected, try with a lower threshold
                if np.sum(predictions) == 0:
                    lower_threshold = max(0.1, threshold * 0.5)
                    predictions = (probabilities > lower_threshold).astype(int)
                    threshold = lower_threshold
                
                # If still no genres, take the top 2 most likely
                if np.sum(predictions) == 0:
                    top_indices = np.argsort(probabilities[0])[-2:]
                    predictions = np.zeros_like(predictions)
                    predictions[0, top_indices] = 1
                    threshold = "Dynamic (Top-2)"
                
            else:
                predictions = self.model.predict(text_vectorized)
                probabilities = None
                threshold = "N/A (no probabilities)"
            
            # Format results in the expected format for Flask app
            results = {}
            for i, genre in enumerate(self.genres):
                predicted = bool(predictions[0, i])
                prob = float(probabilities[0, i]) if probabilities is not None else 0.0
                
                results[genre] = {
                    'predicted': predicted,
                    'probability': prob
                }
            
            # Add threshold information to results (only if probabilities exist)
            if probabilities is not None:
                results['_threshold_used'] = threshold
                results['_max_probability'] = float(np.max(probabilities[0]))
            else:
                results['_threshold_used'] = threshold
                results['_max_probability'] = 0.0
            
            return results
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            # Return empty results on error instead of None
            return {genre: {'predicted': False, 'probability': 0.0} for genre in self.genres}
    
    def predict_single(self, text, threshold=0.5):
        """Predict genres for a single text"""
        if self.model is None or self.vectorizer is None:
            print("Model not loaded. Please check your setup.")
            return None
        
        # Vectorize the text
        text_vectorized = self.vectorizer.transform([text])
        
        # Get predictions
        if hasattr(self.model, 'predict_proba'):
            # For models that support probability prediction
            probabilities = self.model.predict_proba(text_vectorized)
            # Handle MultiOutputClassifier output format
            if isinstance(probabilities, list):
                # MultiOutputClassifier returns list of arrays
                probabilities = np.array([prob[:, 1] for prob in probabilities]).T
            predictions = (probabilities > threshold).astype(int)
        else:
            # For models that only support class prediction
            predictions = self.model.predict(text_vectorized)
            probabilities = None
        
        # Get predicted genres
        predicted_genres = []
        for i, pred in enumerate(predictions[0]):
            if pred == 1:
                genre = self.genres[i]
                confidence = probabilities[0][i] if probabilities is not None else 1.0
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
                genre: float(probabilities[0][i]) if probabilities is not None else 0.0
                for i, genre in enumerate(self.genres)
            } if probabilities is not None else None
        }
    
    def print_prediction(self, result):
        """Print prediction results in a formatted way"""
        if result is None:
            return
        
        print("\n" + "="*80)
        print("TF-IDF MOVIE GENRE PREDICTION")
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
        
        # Print all probabilities if available
        if result['all_probabilities']:
            print(f"\nAll Genre Probabilities:")
            print("-" * 50)
            for genre, prob in result['all_probabilities'].items():
                status = "✓" if prob > 0.5 else " "
                print(f"  {status} {genre:<15} {prob:.3f}")
    
    def interactive_mode(self):
        """Run interactive prediction mode"""
        print("\nInteractive TF-IDF Movie Genre Prediction")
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
        results = []
        for text in texts:
            result = self.predict_single(text)
            if result:
                results.append(result)
        
        # Save results
        if output_file is None:
            output_file = file_path.replace('.txt', '_tfidf_predictions.json')
        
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
    parser = argparse.ArgumentParser(description="TF-IDF Movie Genre Prediction Inference")
    parser.add_argument("--text", help="Single text to predict")
    parser.add_argument("--file", help="File containing texts to predict")
    parser.add_argument("--output", help="Output file for predictions")
    parser.add_argument("--interactive", action="store_true", 
                       help="Run in interactive mode")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Confidence threshold for predictions")
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = TFIDFInference()
    
    if args.text:
        # Single text prediction
        result = inference.predict_single(args.text, args.threshold)
        inference.print_prediction(result)
    
    elif args.file:
        # File-based prediction
        inference.predict_from_file(args.file, args.output)
    
    elif args.interactive:
        # Interactive mode
        inference.interactive_mode()
    
    else:
        # Default to interactive mode
        inference.interactive_mode()

if __name__ == "__main__":
    main()
