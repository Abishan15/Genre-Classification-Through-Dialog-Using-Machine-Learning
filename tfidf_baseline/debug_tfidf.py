#!/usr/bin/env python3
"""
Debug script for TF-IDF model predictions
"""

import pickle
import json
import numpy as np
from tfidf_inference import TFIDFInference

def debug_tfidf():
    print("🔍 Debugging TF-IDF Model Predictions")
    print("="*50)
    
    try:
        # Load the model
        tfidf = TFIDFInference()
        
        # Test texts
        test_texts = [
            "You either get shot or you shoot.",
            "That was the funniest joke I've ever heard!",
            "I love you forever and always",
            "The killer is hiding in the shadows",
            "This is so romantic and beautiful",
            "I'm terrified of what's in there"
        ]
        
        print(f"✅ Model loaded successfully")
        print(f"📊 Testing {len(test_texts)} different text samples...")
        print()
        
        for i, text in enumerate(test_texts, 1):
            print(f"Test {i}: '{text}'")
            print("-" * 40)
            
            # Test with dynamic threshold (default)
            result = tfidf.predict_simple(text)
            
            predicted_genres = [genre for genre, pred in result.items() 
                              if genre != '_threshold_used' and genre != '_max_probability' and pred['predicted']]
            
            threshold_used = result.get('_threshold_used', 'N/A')
            max_prob = result.get('_max_probability', 'N/A')
            
            print(f"  Dynamic Threshold: {predicted_genres}")
            print(f"    Threshold Used: {threshold_used}")
            print(f"    Max Probability: {max_prob:.3f}")
            
            # Show probabilities for predicted genres
            if predicted_genres:
                print(f"    Probabilities:")
                for genre in predicted_genres:
                    prob = result[genre]['probability']
                    print(f"      {genre}: {prob:.3f}")
            
            print()
        
        # Let's also check the raw model output
        print("🔬 Raw Model Analysis")
        print("-" * 40)
        
        # Test one text with detailed analysis
        test_text = "You either get shot or you shoot."
        print(f"Analyzing: '{test_text}'")
        
        # Get raw probabilities
        text_clean = tfidf.preprocess_text(test_text)
        text_vectorized = tfidf.vectorizer.transform([text_clean])
        
        if hasattr(tfidf.model, 'predict_proba'):
            raw_probs = tfidf.model.predict_proba(text_vectorized)
            print(f"Raw probabilities shape: {np.array(raw_probs).shape}")
            
            if isinstance(raw_probs, list):
                # MultiOutputClassifier format
                processed_probs = np.array([prob[:, 1] for prob in raw_probs]).T
                print(f"Processed probabilities shape: {processed_probs.shape}")
                print(f"Processed probabilities: {processed_probs[0]}")
                
                # Check each genre's probability
                for i, genre in enumerate(tfidf.genres):
                    print(f"  {genre}: {processed_probs[0, i]:.3f}")
            else:
                print(f"Direct probabilities: {raw_probs[0]}")
        
        print("\n🎯 Debug completed!")
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_tfidf()
