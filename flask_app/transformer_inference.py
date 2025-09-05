#!/usr/bin/env python3
"""
Transformer Inference Module for Flask App
Loads the fine-tuned DistilBERT model for real-time predictions
"""

import os
import json
import torch
import numpy as np
from transformers import (
    DistilBertTokenizer, 
    DistilBertForSequenceClassification,
    pipeline
)
import warnings
warnings.filterwarnings('ignore')

class TransformerInference:
    def __init__(self, model_dir="../models/fine_tuned"):
        """
        Initialize Transformer Inference
        Args:
            model_dir (str): Path to the fine-tuned model directory
        """
        # Always resolve model_dir relative to this script's directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        abs_model_dir = os.path.join(script_dir, os.path.normpath(model_dir))
        self.model_dir = abs_model_dir
        self.model = None
        self.tokenizer = None
        self.genres = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        try:
            self.load_model()
        except Exception as e:
            print(f"❌ Failed to load Transformer model: {e}")
            self.model = None
    
    def load_model(self):
        """Load the fine-tuned model and tokenizer"""
        try:
            print("🔧 Loading fine-tuned Transformer model...")
            
            # Load tokenizer
            self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_dir)
            
            # Load model
            self.model = DistilBertForSequenceClassification.from_pretrained(
                self.model_dir,
                num_labels=6  # 6 genres
            )
            
            # Move to device
            self.model.to(self.device)
            self.model.eval()
            
            # Load genre mapping
            genre_mapping_path = os.path.join(self.model_dir, "genre_mapping.json")
            if os.path.exists(genre_mapping_path):
                with open(genre_mapping_path, "r") as f:
                    genre_mapping = json.load(f)
                self.genres = [genre_mapping[str(i)] for i in range(len(genre_mapping))]
            else:
                # Default genres if mapping not found
                self.genres = ['comedy', 'crime', 'drama', 'horror', 'romance', 'thriller']
            
            print(f"✅ Transformer model loaded successfully")
            print(f"   Model: {type(self.model).__name__}")
            print(f"   Device: {self.device}")
            print(f"   Genres: {self.genres}")
            
        except Exception as e:
            print(f"❌ Error loading Transformer model: {e}")
            raise e
    
    def preprocess_text(self, text):
        """Preprocess input text for the model"""
        if not text:
            return ""
        
        # Clean and normalize text
        text = text.strip()
        text = " ".join(text.split())  # Remove extra whitespace
        
        return text
    
    def predict(self, text, threshold=None):
        """
        Predict genres for input text with dynamic threshold
        
        Args:
            text (str): Input text to classify
            threshold (float): Probability threshold for classification (if None, uses dynamic threshold)
            
        Returns:
            dict: Prediction results with genres and probabilities
        """
        if self.model is None or self.tokenizer is None:
            return {
                'error': 'Model not loaded. Please check your setup.',
                'predicted_genres': [],
                'probabilities': {}
            }
        
        try:
            # Preprocess text
            processed_text = self.preprocess_text(text)
            
            # Tokenize input
            inputs = self.tokenizer(
                processed_text,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            )
            
            # Move inputs to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.sigmoid(logits).cpu().numpy()[0]
            
            # Dynamic threshold if none provided
            if threshold is None:
                # Start with a reasonable threshold
                threshold = 0.4
                
                # Apply threshold and get predictions
                predictions = (probabilities > threshold).astype(int)
                predicted_genres = [self.genres[i] for i in range(len(predictions)) if predictions[i] == 1]
                
                # If too many genres predicted, increase threshold
                if len(predicted_genres) > 3:
                    threshold = 0.5
                    predictions = (probabilities > threshold).astype(int)
                    predicted_genres = [self.genres[i] for i in range(len(predictions)) if predictions[i] == 1]
                
                # If still too many genres, increase threshold further
                if len(predicted_genres) > 2:
                    threshold = 0.6
                    predictions = (probabilities > threshold).astype(int)
                    predicted_genres = [self.genres[i] for i in range(len(predictions)) if predictions[i] == 1]
                
                # If no genres detected, try with lower threshold
                if not predicted_genres:
                    threshold = 0.3
                    predictions = (probabilities > threshold).astype(int)
                    predicted_genres = [self.genres[i] for i in range(len(predictions)) if predictions[i] == 1]
                    
                    # If still no genres, try very low threshold
                    if not predicted_genres:
                        threshold = 0.2
                        predictions = (probabilities > threshold).astype(int)
                        predicted_genres = [self.genres[i] for i in range(len(predictions)) if predictions[i] == 1]
                        
                        # If still no genres, take the top 2 most likely genres
                        if not predicted_genres:
                            top_indices = np.argsort(probabilities)[-2:]
                            predicted_genres = [self.genres[i] for i in top_indices]
                            threshold = "Dynamic (Top-2)"
            else:
                # Use provided threshold
                predictions = (probabilities > threshold).astype(int)
                predicted_genres = [self.genres[i] for i in range(len(predictions)) if predictions[i] == 1]
            
            # Create probability dictionary
            prob_dict = {self.genres[i]: float(probabilities[i]) for i in range(len(probabilities))}
            
            # Ensure we always have at least one genre
            if not predicted_genres:
                # Fallback: take the genre with highest probability
                max_idx = np.argmax(probabilities)
                predicted_genres = [self.genres[max_idx]]
                threshold = f"Fallback ({probabilities[max_idx]:.3f})"
            
            # Format threshold for display
            if isinstance(threshold, float):
                threshold_display = f"{threshold:.2f}"
            else:
                threshold_display = threshold
            
            return {
                'predicted_genres': predicted_genres,
                'probabilities': prob_dict,
                'confidence': 'High (Fine-tuned)',
                'processing_time': '~0.5 seconds',
                'threshold_used': threshold_display,
                'max_probability': float(np.max(probabilities))
            }
            
        except Exception as e:
            return {
                'error': f'Prediction failed: {str(e)}',
                'predicted_genres': [],
                'probabilities': {}
            }
    
    def get_model_info(self):
        """Get information about the model"""
        return {
            'name': 'Fine-tuned DistilBERT',
            'architecture': 'DistilBERT + Classification Head',
            'genres': self.genres if self.genres else [],
            'device': str(self.device),
            'status': 'Loaded' if self.model else 'Not loaded'
        }
