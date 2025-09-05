#!/usr/bin/env python3
"""
Data preprocessing script for movie genre prediction
Cleans and prepares dialogue data for fine-tuning
"""

import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import re

class MovieDataPreprocessor:
    def __init__(self, data_path="data/movie_data.xlsx"):
        self.data_path = data_path
        self.mlb = MultiLabelBinarizer()
        
    def load_data(self):
        """Load the movie data from Excel file"""
        try:
            df = pd.read_excel(self.data_path)
            print(f"Loaded data with shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Rename columns to match our expected format
            df = df.rename(columns={
                'Movie Name': 'movie_name',
                'Script Line': 'dialogue',
                'Genre': 'genre'
            })
            
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_dialogue(self, text):
        """Clean and preprocess dialogue text"""
        if pd.isna(text) or text == '':
            return ""
        
        # Convert to string
        text = str(text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\'\"]', '', text)
        
        # Strip whitespace
        text = text.strip()
        
        return text
    
    def process_genres(self, genres):
        """Process genre labels - handle both single and multiple genres"""
        if pd.isna(genres) or genres == '':
            return []
        
        # Convert to string
        genres = str(genres)
        
        # Split by common delimiters
        if ',' in genres:
            genre_list = [g.strip() for g in genres.split(',')]
        elif ';' in genres:
            genre_list = [g.strip() for g in genres.split(';')]
        elif '|' in genres:
            genre_list = [g.strip() for g in genres.split('|')]
        else:
            genre_list = [genres.strip()]
        
        # Clean genre names
        genre_list = [g.lower() for g in genre_list if g.strip()]
        
        return genre_list
    
    def prepare_data(self, df):
        """Prepare data for training"""
        print("Preparing data for training...")
        
        # Clean dialogue
        df['clean_dialogue'] = df['dialogue'].apply(self.clean_dialogue)
        
        # Process genres
        df['genre_list'] = df['genre'].apply(self.process_genres)
        
        # Remove rows with empty dialogue or no genres
        df = df[(df['clean_dialogue'] != '') & (df['genre_list'].apply(len) > 0)]
        
        print(f"Data after cleaning: {df.shape}")
        
        # Get unique genres
        all_genres = []
        for genres in df['genre_list']:
            all_genres.extend(genres)
        
        unique_genres = sorted(list(set(all_genres)))
        print(f"Unique genres found: {len(unique_genres)}")
        print(f"Genres: {unique_genres}")
        
        # Create genre encoding
        genre_encoding = self.mlb.fit_transform(df['genre_list'])
        genre_df = pd.DataFrame(genre_encoding, columns=self.mlb.classes_)
        
        # Combine with original data
        final_df = pd.concat([df.reset_index(drop=True), genre_df], axis=1)
        
        return final_df, unique_genres
    
    def split_data(self, df, test_size=0.2, val_size=0.1):
        """Split data into train, validation, and test sets"""
        print("Splitting data into train/validation/test sets...")
        
        # First split: train+val vs test
        train_val, test = train_test_split(df, test_size=test_size, random_state=42, stratify=df['genre_list'])
        
        # Second split: train vs val
        train, val = train_test_split(train_val, test_size=val_size, random_state=42, 
                                    stratify=train_val['genre_list'])
        
        print(f"Train set: {train.shape}")
        print(f"Validation set: {val.shape}")
        print(f"Test set: {test.shape}")
        
        return train, val, test
    
    def save_data(self, train, val, test, output_dir="data/train_test_split"):
        """Save processed data splits"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as CSV
        train.to_csv(f"{output_dir}/train.csv", index=False)
        val.to_csv(f"{output_dir}/val.csv", index=False)
        test.to_csv(f"{output_dir}/test.csv", index=False)
        
        # Save genre mapping
        genre_mapping = {i: genre for i, genre in enumerate(self.mlb.classes_)}
        with open(f"{output_dir}/genre_mapping.json", 'w') as f:
            json.dump(genre_mapping, f, indent=2)
        
        print(f"Data saved to {output_dir}")
    
    def run_preprocessing(self):
        """Run complete preprocessing pipeline"""
        print("Starting data preprocessing...")
        
        # Load data
        df = self.load_data()
        if df is None:
            return None
        
        # Prepare data
        processed_df, genres = self.prepare_data(df)
        
        # Split data
        train, val, test = self.split_data(processed_df)
        
        # Save data
        self.save_data(train, val, test)
        
        print("Preprocessing completed successfully!")
        return {
            'train': train,
            'val': val,
            'test': test,
            'genres': genres,
            'mlb': self.mlb
        }

def main():
    """Main function to run preprocessing"""
    preprocessor = MovieDataPreprocessor()
    result = preprocessor.run_preprocessing()
    
    if result:
        print("\nPreprocessing Summary:")
        print(f"Total unique genres: {len(result['genres'])}")
        print(f"Training samples: {len(result['train'])}")
        print(f"Validation samples: {len(result['val'])}")
        print(f"Test samples: {len(result['test'])}")

if __name__ == "__main__":
    main()
