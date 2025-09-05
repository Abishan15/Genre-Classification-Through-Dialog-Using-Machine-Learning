#!/usr/bin/env python3
"""
Simple script to explore the movie data structure
"""

import os
import sys

def main():
    print("Movie Genre Prediction Project - Data Explorer")
    print("=" * 50)
    
    # Check if data file exists
    data_file = "data/movie_data.xlsx"
    if not os.path.exists(data_file):
        print(f"Error: {data_file} not found!")
        return
    
    print(f"Found data file: {data_file}")
    print(f"File size: {os.path.getsize(data_file)} bytes")
    
    # Try to read with basic Python libraries
    try:
        # Try to use pandas if available
        import pandas as pd
        print("\nUsing pandas to read data...")
        df = pd.read_excel(data_file)
        
        print(f"\nData shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print("\nFirst few rows:")
        print(df.head())
        
        print("\nData types:")
        print(df.dtypes)
        
        # Check for genre column
        if 'genre' in df.columns:
            print(f"\nGenre distribution:")
            print(df['genre'].value_counts().head(10))
        else:
            print("\nNo 'genre' column found. Available columns:")
            for col in df.columns:
                print(f"  - {col}")
                
    except ImportError as e:
        print(f"\nPandas not available: {e}")
        print("Please install required dependencies:")
        print("pip install -r requirements.txt")
    except Exception as e:
        print(f"\nError reading data: {e}")

if __name__ == "__main__":
    main()
