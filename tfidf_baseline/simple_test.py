#!/usr/bin/env python3
"""
Simple test for TF-IDF model
"""

from tfidf_inference import TFIDFInference

def simple_test():
    print("🧪 Simple TF-IDF Test")
    print("="*30)
    
    try:
        # Load the model
        tfidf = TFIDFInference()
        
        # Test one text
        text = "You either get shot or you shoot."
        print(f"Testing: '{text}'")
        
        # Get prediction
        result = tfidf.predict_simple(text)
        
        print(f"Result type: {type(result)}")
        print(f"Result keys: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
        
        if isinstance(result, dict):
            for key, value in result.items():
                print(f"  {key}: {value}")
        else:
            print(f"Result: {result}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    simple_test()
