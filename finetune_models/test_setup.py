#!/usr/bin/env python3
"""
Test script to verify the movie genre prediction project setup
"""

import os
import sys
import importlib

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    required_packages = [
        'pandas', 'numpy', 'torch', 'transformers', 
        'sklearn', 'matplotlib', 'seaborn', 'datasets'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\nFailed imports: {failed_imports}")
        return False
    else:
        print("\nAll packages imported successfully!")
        return True

def test_data_access():
    """Test if data files are accessible"""
    print("\nTesting data access...")
    
    data_files = [
        'data/movie_data.xlsx',
        'src/data_preprocessing.py',
        'src/model_training.py',
        'src/evaluation.py',
        'src/inference.py'
    ]
    
    missing_files = []
    
    for file_path in data_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\nMissing files: {missing_files}")
        return False
    else:
        print("\nAll required files found!")
        return True

def test_data_loading():
    """Test if we can load the movie data"""
    print("\nTesting data loading...")
    
    try:
        import pandas as pd
        df = pd.read_excel('data/movie_data.xlsx')
        print(f"✓ Data loaded successfully: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        print(f"  Sample genres: {df['Genre'].value_counts().head(3).to_dict()}")
        return True
    except Exception as e:
        print(f"✗ Failed to load data: {e}")
        return False

def test_script_imports():
    """Test if our custom scripts can be imported"""
    print("\nTesting script imports...")
    
    scripts = [
        'src.data_preprocessing',
        'src.model_training', 
        'src.evaluation',
        'src.inference'
    ]
    
    failed_scripts = []
    
    for script in scripts:
        try:
            importlib.import_module(script)
            print(f"✓ {script}")
        except Exception as e:
            print(f"✗ {script}: {e}")
            failed_scripts.append(script)
    
    if failed_scripts:
        print(f"\nFailed script imports: {failed_scripts}")
        return False
    else:
        print("\nAll scripts imported successfully!")
        return True

def main():
    """Run all tests"""
    print("MOVIE GENRE PREDICTION PROJECT - SETUP TEST")
    print("=" * 60)
    
    tests = [
        ("Package Imports", test_imports),
        ("Data Access", test_data_access),
        ("Data Loading", test_data_loading),
        ("Script Imports", test_script_imports)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * 40)
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ Test failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name:<20} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your setup is ready for training.")
        print("\nNext steps:")
        print("1. Run: python src/data_preprocessing.py")
        print("2. Run: python src/model_training.py")
        print("3. Run: python src/evaluation.py")
        print("4. Run: python src/inference.py --interactive")
    else:
        print(f"\n❌ {total - passed} test(s) failed. Please check the issues above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
