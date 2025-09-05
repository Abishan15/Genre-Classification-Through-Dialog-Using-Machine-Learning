#!/usr/bin/env python3
"""
Startup script for the Enhanced Movie Genre Classification Project Manager
"""

import os
import sys

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

def main():
    print("🚀 Starting Enhanced Movie Genre Classification Project Manager")
    print("="*70)
    
    # Check if database directory exists
    database_dir = os.path.join(parent_dir, 'database')
    if not os.path.exists(database_dir):
        print("❌ Database directory not found. Please ensure the project structure is correct.")
        sys.exit(1)
    
    # Check if database schema exists
    schema_file = os.path.join(database_dir, 'schema.sql')
    if not os.path.exists(schema_file):
        print("❌ Database schema file not found. Please ensure the project structure is correct.")
        sys.exit(1)
    
    print("✅ Project structure verified")
    print("✅ Database schema found")
    print("✅ Ready to start enhanced web server")
    print("="*70)
    
    try:
        # Import and run the enhanced app
        from app import app
        
        print(f"\n🌐 Starting enhanced web server...")
        print(f"📱 Open your browser and go to: http://localhost:5000")
        print(f"🔧 Database will be automatically initialized")
        print("="*70)
        
        app.run(debug=True, host='0.0.0.0', port=5000)
        
    except ImportError as e:
        print(f"❌ Failed to import enhanced app: {e}")
        print("Please ensure all dependencies are installed:")
        print("pip install -r enhanced_requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
