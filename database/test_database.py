#!/usr/bin/env python3
"""
Test script for the Database Manager
Verifies all database operations work correctly
"""

import os
import sys

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from database_manager import DatabaseManager

def test_database_operations():
    """Test all database operations"""
    print("🧪 Testing Database Manager...")
    print("="*50)
    
    # Initialize database manager
    db_path = "test_movie_genre_project.db"
    db = DatabaseManager(db_path)
    
    try:
        # Test 1: Create Project
        print("\n1️⃣ Testing Project Creation...")
        project_id = db.create_project("Test Movie Project", "A test project for database testing")
        print(f"✅ Project created with ID: {project_id}")
        
        # Test 2: Get Project
        print("\n2️⃣ Testing Project Retrieval...")
        project = db.get_project(project_id)
        if project:
            print(f"✅ Project retrieved: {project['name']}")
        else:
            print("❌ Failed to retrieve project")
            return False
        
        # Test 3: Add Document
        print("\n3️⃣ Testing Document Addition...")
        test_script = """INT. COFFEE SHOP - DAY

John sits at a table, reading a newspaper.

JOHN
(putting down paper)
Not bad. Just catching up on the news.

SARAH
Anything interesting?

JOHN
Same old stuff. Politics, sports, weather.
(smiling)
But seeing you makes it all better.

SARAH
(blushing)
You're such a romantic."""
        
        document_id = db.add_document(project_id, "Test Script", test_script)
        print(f"✅ Document added with ID: {document_id}")
        
        # Test 4: Get Document Lines
        print("\n4️⃣ Testing Document Lines Retrieval...")
        lines = db.get_document_lines(document_id)
        print(f"✅ Retrieved {len(lines)} lines from document")
        
        # Test 5: Create Run
        print("\n5️⃣ Testing Run Creation...")
        run_id = db.create_run(project_id, "Test Model")
        print(f"✅ Run created with ID: {run_id}")
        
        # Test 6: Update Run Status
        print("\n6️⃣ Testing Run Status Update...")
        db.update_run_status(run_id, "running", 5)
        print("✅ Run status updated to running")
        
        # Test 7: Add Predictions
        print("\n7️⃣ Testing Prediction Addition...")
        for i, line in enumerate(lines[:3]):  # Add predictions for first 3 lines
            db.add_prediction(run_id, line['id'], "romance", 0.8 + (i * 0.05))
            db.add_prediction(run_id, line['id'], "drama", 0.6 + (i * 0.05))
        
        print("✅ Added predictions for first 3 lines")
        
        # Test 8: Get Run Predictions
        print("\n8️⃣ Testing Prediction Retrieval...")
        predictions = db.get_run_predictions(run_id)
        print(f"✅ Retrieved {len(predictions)} predictions")
        
        # Test 9: Get Prediction Summary
        print("\n9️⃣ Testing Prediction Summary...")
        summary = db.get_prediction_summary(run_id=run_id)
        print(f"✅ Retrieved {len(summary)} summary records")
        
        # Test 10: Get Genre Distribution
        print("\n10️⃣ Testing Genre Distribution...")
        genre_dist = db.get_genre_distribution(run_id=run_id)
        print(f"✅ Genre distribution: {genre_dist}")
        
        # Test 11: Export CSV
        print("\n11️⃣ Testing CSV Export...")
        csv_data = db.export_predictions_csv(run_id=run_id)
        if csv_data:
            print(f"✅ CSV export successful ({len(csv_data.split(chr(10)))} lines)")
        else:
            print("❌ CSV export failed")
        
        # Test 12: Get All Projects
        print("\n12️⃣ Testing Project Retrieval...")
        all_projects = db.get_all_projects()
        print(f"✅ Retrieved {len(all_projects)} projects")
        
        # Test 13: Update Project
        print("\n13️⃣ Testing Project Update...")
        db.update_project(project_id, name="Updated Test Project")
        print("✅ Project updated successfully")
        
        # Test 14: Get Project Documents
        print("\n14️⃣ Testing Project Documents...")
        project_docs = db.get_project_documents(project_id)
        print(f"✅ Retrieved {len(project_docs)} documents for project")
        
        # Test 15: Get Project Runs
        print("\n15️⃣ Testing Project Runs...")
        project_runs = db.get_project_runs(project_id)
        print(f"✅ Retrieved {len(project_runs)} runs for project")
        
        print("\n🎉 All database tests completed successfully!")
        print("="*50)
        
        # Clean up test database
        os.remove(db_path)
        print(f"🧹 Test database cleaned up: {db_path}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        print("="*50)
        return False

if __name__ == "__main__":
    success = test_database_operations()
    if success:
        print("\n✅ Database Manager is working correctly!")
        sys.exit(0)
    else:
        print("\n❌ Database Manager has issues!")
        sys.exit(1)
