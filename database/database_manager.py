#!/usr/bin/env python3
"""
Database Manager for Movie Genre Classification Project
Handles all database operations for projects, documents, and predictions
"""

import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import logging

class DatabaseManager:
    def __init__(self, db_path: str = "movie_genre_project.db"):
        """
        Initialize database manager
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database with schema"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Read and execute schema
                schema_path = os.path.join(os.path.dirname(__file__), 'schema.sql')
                with open(schema_path, 'r') as f:
                    schema = f.read()
                
                conn.executescript(schema)
                conn.commit()
                print(f"✅ Database initialized successfully: {self.db_path}")
                
        except Exception as e:
            print(f"❌ Error initializing database: {e}")
            raise e
    
    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    # Project Management Methods
    def create_project(self, name: str, description: str = "") -> int:
        """Create a new project"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO project (name, description) VALUES (?, ?)",
                    (name, description)
                )
                project_id = cursor.lastrowid
                conn.commit()
                print(f"✅ Project '{name}' created with ID: {project_id}")
                return project_id
        except Exception as e:
            print(f"❌ Error creating project: {e}")
            raise e
    
    def get_project(self, project_id: int) -> Optional[Dict]:
        """Get project by ID"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM project WHERE id = ?", (project_id,))
                row = cursor.fetchone()
                
                if row:
                    columns = [desc[0] for desc in cursor.description]
                    return dict(zip(columns, row))
                return None
        except Exception as e:
            print(f"❌ Error getting project: {e}")
            return None
    
    def get_all_projects(self) -> List[Dict]:
        """Get all projects with statistics"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM project_stats ORDER BY created_at DESC")
                rows = cursor.fetchall()
                
                columns = [desc[0] for desc in cursor.description]
                return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            print(f"❌ Error getting projects: {e}")
            return []
    
    def update_project(self, project_id: int, name: str = None, description: str = None):
        """Update project details"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                if name and description:
                    cursor.execute(
                        "UPDATE project SET name = ?, description = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (name, description, project_id)
                    )
                elif name:
                    cursor.execute(
                        "UPDATE project SET name = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (name, project_id)
                    )
                elif description:
                    cursor.execute(
                        "UPDATE project SET description = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (description, project_id)
                    )
                
                conn.commit()
                print(f"✅ Project {project_id} updated successfully")
        except Exception as e:
            print(f"❌ Error updating project: {e}")
            raise e
    
    def delete_project(self, project_id: int):
        """Delete project and all related data"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM project WHERE id = ?", (project_id,))
                conn.commit()
                print(f"✅ Project {project_id} deleted successfully")
        except Exception as e:
            print(f"❌ Error deleting project: {e}")
            raise e
    
    # Document Management Methods
    def add_document(self, project_id: int, title: str, text: str) -> int:
        """Add a document to a project"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                # Insert document
                cursor.execute(
                    "INSERT INTO document (project_id, title, original_text) VALUES (?, ?, ?)",
                    (project_id, title, text)
                )
                document_id = cursor.lastrowid
                
                # Split text into lines and insert
                lines = text.strip().split('\n')
                for line_no, line_text in enumerate(lines, 1):
                    if line_text.strip():  # Skip empty lines
                        cursor.execute(
                            "INSERT INTO line (document_id, line_no, text) VALUES (?, ?, ?)",
                            (document_id, line_no, line_text.strip())
                        )
                
                conn.commit()
                print(f"✅ Document '{title}' added with {len(lines)} lines")
                return document_id
        except Exception as e:
            print(f"❌ Error adding document: {e}")
            raise e
    
    def get_document(self, document_id: int) -> Optional[Dict]:
        """Get document by ID"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM document WHERE id = ?", (document_id,))
                row = cursor.fetchone()
                
                if row:
                    columns = [desc[0] for desc in cursor.description]
                    return dict(zip(columns, row))
                return None
        except Exception as e:
            print(f"❌ Error getting document: {e}")
            return None
    
    def get_document_lines(self, document_id: int) -> List[Dict]:
        """Get all lines for a document"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM line WHERE document_id = ? ORDER BY line_no",
                    (document_id,)
                )
                rows = cursor.fetchall()
                
                columns = [desc[0] for desc in cursor.description]
                return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            print(f"❌ Error getting document lines: {e}")
            return []
    
    def get_project_documents(self, project_id: int) -> List[Dict]:
        """Get all documents for a project"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM document WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,)
                )
                rows = cursor.fetchall()
                
                columns = [desc[0] for desc in cursor.description]
                return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            print(f"❌ Error getting project documents: {e}")
            return []
    
    # Run Management Methods
    def create_run(self, project_id: int, model_name: str) -> int:
        """Create a new run for a project"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                # Get total lines for the project
                cursor.execute(
                    "SELECT COUNT(*) FROM line l JOIN document d ON l.document_id = d.id WHERE d.project_id = ?",
                    (project_id,)
                )
                total_lines = cursor.fetchone()[0]
                
                cursor.execute(
                    "INSERT INTO run (project_id, model_name, total_lines) VALUES (?, ?, ?)",
                    (project_id, model_name, total_lines)
                )
                run_id = cursor.lastrowid
                conn.commit()
                
                print(f"✅ Run created for project {project_id} with model {model_name}")
                return run_id
        except Exception as e:
            print(f"❌ Error creating run: {e}")
            raise e
    
    def update_run_status(self, run_id: int, status: str, processed_lines: int = None):
        """Update run status and progress"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                if status == 'running':
                    cursor.execute(
                        "UPDATE run SET status = ?, started_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (status, run_id)
                    )
                elif status in ['completed', 'failed']:
                    cursor.execute(
                        "UPDATE run SET status = ?, finished_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (status, run_id)
                    )
                else:
                    cursor.execute(
                        "UPDATE run SET status = ? WHERE id = ?",
                        (status, run_id)
                    )
                
                if processed_lines is not None:
                    cursor.execute(
                        "UPDATE run SET processed_lines = ? WHERE id = ?",
                        (processed_lines, run_id)
                    )
                
                conn.commit()
                print(f"✅ Run {run_id} status updated to {status}")
        except Exception as e:
            print(f"❌ Error updating run status: {e}")
            raise e
    
    def get_run(self, run_id: int) -> Optional[Dict]:
        """Get run by ID"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM run WHERE id = ?", (run_id,))
                row = cursor.fetchone()
                
                if row:
                    columns = [desc[0] for desc in cursor.description]
                    return dict(zip(columns, row))
                return None
        except Exception as e:
            print(f"❌ Error getting run: {e}")
            return None
    
    def get_project_runs(self, project_id: int) -> List[Dict]:
        """Get all runs for a project"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM run WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,)
                )
                rows = cursor.fetchall()
                
                columns = [desc[0] for desc in cursor.description]
                return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            print(f"❌ Error getting project runs: {e}")
            return []
    
    # Prediction Methods
    def add_prediction(self, run_id: int, line_id: int, label: str, confidence: float):
        """Add a prediction for a line"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO prediction (run_id, line_id, label, confidence) VALUES (?, ?, ?, ?)",
                    (run_id, line_id, label, confidence)
                )
                conn.commit()
        except Exception as e:
            print(f"❌ Error adding prediction: {e}")
            raise e
    
    def get_run_predictions(self, run_id: int) -> List[Dict]:
        """Get all predictions for a run"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM prediction WHERE run_id = ? ORDER BY line_id",
                    (run_id,)
                )
                rows = cursor.fetchall()
                
                columns = [desc[0] for desc in cursor.description]
                return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            print(f"❌ Error getting run predictions: {e}")
            return []
    
    def get_prediction_summary(self, project_id: int = None, run_id: int = None) -> List[Dict]:
        """Get prediction summary with context"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                if project_id:
                    cursor.execute(
                        "SELECT * FROM prediction_summary WHERE project_id = ? ORDER BY line_no",
                        (project_id,)
                    )
                elif run_id:
                    cursor.execute(
                        "SELECT * FROM prediction_summary WHERE run_id = ? ORDER BY line_no",
                        (run_id,)
                    )
                else:
                    cursor.execute("SELECT * FROM prediction_summary ORDER BY project_name, line_no")
                
                rows = cursor.fetchall()
                if not rows:
                    return []
                    
                columns = [desc[0] for desc in cursor.description]
                return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            print(f"❌ Error getting prediction summary: {e}")
            return []
    
    # Utility Methods
    def get_genre_distribution(self, project_id: int = None, run_id: int = None) -> Dict[str, int]:
        """Get genre distribution for predictions"""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                if project_id:
                    cursor.execute(
                        "SELECT label, COUNT(*) as count FROM prediction p JOIN run r ON p.run_id = r.id WHERE r.project_id = ? GROUP BY label",
                        (project_id,)
                    )
                elif run_id:
                    cursor.execute(
                        "SELECT label, COUNT(*) as count FROM prediction WHERE run_id = ? GROUP BY label",
                        (run_id,)
                    )
                else:
                    cursor.execute("SELECT label, COUNT(*) as count FROM prediction GROUP BY label")
                
                rows = cursor.fetchall()
                return {row[0]: row[1] for row in rows}
        except Exception as e:
            print(f"❌ Error getting genre distribution: {e}")
            return {}
    
    def export_predictions_csv(self, project_id: int = None, run_id: int = None) -> str:
        """Export predictions to CSV format"""
        try:
            if not project_id and not run_id:
                print("❌ Error: Must specify either project_id or run_id")
                return ""
                
            predictions = self.get_prediction_summary(project_id, run_id)
            
            if not predictions:
                return ""
            
            csv_lines = ["Line No,Text,Genre,Confidence,Model,Run Status"]
            
            for pred in predictions:
                csv_lines.append(f"{pred['line_no']},\"{pred['line_text']}\",{pred['genre']},{pred['confidence']:.3f},{pred['model_name']},{pred['run_status']}")
            
            return "\n".join(csv_lines)
        except Exception as e:
            print(f"❌ Error exporting predictions: {e}")
            return ""
