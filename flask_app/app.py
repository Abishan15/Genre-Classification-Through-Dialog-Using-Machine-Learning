#!/usr/bin/env python3
"""
Enhanced Flask Web Application for Movie Genre Classification Project Management
Implements all user stories with database integration
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
import json
import os
import sys
import time
import threading
from datetime import datetime
import io

# Add parent directories to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, 'tfidf_baseline'))
sys.path.append(os.path.join(parent_dir, 'zero_shot_openai'))

# Import database manager
sys.path.append(os.path.join(parent_dir, 'database'))
from database_manager import DatabaseManager

# Import our models
EXTERNALLLM_AVAILABLE = False
TFIDF_AVAILABLE = False
TRANSFORMER_AVAILABLE = False

try:
    from openai_zero_shot import OpenAIZeroShotClassifier as ExternalLLMZeroShotClassifier
    EXTERNALLLM_AVAILABLE = True
    print("✅ ExternalLLM module imported successfully")
except ImportError as e:
    print(f"❌ ExternalLLM import failed: {e}")

try:
    from tfidf_inference import TFIDFInference
    TFIDF_AVAILABLE = True
    print("✅ TF-IDF module imported successfully")
except ImportError as e:
    print(f"❌ TF-IDF import failed: {e}")

try:
    from transformer_inference import TransformerInference
    TRANSFORMER_AVAILABLE = True
    print("✅ Transformer module imported successfully")
except ImportError as e:
    print(f"❌ Transformer import failed: {e}")

app = Flask(__name__)

# Initialize database manager
db_manager = DatabaseManager()

# Global variables for models
models = {}

def load_models():
    """Load all available models"""
    global models
    
    print("\n🔧 Loading AI Models...")
    print("="*50)
    
    # ExternalLLM Zero-Shot Model
    if EXTERNALLLM_AVAILABLE:
        try:
            # api_key removed for security
            # models['ExternalLLM Zero-Shot'] = ExternalLLMZeroShotClassifier(api_key, model="gpt-4o-mini")
            print("[INFO] ExternalLLMZeroShotClassifier instantiation skipped: API key removed.")
        except Exception as e:
            print(f"❌ Failed to load ExternalLLM model: {e}")
    
    # TF-IDF Model
    if TFIDF_AVAILABLE:
        try:
            tfidf_model_path = os.path.join(parent_dir, 'tfidf_baseline', 'tfidf_best_model.pkl')
            tfidf_vectorizer_path = os.path.join(parent_dir, 'tfidf_baseline', 'tfidf_vectorizer.pkl')
            
            if os.path.exists(tfidf_model_path) and os.path.exists(tfidf_vectorizer_path):
                models['TF-IDF'] = TFIDFInference()
                print("✅ TF-IDF model loaded successfully")
            else:
                print(f"❌ TF-IDF model files not found")
        except Exception as e:
            print(f"❌ Failed to load TF-IDF model: {e}")
    
    # Transformer Model
    if TRANSFORMER_AVAILABLE:
        try:
            models['Transformer'] = TransformerInference()
            print("✅ Transformer model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load Transformer model: {e}")
    
    print(f"\n📊 Model Loading Summary:")
    print(f"   ExternalLLM Zero-Shot: {'✅' if 'ExternalLLM Zero-Shot' in models else '❌'}")
    print(f"   TF-IDF: {'✅' if 'TF-IDF' in models else '❌'}")
    print(f"   Transformer: {'✅' if 'Transformer' in models else '❌'}")
    print(f"\n🔧 Total models loaded: {len(models)}")
    
    if not models:
        print("⚠️  WARNING: No models loaded! The web interface may not work properly.")
    else:
        print(f"🎯 Available models: {list(models.keys())}")
    
    print("="*50)

# Load models when app starts
with app.app_context():
    load_models()

# Routes
@app.route('/')
def index():
    """Main page - Project list"""
    projects = db_manager.get_all_projects()
    return render_template('index.html', projects=projects)

@app.route('/project/new', methods=['GET', 'POST'])
def new_project():
    """Create new project"""
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        description = request.form.get('description', '').strip()
        
        if name:
            project_id = db_manager.create_project(name, description)
            return redirect(url_for('project_detail', project_id=project_id))
        
        return render_template('new_project.html', error="Project name is required")
    
    return render_template('new_project.html')

@app.route('/project/<int:project_id>')
def project_detail(project_id):
    """Project detail page"""
    project = db_manager.get_project(project_id)
    if not project:
        return redirect(url_for('index'))
    
    documents = db_manager.get_project_documents(project_id)
    runs = db_manager.get_project_runs(project_id)
    
    return render_template('project_detail.html', 
                         project=project, 
                         documents=documents, 
                         runs=runs)

@app.route('/project/<int:project_id>/upload', methods=['GET', 'POST'])
def upload_document(project_id):
    """Upload document to project"""
    project = db_manager.get_project(project_id)
    if not project:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        text = request.form.get('text', '').strip()
        
        if title and text:
            document_id = db_manager.add_document(project_id, title, text)
            return redirect(url_for('project_detail', project_id=project_id))
        
        return render_template('upload_document.html', 
                             project=project, 
                             error="Title and text are required")
    
    return render_template('upload_document.html', project=project)

@app.route('/project/<int:project_id>/run', methods=['GET', 'POST'])
def start_run(project_id):
    """Start a new run for a project"""
    project = db_manager.get_project(project_id)
    if not project:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        model_name = request.form.get('model_name', '').strip()
        
        if model_name and model_name in models:
            # Create run in database
            run_id = db_manager.create_run(project_id, model_name)
            
            # Start processing in background
            threading.Thread(target=process_run, args=(run_id, project_id, model_name)).start()
            
            return redirect(url_for('run_detail', run_id=run_id))
        
        return render_template('start_run.html', 
                             project=project, 
                             models=list(models.keys()),
                             error="Please select a valid model")
    
    print(f"🔍 Debug: Available models: {list(models.keys())}")
    print(f"🔍 Debug: Models dict: {models}")
    
    return render_template('start_run.html', 
                         project=project, 
                         models=list(models.keys()))

def process_run(run_id, project_id, model_name):
    """Process a run in the background"""
    try:
        # Update run status to running
        db_manager.update_run_status(run_id, 'running')
        
        # Get project documents and lines
        documents = db_manager.get_project_documents(project_id)
        total_processed = 0
        
        for document in documents:
            lines = db_manager.get_document_lines(document['id'])
            
            for line in lines:
                # Get prediction from model
                if model_name == 'ExternalLLM Zero-Shot':
                    prediction = models[model_name].classify_dialogue(line['text'])
                    if prediction:
                        # For ExternalLLM, we get a list of genres, so we'll store the first one
                        label = prediction[0] if prediction else 'unknown'
                        confidence = 0.8  # Default confidence for ExternalLLM
                        db_manager.add_prediction(run_id, line['id'], label, confidence)
                
                elif model_name == 'TF-IDF':
                    result = models[model_name].predict_simple(line['text'])
                    for genre, pred in result.items():
                        if genre != '_threshold_used' and genre != '_max_probability' and pred['predicted']:
                            db_manager.add_prediction(run_id, line['id'], genre, pred['probability'])
                
                elif model_name == 'Transformer':
                    result = models[model_name].predict(line['text'])
                    if 'predicted_genres' in result and result['predicted_genres']:
                        for genre in result['predicted_genres']:
                            # Get confidence for this genre
                            confidence = result['probabilities'].get(genre, 0.5)
                            db_manager.add_prediction(run_id, line['id'], genre, confidence)
                
                total_processed += 1
                
                # Update progress every 10 lines
                if total_processed % 10 == 0:
                    db_manager.update_run_status(run_id, 'running', total_processed)
        
        # Mark run as completed
        db_manager.update_run_status(run_id, 'completed', total_processed)
        print(f"✅ Run {run_id} completed successfully")
        
    except Exception as e:
        print(f"❌ Error in run {run_id}: {e}")
        db_manager.update_run_status(run_id, 'failed')

@app.route('/run/<int:run_id>')
def run_detail(run_id):
    """Run detail page with predictions"""
    run = db_manager.get_run(run_id)
    if not run:
        return redirect(url_for('index'))
    
    project = db_manager.get_project(run['project_id'])
    predictions = db_manager.get_prediction_summary(run_id=run_id)
    
    return render_template('run_detail.html', 
                         run=run, 
                         project=project, 
                         predictions=predictions)

@app.route('/api/projects')
def api_projects():
    """API endpoint to get all projects"""
    projects = db_manager.get_all_projects()
    return jsonify(projects)

@app.route('/api/project/<int:project_id>/stats')
def api_project_stats(project_id):
    """API endpoint to get project statistics"""
    project = db_manager.get_project(project_id)
    if not project:
        return jsonify({'error': 'Project not found'}), 404
    
    genre_dist = db_manager.get_genre_distribution(project_id)
    return jsonify({
        'project': project,
        'genre_distribution': genre_dist
    })

@app.route('/api/run/<int:run_id>/predictions')
def api_run_predictions(run_id):
    """API endpoint to get run predictions"""
    run = db_manager.get_run(run_id)
    if not run:
        return jsonify({'error': 'Run not found'}), 404
    
    predictions = db_manager.get_prediction_summary(run_id=run_id)
    return jsonify(predictions)

@app.route('/api/reload-models')
def api_reload_models():
    """API endpoint to reload models"""
    global models
    load_models()
    return jsonify({
        'status': 'success',
        'models_loaded': list(models.keys()),
        'total_models': len(models)
    })

@app.route('/export/<int:project_id>')
def export_project(project_id):
    """Export project predictions to CSV"""
    project = db_manager.get_project(project_id)
    if not project:
        return redirect(url_for('index'))
    
    csv_data = db_manager.export_predictions_csv(project_id)
    
    if not csv_data:
        return redirect(url_for('project_detail', project_id=project_id))
    
    # Create file-like object
    output = io.StringIO()
    output.write(csv_data)
    output.seek(0)
    
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f"{project['name']}_predictions.csv"
    )

@app.route('/export/run/<int:run_id>')
def export_run(run_id):
    """Export run predictions to CSV"""
    run = db_manager.get_run(run_id)
    if not run:
        return redirect(url_for('index'))
    
    csv_data = db_manager.export_predictions_csv(run_id=run_id)
    
    if not csv_data:
        return redirect(url_for('run_detail', run_id=run_id))
    
    # Create file-like object
    output = io.StringIO()
    output.write(csv_data)
    output.seek(0)
    
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f"run_{run_id}_predictions.csv"
    )

if __name__ == '__main__':
    print("🚀 Starting Enhanced Movie Genre Classification Project Manager")
    print("="*70)
    
    # Load models
    load_models()
    
    if not models:
        print("❌ No models loaded. Please check your setup.")
        sys.exit(1)
    
    print(f"\n🌐 Starting enhanced web server...")
    print(f"📱 Open your browser and go to: http://localhost:5000")
    print(f"🔧 Available models: {list(models.keys())}")
    print("="*70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
