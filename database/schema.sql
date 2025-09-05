-- Movie Genre Classification Project Database Schema
-- SQLite database for managing projects, documents, and predictions

-- Projects table
CREATE TABLE IF NOT EXISTS project (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Documents table
CREATE TABLE IF NOT EXISTS document (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    original_text TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id) REFERENCES project(id) ON DELETE CASCADE
);

-- Lines table (individual lines from documents)
CREATE TABLE IF NOT EXISTS line (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    line_no INTEGER NOT NULL,
    text TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES document(id) ON DELETE CASCADE
);

-- Runs table (model execution sessions)
CREATE TABLE IF NOT EXISTS run (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    status TEXT DEFAULT 'pending', -- pending, running, completed, failed
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    total_lines INTEGER DEFAULT 0,
    processed_lines INTEGER DEFAULT 0,
    FOREIGN KEY (project_id) REFERENCES project(id) ON DELETE CASCADE
);

-- Predictions table (genre predictions for each line)
CREATE TABLE IF NOT EXISTS prediction (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    line_id INTEGER NOT NULL,
    label TEXT NOT NULL, -- genre label
    confidence REAL NOT NULL, -- confidence score (0.0 to 1.0)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES run(id) ON DELETE CASCADE,
    FOREIGN KEY (line_id) REFERENCES line(id) ON DELETE CASCADE
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_document_project_id ON document(project_id);
CREATE INDEX IF NOT EXISTS idx_line_document_id ON line(document_id);
CREATE INDEX IF NOT EXISTS idx_run_project_id ON run(project_id);
CREATE INDEX IF NOT EXISTS idx_prediction_run_id ON prediction(run_id);
CREATE INDEX IF NOT EXISTS idx_prediction_line_id ON prediction(line_id);
CREATE INDEX IF NOT EXISTS idx_prediction_label ON prediction(label);

-- Create a view for easy access to predictions with context
CREATE VIEW IF NOT EXISTS prediction_summary AS
SELECT 
    pred.id,
    pr.name as project_name,
    pr.id as project_id,
    d.title as document_title,
    l.line_no,
    l.text as line_text,
    r.model_name,
    r.id as run_id,
    pred.label as genre,
    pred.confidence,
    r.status as run_status,
    r.created_at as run_created,
    pred.created_at as prediction_created
FROM prediction pred
JOIN run r ON pred.run_id = r.id
JOIN line l ON pred.line_id = l.id
JOIN document d ON l.document_id = d.id
JOIN project pr ON d.project_id = pr.id;

-- Create a view for project statistics
CREATE VIEW IF NOT EXISTS project_stats AS
SELECT 
    p.id,
    p.name,
    p.created_at,
    COUNT(DISTINCT d.id) as document_count,
    COUNT(DISTINCT l.id) as total_lines,
    COUNT(DISTINCT r.id) as run_count,
    COUNT(DISTINCT pred.id) as prediction_count
FROM project p
LEFT JOIN document d ON p.id = d.project_id
LEFT JOIN line l ON d.id = l.document_id
LEFT JOIN run r ON p.id = r.project_id
LEFT JOIN prediction pred ON r.id = pred.run_id
GROUP BY p.id, p.name, p.created_at;
