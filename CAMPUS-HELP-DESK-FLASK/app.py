
from datetime import datetime, timezone
from pathlib import Path
import os
import re
import sqlite3

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS




BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "ticket_classifier.joblib"

DATABASE_PATH = Path(
    os.getenv("DATABASE_PATH", BASE_DIR / "data" / "tickets.db")
)

DEPARTMENTS = {
    "IT and Network Support": "IT Support",
    "Student Portal Issues": "IT Support",
    "Finance and Payment Issues": "Finance Office",
    "Hostel and Maintenance Issues": "Accommodation / Maintenance",
    "Electricity and Utilities": "Works and Utilities",
    "Health and Medical Services": "Campus Health Centre",
    "Other Complaints": "Student Affairs",
}

STATUSES = {"Pending", "In Progress", "Resolved"}

app = Flask(__name__)
CORS(app)




def get_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Classifier not found. Run python src/train_model.py first."
        )

    return joblib.load(MODEL_PATH)


model = get_model()




def db_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                student_email TEXT,
                student_id TEXT,
                subject TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                department TEXT NOT NULL,
                priority TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)




GREETINGS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "what's up",
    "whats up",
}

CLEAR_CONTEXT_TERMS = (
    "wifi", "wi-fi", "internet", "network", "portal",
    "school fees", "tuition", "payment", "refund",
    "receipt", "hostel", "electricity", "power outage",
    "generator", "socket", "light", "lights", "water leak",
    "plumbing", "sick", "ill", "fever", "headache",
    "stomach ache", "injury", "injured", "bleeding",
    "fainted", "doctor", "clinic", "medical", "nurse",
    "emergency", "course registration", "exam results",
    "timetable", "transcript",
)


def needs_clarification(description):
    text = description.lower().strip()

    if text in GREETINGS:
        return True

    words = re.findall(r"\b[\w'-]+\b", text)

    has_context = any(
        term in text for term in CLEAR_CONTEXT_TERMS
    )

    # Short messages without a recognizable complaint topic
    # should not be sent to the classifier.
    if len(words) < 3 and not has_context:
        return True

    return False




def classify_complaint(description):

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([description])[0]

        best_index = int(np.argmax(probabilities))

        category = str(model.classes_[best_index])
        confidence = float(probabilities[best_index])

    elif hasattr(model, "decision_function"):
        scores = model.decision_function([description])[0]

        # Convert decision scores into a normalized ranking score.
        # This is useful for display, but is not probability calibration.
        scores = np.asarray(scores, dtype=float)

        if scores.ndim == 0:
            scores = np.array([-float(scores), float(scores)])

        shifted_scores = scores - np.max(scores)
        exp_scores = np.exp(shifted_scores)

        normalized_scores = exp_scores / np.sum(exp_scores)

        best_index = int(np.argmax(scores))

        category = str(model.classes_[best_index])
        confidence = float(normalized_scores[best_index])

    else:
        raise RuntimeError(
            "The loaded model does not support prediction."
        )

    if category not in DEPARTMENTS:
        raise ValueError(
            f"Unknown category returned by model: {category}"
        )

    return category, confidence




def assign_priority(description, category):
    text = description.lower()

    high_terms = (
        "fire", "smoke", "sparking", "sparks",
        "electric shock", "shock", "injured", "injury",
        "bleeding", "unconscious", "difficulty breathing",
        "fainted", "emergency", "dangerous", "threat",
        "unsafe", "flooding", "gas leak", "break-in",
        "break in",
    )

    low_terms = (
        "what time", "when is", "where do i",
        "how do i", "how can i", "please share",
        "information", "open on", "join the",
    )

    if any(term in text for term in high_terms):
        return "High"

    if (
        category == "Other Complaints"
        and any(term in text for term in low_terms)
    ):
        return "Low"

    return "Medium"




def row_to_dict(row):
    item = dict(row)
    item["confidence"] = round(float(item["confidence"]), 4)

    return item




@app.get("/")
def home():
    return render_template("index.html")



@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "Campus Help Desk API",
        "model": type(model).__name__,
    })




@app.get("/api/categories")
def categories():
    return jsonify([
        {
            "category": category,
            "department": department,
        }
        for category, department in DEPARTMENTS.items()
    ])




@app.post("/predict")
@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}

    description = str(
        payload.get(
            "description",
            payload.get("complaint", "")
        )
    ).strip()

    if len(description) < 5:
        return jsonify({
            "error": (
                "Please provide a complaint description "
                "of at least 5 characters."
            )
        }), 400

    if needs_clarification(description):
        return jsonify({
            "error": (
                "Could you please provide more details "
                "about the problem you are experiencing?"
            ),
            "needs_clarification": True,
        }), 400

    try:
        category, confidence = classify_complaint(description)

        department = DEPARTMENTS[category]
        priority = assign_priority(description, category)

        return jsonify({
            "category": category,
            "department": department,
            "priority": priority,
            "confidence": round(confidence, 4),
        })

    except Exception:
        app.logger.exception("Complaint prediction failed")

        return jsonify({
            "error": "The complaint could not be classified. Please try again."
        }), 500




@app.post("/api/tickets")
def create_ticket():
    payload = request.get_json(silent=True) or {}

    student_name = str(
        payload.get("student_name", "")
    ).strip()

    subject = str(
        payload.get("subject", "")
    ).strip()

    description = str(
        payload.get("description", "")
    ).strip()

    if not student_name or not subject or len(description) < 5:
        return jsonify({
            "error": (
                "student_name, subject and a description "
                "of at least 5 characters are required."
            )
        }), 400

    if needs_clarification(description):
        return jsonify({
            "error": "Please provide more details about your complaint.",
            "needs_clarification": True,
        }), 400

    try:
        category, confidence = classify_complaint(description)

        department = DEPARTMENTS[category]
        priority = assign_priority(description, category)

        now = datetime.now(timezone.utc).isoformat()

        with db_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO tickets (
                    student_name,
                    student_email,
                    student_id,
                    subject,
                    description,
                    category,
                    department,
                    priority,
                    confidence,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending', ?, ?)
            """, (
                student_name,
                str(payload.get("student_email", "")).strip() or None,
                str(payload.get("student_id", "")).strip() or None,
                subject,
                description,
                category,
                department,
                priority,
                confidence,
                now,
                now,
            ))

            ticket_id = cursor.lastrowid

            row = conn.execute(
                "SELECT * FROM tickets WHERE id = ?",
                (ticket_id,)
            ).fetchone()

        return jsonify(row_to_dict(row)), 201

    except Exception:
        app.logger.exception("Ticket creation failed")

        return jsonify({
            "error": "The ticket could not be created. Please try again."
        }), 500




@app.get("/api/tickets")
def list_tickets():
    status = request.args.get("status")
    category = request.args.get("category")

    query = "SELECT * FROM tickets WHERE 1=1"
    params = []

    if status:
        if status not in STATUSES:
            return jsonify({
                "error": "Invalid ticket status."
            }), 400

        query += " AND status = ?"
        params.append(status)

    if category:
        if category not in DEPARTMENTS:
            return jsonify({
                "error": "Invalid complaint category."
            }), 400

        query += " AND category = ?"
        params.append(category)

    query += " ORDER BY created_at DESC"

    with db_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return jsonify([
        row_to_dict(row)
        for row in rows
    ])




@app.get("/api/tickets/<int:ticket_id>")
def get_ticket(ticket_id):
    with db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?",
            (ticket_id,)
        ).fetchone()

    if row is None:
        return jsonify({
            "error": "Ticket not found."
        }), 404

    return jsonify(row_to_dict(row))




@app.patch("/api/tickets/<int:ticket_id>/status")
def update_ticket_status(ticket_id):
    payload = request.get_json(silent=True) or {}

    status = str(
        payload.get("status", "")
    ).strip()

    if status not in STATUSES:
        return jsonify({
            "error": (
                "Status must be Pending, In Progress or Resolved."
            )
        }), 400

    now = datetime.now(timezone.utc).isoformat()

    with db_connection() as conn:
        cursor = conn.execute("""
            UPDATE tickets
            SET status = ?, updated_at = ?
            WHERE id = ?
        """, (status, now, ticket_id))

        if cursor.rowcount == 0:
            return jsonify({
                "error": "Ticket not found."
            }), 404

        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?",
            (ticket_id,)
        ).fetchone()

    return jsonify(row_to_dict(row))




@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/") or request.path == "/predict":
        return jsonify({"error": "API endpoint not found."}), 404

    return error


@app.errorhandler(500)
def internal_error(error):
    if request.path.startswith("/api/") or request.path == "/predict":
        return jsonify({"error": "An internal server error occurred."}), 500

    return error




initialize_database()


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        debug=True,
    )
