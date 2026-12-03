"""
DermaVision AI - Main Flask Application
-----------------------------------------------
Full backend for the skin disease detection website.

IMPORTANT MEDICAL DISCLAIMER
This application is an educational/demo AI tool. It is NOT a certified
medical device and must NEVER be used as a substitute for a real
dermatologist / doctor. All predictions must be shown with this
disclaimer to end users. Do not remove it.
"""

import os
import io
import json
import uuid
import sqlite3
import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, jsonify, send_file, flash
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from models.model import SkinDiseaseModel
from utils.pdf_report import generate_pdf_report
from utils.chatbot import ask_gemini
from utils.locator import get_nearby_hospitals, get_nearby_pharmacies

# ---------------------------------------------------------------------------
# App config
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
DB_PATH = os.path.join(BASE_DIR, "dermavision.db")
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the AI model once at startup (falls back to demo mode if no
# trained weights are found yet - see models/train_model.py)
skin_model = SkinDiseaseModel()

# ---------------------------------------------------------------------------
# Database helpers (SQLite - swap for Postgres/MySQL in production)
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password_hash TEXT NOT NULL,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            image_path TEXT,
            disease TEXT,
            confidence REAL,
            description TEXT,
            recommended_care TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            medicine_name TEXT,
            pharmacy_name TEXT,
            quantity INTEGER,
            status TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            hospital_name TEXT,
            doctor_name TEXT,
            preferred_date TEXT,
            status TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        """
    )
    conn.commit()
    conn.close()


init_db()

# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        return f(*args, **kwargs)
    return wrapper


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ---------------------------------------------------------------------------
# Public pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", user=session.get("user_name"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        phone = request.form.get("phone", "").strip()
        password = request.form["password"]

        conn = get_db()
        existing = conn.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        if existing:
            flash("An account with this email already exists.", "error")
            conn.close()
            return redirect(url_for("register"))

        conn.execute(
            "INSERT INTO users (name, email, phone, password_hash, created_at) VALUES (?,?,?,?,?)",
            (name, email, phone, generate_password_hash(password), datetime.datetime.utcnow().isoformat()),
        )
        conn.commit()
        conn.close()
        flash("Account created. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ---------------------------------------------------------------------------
# Dashboard / detection
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session.get("user_name"))


@app.route("/api/detect", methods=["POST"])
@login_required
def api_detect():
    """
    Accepts either:
      - multipart/form-data file upload (key 'image'), OR
      - a base64 data-URL captured from the webcam (JSON key 'image_base64')
    Runs the model and stores the result in history.
    """
    filename = None

    if "image" in request.files and request.files["image"].filename:
        file = request.files["image"]
        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file type"}), 400
        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

    elif request.is_json and request.json.get("image_base64"):
        import base64
        b64 = request.json["image_base64"].split(",")[-1]
        filename = f"{uuid.uuid4().hex}_capture.png"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        with open(filepath, "wb") as f:
            f.write(base64.b64decode(b64))
    else:
        return jsonify({"error": "No image provided"}), 400

    result = skin_model.predict(filepath)

    conn = get_db()
    conn.execute(
        """INSERT INTO history
           (user_id, image_path, disease, confidence, description, recommended_care, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (
            session["user_id"],
            f"static/uploads/{filename}",
            result["disease"],
            result["confidence"],
            result["description"],
            json.dumps(result["recommended_care"]),
            datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    history_id = conn.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]
    conn.close()

    result["history_id"] = history_id
    result["image_url"] = f"/static/uploads/{filename}"
    result["disclaimer"] = (
        "This AI result is for informational/educational purposes only and is "
        "NOT a medical diagnosis. Please consult a licensed dermatologist for "
        "confirmation and treatment."
    )
    return jsonify(result)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@app.route("/history")
@login_required
def history():
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM history WHERE user_id=? ORDER BY created_at DESC",
        (session["user_id"],),
    ).fetchall()
    conn.close()
    return render_template("history.html", records=rows)


@app.route("/report/<int:history_id>")
@login_required
def download_report(history_id):
    conn = get_db()
    record = conn.execute(
        "SELECT * FROM history WHERE id=? AND user_id=?",
        (history_id, session["user_id"]),
    ).fetchone()
    user = conn.execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()
    conn.close()

    if not record:
        return "Report not found", 404

    pdf_buffer = generate_pdf_report(dict(record), dict(user))
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"DermaVisionAI_Report_{history_id}.pdf",
        mimetype="application/pdf",
    )


# ---------------------------------------------------------------------------
# Order medicine (near-location) - demo pharmacy data / pluggable to real API
# ---------------------------------------------------------------------------
@app.route("/order-medicine")
@login_required
def order_medicine_page():
    return render_template("order_medicine.html")


@app.route("/api/pharmacies")
@login_required
def api_pharmacies():
    lat = request.args.get("lat", type=float)
    lng = request.args.get("lng", type=float)
    medicine = request.args.get("medicine", "")
    results = get_nearby_pharmacies(lat, lng, medicine)
    return jsonify(results)


@app.route("/api/order", methods=["POST"])
@login_required
def api_place_order():
    data = request.json
    conn = get_db()
    conn.execute(
        """INSERT INTO orders (user_id, medicine_name, pharmacy_name, quantity, status, created_at)
           VALUES (?,?,?,?,?,?)""",
        (
            session["user_id"],
            data.get("medicine_name"),
            data.get("pharmacy_name"),
            data.get("quantity", 1),
            "Placed",
            datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    order_id = conn.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]
    conn.close()
    return jsonify({"status": "success", "order_id": order_id})


# ---------------------------------------------------------------------------
# Contact dermatologist / nearby hospitals + pre-booking
# ---------------------------------------------------------------------------
@app.route("/contact-hospital")
@login_required
def contact_hospital_page():
    return render_template("contact_hospital.html")


@app.route("/api/hospitals")
@login_required
def api_hospitals():
    lat = request.args.get("lat", type=float)
    lng = request.args.get("lng", type=float)
    results = get_nearby_hospitals(lat, lng)
    return jsonify(results)


@app.route("/api/book", methods=["POST"])
@login_required
def api_book_appointment():
    data = request.json
    conn = get_db()
    conn.execute(
        """INSERT INTO bookings (user_id, hospital_name, doctor_name, preferred_date, status, created_at)
           VALUES (?,?,?,?,?,?)""",
        (
            session["user_id"],
            data.get("hospital_name"),
            data.get("doctor_name"),
            data.get("preferred_date"),
            "Pending Confirmation",
            datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    booking_id = conn.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]
    conn.close()
    return jsonify({"status": "success", "booking_id": booking_id})


# ---------------------------------------------------------------------------
# Chatbot (Gemini API)
# ---------------------------------------------------------------------------
@app.route("/api/chatbot", methods=["POST"])
def api_chatbot():
    """Secure server-side proxy for the Gemini generative chatbot."""
    data = request.get_json(silent=True) or {}
    user_message = str(data.get("message", "")).strip()
    history_ctx = data.get("history", [])
    page_context = data.get("context", "")

    if not user_message:
        return jsonify({"reply": "Please type a message first.", "ok": False}), 400
    if len(user_message) > 4000:
        return jsonify({"reply": "Please keep your message under 4000 characters.", "ok": False}), 400
    if not isinstance(history_ctx, list):
        history_ctx = []

    reply = ask_gemini(user_message, history_ctx, page_context)
    return jsonify({"reply": reply, "ok": True})


@app.route("/api/chatbot/status")
def chatbot_status():
    """Returns configuration status only; never exposes the API key."""
    from utils.chatbot import GEMINI_API_KEY, GEMINI_MODEL
    configured = bool(
        GEMINI_API_KEY and
        GEMINI_API_KEY.lower() not in {
            "your-gemini-api-key-here", "your_key_here", "your-key-here"
        }
    )
    return jsonify({"configured": configured, "model": GEMINI_MODEL})


# ---------------------------------------------------------------------------
@app.route("/contact")
def contact():
    return render_template("contact.html")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
