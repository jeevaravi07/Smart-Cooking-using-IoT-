import os
import re
import json
import sqlite3
import logging

from datetime import datetime, timedelta
from collections import deque
from functools import wraps

import requests
import joblib
import numpy as np
import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    session,
    flash
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ============================================================
# FLASK CONFIGURATION
# ============================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "smart-cooking-development-secret-change-before-deployment"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("RENDER") == "true"
    or os.environ.get("COOKIE_SECURE", "0") == "1"
)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.environ.get(
    "DATABASE_PATH",
    os.path.join(BASE_DIR, "smart_cooking.db")
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)


# ============================================================
# SENSOR AND POWER API
# ============================================================

SENSOR_API = (
    "https://aislyntech.com/Api/smart-cooking/get-sensor-data.php"
)

POWER_API = (
    "https://aislyntech.com/Api/smart-cooking/manual_power_api_set.php"
)

API_TIMEOUT = 15


# ============================================================
# MACHINE LEARNING MODEL PATHS
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)

FEATURE_COLUMNS_PATH = os.path.join(
    MODEL_DIR,
    "feature_columns.pkl"
)

MODEL_NAME_PATH = os.path.join(
    MODEL_DIR,
    "best_model_name.txt"
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ============================================================
# GLOBAL MODEL VARIABLES
# ============================================================

model = None
scaler = None
feature_columns = None
model_name = ""


DEFAULT_FEATURES = [
    "room_temperature_c",
    "temperature_lag_1",
    "temperature_lag_2",
    "temperature_lag_3",
    "temperature_avg_5",
    "temperature_avg_10",
    "temperature_std_5",
    "hour",
    "minute",
    "day_of_week"
]


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db_connection():

    db_dir = os.path.dirname(os.path.abspath(DATABASE_PATH))
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database():

    with get_db_connection() as connection:

        # USER TABLE
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                email TEXT NOT NULL UNIQUE,

                username TEXT NOT NULL UNIQUE,

                password_hash TEXT NOT NULL,

                created_at TEXT NOT NULL

            )
        """)

        # HISTORY TABLE
        connection.execute("""
            CREATE TABLE IF NOT EXISTS history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                timestamp TEXT NOT NULL,

                voltage REAL,

                current REAL,

                power REAL,

                temperature REAL,

                fire TEXT,

                cooling TEXT,

                prediction TEXT,

                user_id INTEGER

            )
        """)

        # MIGRATE EXISTING DATABASE
        columns = [
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(history)"
            ).fetchall()
        ]

        if "user_id" not in columns:

            connection.execute("""
                ALTER TABLE history
                ADD COLUMN user_id INTEGER
            """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_history_user_id
            ON history(user_id)
        """)

    logger.info("Database initialized successfully at %s", DATABASE_PATH)


# ============================================================
# LOGIN REQUIRED DECORATOR
# ============================================================

def login_required(function):

    @wraps(function)
    def decorated_function(*args, **kwargs):

        if not session.get("user_id"):

            if request.path.startswith("/api/"):

                return jsonify({
                    "success": False,
                    "message": "Please login to access this feature."
                }), 401

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return decorated_function


# ============================================================
# PASS USERNAME TO HTML TEMPLATES
# ============================================================

@app.context_processor
def inject_user():

    return {
        "logged_in_username": session.get("username")
    }


# ============================================================
# LOAD MACHINE LEARNING MODEL
# ============================================================

def load_ml_model():

    global model
    global scaler
    global feature_columns
    global model_name

    try:

        if not os.path.exists(MODEL_PATH):

            logger.warning(
                "Model not found: %s",
                MODEL_PATH
            )

            return False

        model = joblib.load(MODEL_PATH)

        if os.path.exists(SCALER_PATH):

            scaler = joblib.load(SCALER_PATH)

        else:

            scaler = None

        if os.path.exists(FEATURE_COLUMNS_PATH):

            feature_columns = joblib.load(
                FEATURE_COLUMNS_PATH
            )

        else:

            feature_columns = DEFAULT_FEATURES

        if os.path.exists(MODEL_NAME_PATH):

            with open(
                MODEL_NAME_PATH,
                "r",
                encoding="utf-8"
            ) as file:

                model_name = file.read().strip()

        else:

            model_name = model.__class__.__name__

        logger.info("ML model loaded successfully.")
        logger.info("Model name: %s", model_name)

        return True

    except Exception:

        logger.exception("Model loading failed.")

        model = None
        scaler = None
        feature_columns = None

        return False


# ============================================================
# REGISTRATION PAGE
# ============================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if session.get("user_id"):

        return redirect(url_for("index"))

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        # VALIDATION

        if not email or not username or not password or not confirm_password:

            flash(
                "Please fill in all fields.",
                "error"
            )

        elif not re.match(
            r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
            email
        ):

            flash(
                "Please enter a valid email address.",
                "error"
            )

        elif len(username) < 3 or len(username) > 30:

            flash(
                "Username must contain 3 to 30 characters.",
                "error"
            )

        elif not re.match(
            r"^[A-Za-z0-9_.-]+$",
            username
        ):

            flash(
                "Username can contain letters, numbers, dot, underscore and hyphen.",
                "error"
            )

        elif len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "error"
            )

        elif password != confirm_password:

            flash(
                "Passwords do not match.",
                "error"
            )

        else:

            try:

                hashed_password = generate_password_hash(
                    password
                )

                with get_db_connection() as connection:

                    connection.execute("""
                        INSERT INTO users (
                            email,
                            username,
                            password_hash,
                            created_at
                        )
                        VALUES (?, ?, ?, ?)
                    """, (

                        email,
                        username,
                        hashed_password,
                        datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                    ))

                flash(
                    "Registration successful. Please login.",
                    "success"
                )

                return redirect(url_for("login"))

            except sqlite3.IntegrityError:

                flash(
                    "Email or username already exists.",
                    "error"
                )

            except Exception:

                logger.exception("Registration failed.")

                flash(
                    "Registration failed. Please try again.",
                    "error"
                )

    return render_template("register.html")


# ============================================================
# LOGIN PAGE
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if session.get("user_id"):

        return redirect(url_for("index"))

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        if not username or not password:

            flash(
                "Please enter username and password.",
                "error"
            )

            return render_template("login.html")

        try:

            with get_db_connection() as connection:

                user = connection.execute("""
                    SELECT *
                    FROM users
                    WHERE lower(username) = lower(?)
                """, (username,)).fetchone()

            if user and check_password_hash(
                user["password_hash"],
                password
            ):

                session.clear()

                session["user_id"] = user["id"]

                session["username"] = user["username"]

                session.permanent = True

                return redirect(url_for("index"))

            else:

                flash(
                    "Invalid username or password.",
                    "error"
                )

        except Exception:

            logger.exception("Login failed.")

            flash(
                "Unable to login. Please try again.",
                "error"
            )

    return render_template("login.html")


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout", methods=["POST"])
@login_required
def logout():

    session.clear()

    flash(
        "You have been logged out successfully.",
        "success"
    )

    return redirect(url_for("login"))


# ============================================================
# INDEX PAGE - PROJECT DETAILS
# ============================================================

@app.route("/")
@login_required
def index():

    return render_template("index.html")


# ============================================================
# PREDICTION PAGE
# ============================================================

@app.route("/prediction")
@login_required
def prediction():

    return render_template("prediction.html")


# ============================================================
# HISTORY PAGE
# ============================================================

@app.route("/history")
@login_required
def history():

    with get_db_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 500
        """, (
            session["user_id"],
        )).fetchall()

    history_records = []

    for row in rows:

        item = dict(row)

        try:

            if item.get("prediction"):

                item["prediction_data"] = json.loads(
                    item["prediction"]
                )

            else:

                item["prediction_data"] = None

        except (ValueError, TypeError):

            item["prediction_data"] = None

        history_records.append(item)

    return render_template(
        "history.html",
        rows=history_records
    )


# ============================================================
# FETCH SENSOR API DATA
# ============================================================

def fetch_sensor_data():

    try:

        response = requests.get(
            SENSOR_API,
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        if not isinstance(result, dict):

            raise ValueError(
                "Invalid sensor API response."
            )

        data = result.get("data", result)

        if not isinstance(data, dict):

            raise ValueError(
                "Sensor data is missing."
            )

        sensor = {

            "voltage": float(data["voltage"]),

            "current": float(data["current"]),

            "power": float(data["power"]),

            "temperature": float(data["temperature"]),

            "fire": str(
                data.get("fire", "unknown")
            ),

            "cooling": str(
                data.get("cooling", "unknown")
            )

        }

        return sensor

    except Exception as error:

        logger.exception("Sensor API error.")

        raise RuntimeError(
            f"Unable to fetch sensor data: {error}"
        )


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(sensor, prediction_data=None):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    prediction_json = None

    if prediction_data is not None:

        prediction_json = json.dumps(
            prediction_data
        )

    with get_db_connection() as connection:

        connection.execute("""
            INSERT INTO history (
                timestamp,
                voltage,
                current,
                power,
                temperature,
                fire,
                cooling,
                prediction,
                user_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (

            timestamp,

            sensor["voltage"],

            sensor["current"],

            sensor["power"],

            sensor["temperature"],

            sensor["fire"],

            sensor["cooling"],

            prediction_json,

            session["user_id"]

        ))


# ============================================================
# GET RECENT TEMPERATURE VALUES
# ============================================================

def get_recent_temperatures(
    current_temperature,
    limit=10
):

    with get_db_connection() as connection:

        rows = connection.execute("""
            SELECT temperature
            FROM history
            WHERE user_id = ?
            AND temperature IS NOT NULL
            ORDER BY id DESC
            LIMIT ?
        """, (

            session["user_id"],
            limit

        )).fetchall()

    temperatures = [

        float(row["temperature"])

        for row in reversed(rows)

    ]

    if (
        not temperatures
        or not np.isclose(
            temperatures[-1],
            current_temperature
        )
    ):

        temperatures.append(
            float(current_temperature)
        )

    return temperatures[-limit:]


# ============================================================
# CREATE ML FEATURES
# ============================================================

def create_features(
    temperatures,
    prediction_time
):

    values = list(temperatures)

    current_temp = values[-1]

    def lag_value(lag):

        if len(values) >= lag:

            return values[-lag]

        return current_temp

    last_5 = values[-5:]

    last_10 = values[-10:]

    features = {

        "room_temperature_c": current_temp,

        "temperature_lag_1": lag_value(1),

        "temperature_lag_2": lag_value(2),

        "temperature_lag_3": lag_value(3),

        "temperature_avg_5": float(
            np.mean(last_5)
        ),

        "temperature_avg_10": float(
            np.mean(last_10)
        ),

        "temperature_std_5": (
            float(np.std(last_5, ddof=1))
            if len(last_5) > 1
            else 0.0
        ),

        "hour": prediction_time.hour,

        "minute": prediction_time.minute,

        "day_of_week": prediction_time.weekday()

    }

    return features


# ============================================================
# PREDICT TEMPERATURE
# ============================================================

def predict_temperature(
    temperatures,
    prediction_time
):

    if model is None:

        raise RuntimeError(
            "ML model is not loaded. Check models folder."
        )

    if feature_columns is None:

        raise RuntimeError(
            "Model feature columns are not available."
        )

    features = create_features(
        temperatures,
        prediction_time
    )

    input_data = pd.DataFrame(

        [[features[column] for column in feature_columns]],

        columns=feature_columns

    )

    model_input = input_data

    # Apply scaling only for Linear Regression,
    # matching the described training configuration.

    if (
        scaler is not None
        and "linear" in str(model_name).lower()
    ):

        model_input = scaler.transform(
            input_data
        )

    prediction = model.predict(
        model_input
    )

    predicted_temperature = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    if not np.isfinite(predicted_temperature):

        raise ValueError(
            "Model returned an invalid temperature."
        )

    return predicted_temperature


# ============================================================
# GENERATE ONE-HOUR TEMPERATURE FORECAST
# ============================================================

def predict_next_hour(current_temperature):

    temperatures = get_recent_temperatures(
        current_temperature,
        limit=10
    )

    temperatures = deque(
        temperatures,
        maxlen=10
    )

    forecast = []

    now = datetime.now()

    # 12 steps x 5 minutes = 60 minutes

    for step in range(1, 13):

        prediction_time = now + timedelta(
            minutes=step * 5
        )

        predicted_temperature = predict_temperature(
            list(temperatures),
            prediction_time
        )

        temperatures.append(
            predicted_temperature
        )

        forecast.append({

            "step": step,

            "time": prediction_time.strftime(
                "%H:%M"
            ),

            "minutes_ahead": step * 5,

            "temperature": round(
                predicted_temperature,
                2
            )

        })

    return forecast


# ============================================================
# LIVE SENSOR API
# ============================================================

@app.route("/api/live", methods=["GET"])
@login_required
def api_live():

    try:

        sensor = fetch_sensor_data()

        # Save one reading for this request.

        save_history(sensor)

        return jsonify({

            "success": True,

            "data": sensor,

            "timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

        })

    except Exception as error:

        logger.exception(
            "Live sensor request failed."
        )

        return jsonify({

            "success": False,

            "message": str(error)

        }), 502


# ============================================================
# MANUAL POWER CONTROL
# ============================================================

@app.route("/api/power", methods=["POST"])
@login_required
def api_power():

    try:

        data = request.get_json(
            silent=True
        ) or {}

        command = str(
            data.get("command", "")
        ).strip().lower()

        if command not in ["on", "off"]:

            return jsonify({

                "success": False,

                "message": "Command must be on or off."

            }), 400

        response = requests.get(

            POWER_API,

            params={
                "command": command
            },

            timeout=API_TIMEOUT

        )

        response.raise_for_status()

        try:

            api_response = response.json()

        except ValueError:

            api_response = response.text

        return jsonify({

            "success": True,

            "command": command,

            "message": (
                f"Power {command.upper()} command sent successfully."
            ),

            "api_response": api_response

        })

    except requests.RequestException as error:

        logger.exception(
            "Power API request failed."
        )

        return jsonify({

            "success": False,

            "message": str(error)

        }), 502


# ============================================================
# TEMPERATURE PREDICTION API
# ============================================================

@app.route(
    "/api/predict",
    methods=["GET", "POST"]
)
@login_required
def api_predict():

    try:

        if model is None:

            return jsonify({

                "success": False,

                "message": (
                    "ML model is not loaded. "
                    "Check models/best_model.pkl."
                )

            }), 503

        sensor = fetch_sensor_data()

        current_temperature = sensor["temperature"]

        forecast = predict_next_hour(
            current_temperature
        )

        forecast_values = [

            item["temperature"]

            for item in forecast

        ]

        # Save sensor and prediction together once.

        save_history(
            sensor,
            prediction_data=forecast
        )

        return jsonify({

            "success": True,

            "current_temperature": round(
                current_temperature,
                2
            ),

            "forecast": forecast,

            "horizon_minutes": 60,

            "next_temperature": forecast[0]["temperature"],

            "maximum_temperature": round(
                max(forecast_values),
                2
            ),

            "minimum_temperature": round(
                min(forecast_values),
                2
            ),

            "timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

        })

    except Exception as error:

        logger.exception(
            "Temperature prediction failed."
        )

        return jsonify({

            "success": False,

            "message": str(error)

        }), 500


# ============================================================
# DELETE LOGGED-IN USER'S HISTORY
# ============================================================

@app.route(
    "/delete_history",
    methods=["POST"]
)
@login_required
def delete_history():

    try:

        with get_db_connection() as connection:

            connection.execute("""
                DELETE FROM history
                WHERE user_id = ?
            """, (
                session["user_id"],
            ))

        return jsonify({

            "success": True,

            "message": "Your history records were deleted successfully."

        })

    except Exception as error:

        logger.exception(
            "History deletion failed."
        )

        return jsonify({

            "success": False,

            "message": str(error)

        }), 500


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return jsonify({

        "success": True,

        "application": "Smart Cooking System",

        "model_loaded": model is not None,

        "model_name": model_name

    })


# ============================================================
# INITIALIZE ON IMPORT (REQUIRED FOR GUNICORN / RENDER)
# ============================================================

initialize_database()
model_loaded = load_ml_model()


# ============================================================
# APPLICATION START (LOCAL DEVELOPMENT)
# ============================================================

if __name__ == "__main__":

    print("=" * 60)

    print("       SMART COOKING SYSTEM")

    print("=" * 60)

    print("Database:", DATABASE_PATH)

    print("ML Model Loaded:", model_loaded)

    print("Model Name:", model_name)

    print("=" * 60)

    port = int(os.environ.get("PORT", 5000))

    app.run(

        host="0.0.0.0",

        port=port,

        debug=os.environ.get("FLASK_DEBUG", "0") == "1",

        use_reloader=False

    )