from flask import Flask, render_template, request, redirect, url_for, flash, Response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import xgboost as xgb
import joblib
import os
from dotenv import load_dotenv
from datetime import datetime
import logging
from g4f.client import Client

# Initialize Flask app
app = Flask(__name__)
load_dotenv()
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', os.urandom(24).hex())
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fiber_fault.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"]
)

# Configure logging
logging.basicConfig(level=logging.ERROR)

# Initialize g4f client
client = Client()

# Cache for fault resolutions
fault_resolution_cache = {}

# User model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

# Prediction model
class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    distance = db.Column(db.Float, nullable=False)
    reflectance = db.Column(db.Float, nullable=False)
    attenuation = db.Column(db.Float, nullable=False)
    snr = db.Column(db.Float, nullable=False)
    vibration = db.Column(db.Float, nullable=False)
    event_type = db.Column(db.String(50), nullable=False)
    resolution = db.Column(db.Text, nullable=True)  # Store g4f resolution
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Load model and encoder
try:
    model = xgb.XGBClassifier()
    model.load_model('xgb_fiber_fault_model.json')
    label_encoder = joblib.load('label_encoder.pkl')
except FileNotFoundError as e:
    logging.error(f"Model or encoder file missing: {e}")
    model, label_encoder = None, None

def validate_inputs(data):
    """Validate input parameters for realistic ranges."""
    if not (0 <= data['Distance (km)'] <= 1000):
        return False, "Distance must be between 0 and 1000 km"
    if not (-100 <= data['Reflectance (dB)'] <= 0):
        return False, "Reflectance must be between -100 and 0 dB"
    if not (0 <= data['Attenuation (dB/km)'] <= 2):
        return False, "Attenuation must be between 0 and 2 dB/km"
    if not (0 <= data['SNR (dB)'] <= 50):
        return False, "SNR must be between 0 and 50 dB"
    if not (0 <= data['Vibration Level'] <= 10):
        return False, "Vibration Level must be between 0 and 10"
    return True, ""

def get_fault_resolution(fault_type):
    """Get resolution suggestion for a fault type using g4f."""
    if fault_type in fault_resolution_cache:
        return fault_resolution_cache[fault_type]
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Provide a concise solution for resolving a '{fault_type}' in a fiber optic network. Focus on practical steps for network technicians."}],
            web_search=False
        )
        resolution = response.choices[0].message.content.strip()
        fault_resolution_cache[fault_type] = resolution
        return resolution
    except Exception as e:
        logging.error(f"g4f error for fault {fault_type}: {str(e)}")
        return "Unable to fetch resolution. Please check manually."

def predict_event_type(inputs):
    """Predict event type using the loaded model."""
    if model is None or label_encoder is None:
        return ["Model not loaded"]
    predictions = model.predict(inputs)
    return label_encoder.inverse_transform(predictions)

# Routes
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
@limiter.limit("5 per minute")
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid username or password')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
@limiter.limit("5 per minute")
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
        else:
            user = User(username=username, password_hash=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()
            flash('Registration successful. Please log in.')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/dashboard', methods=['GET', 'POST'])
@app.route('/dashboard/<int:page>', methods=['GET', 'POST'])
@login_required
def dashboard(page=1):
    if model is None or label_encoder is None:
        flash('Model or LabelEncoder not found. Contact support.')
        return render_template('dashboard.html', predictions=None)

    # Manual input prediction
    if request.method == 'POST' and 'predict' in request.form:
        try:
            input_data = pd.DataFrame({
                'Distance (km)': [float(request.form['distance'])],
                'Reflectance (dB)': [float(request.form['reflectance'])],
                'Attenuation (dB/km)': [float(request.form['attenuation'])],
                'SNR (dB)': [float(request.form['snr'])],
                'Vibration Level': [float(request.form['vibration'])]
            })
            valid, error = validate_inputs(input_data.iloc[0])
            if not valid:
                flash(error)
            else:
                prediction = predict_event_type(input_data)[0]
                resolution = get_fault_resolution(prediction)
                new_prediction = Prediction(
                    user_id=current_user.id,
                    distance=input_data['Distance (km)'][0],
                    reflectance=input_data['Reflectance (dB)'][0],
                    attenuation=input_data['Attenuation (dB/km)'][0],
                    snr=input_data['SNR (dB)'][0],
                    vibration=input_data['Vibration Level'][0],
                    event_type=prediction,
                    resolution=resolution
                )
                db.session.add(new_prediction)
                db.session.commit()
                flash('Prediction added successfully!')
        except ValueError:
            flash('Invalid input values.')

    # CSV upload
    if request.method == 'POST' and 'csv_file' in request.files:
        file = request.files['csv_file']
        if file and file.filename.endswith('.csv'):
            try:
                test_data = pd.read_csv(file)
                required_columns = ['Distance (km)', 'Reflectance (dB)', 'Attenuation (dB/km)', 'SNR (dB)', 'Vibration Level']
                missing_cols = [col for col in required_columns if col not in test_data.columns]
                if missing_cols:
                    flash(f"Missing columns: {', '.join(missing_cols)}")
                elif test_data[required_columns].isnull().any().any():
                    flash("CSV contains missing values.")
                else:
                    predictions = predict_event_type(test_data[required_columns])
                    for idx, (row, prediction) in enumerate(zip(test_data.iterrows(), predictions)):
                        _, row = row
                        valid, error = validate_inputs(row)
                        if not valid:
                            flash(f"Row {idx+1}: {error}")
                            continue
                        resolution = get_fault_resolution(prediction)
                        pred = Prediction(
                            user_id=current_user.id,
                            distance=row['Distance (km)'],
                            reflectance=row['Reflectance (dB)'],
                            attenuation=row['Attenuation (dB/km)'],
                            snr=row['SNR (dB)'],
                            vibration=row['Vibration Level'],
                            event_type=prediction,
                            resolution=resolution
                        )
                        db.session.add(pred)
                    db.session.commit()
                    flash('CSV predictions added successfully!')
            except pd.errors.ParserError:
                flash("Invalid CSV file format.")
            except Exception as e:
                flash(f"Error processing CSV: {str(e)}")

    # Paginate predictions
    per_page = 10
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).paginate(page=page, per_page=per_page)
    return render_template('dashboard.html', predictions=predictions)

@app.route('/delete/<int:pred_id>')
@login_required
def delete_prediction(pred_id):
    prediction = Prediction.query.get_or_404(pred_id)
    if prediction.user_id != current_user.id:
        flash('Unauthorized action.')
        return redirect(url_for('dashboard'))
    db.session.delete(prediction)
    db.session.commit()
    flash('Prediction deleted successfully!')
    return redirect(url_for('dashboard'))

@app.route('/download_predictions')
@login_required
def download_predictions():
    predictions = Prediction.query.filter_by(user_id=current_user.id).all()
    data = [{
        'Distance (km)': p.distance,
        'Reflectance (dB)': p.reflectance,
        'Attenuation (dB/km)': p.attenuation,
        'SNR (dB)': p.snr,
        'Vibration Level': p.vibration,
        'Predicted Event Type': p.event_type,
        'Resolution': p.resolution,
        'Created At': p.created_at
    } for p in predictions]
    df = pd.DataFrame(data)
    csv = df.to_csv(index=False)
    return Response(
        csv,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=fiber_fault_predictions.csv"}
    )

@app.route('/admin/retrain', methods=['GET', 'POST'])
@login_required
def retrain_model():
    if not current_user.is_admin:
        flash('Unauthorized.')
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        file = request.files['training_data']
        if file and file.filename.endswith('.csv'):
            try:
                data = pd.read_csv(file)
                required_columns = ['Distance (km)', 'Reflectance (dB)', 'Attenuation (dB/km)', 'SNR (dB)', 'Vibration Level', 'Event Type']
                if not all(col in data.columns for col in required_columns):
                    flash(f"CSV must contain: {', '.join(required_columns)}")
                    return render_template('retrain.html')
                X = data[['Distance (km)', 'Reflectance (dB)', 'Attenuation (dB/km)', 'SNR (dB)', 'Vibration Level']]
                y = label_encoder.fit_transform(data['Event Type'])
                model.fit(X, y)
                model.save_model('xgb_fiber_fault_model.json')
                joblib.dump(label_encoder, 'label_encoder.pkl')
                flash('Model retrained successfully!')
            except Exception as e:
                flash(f"Error retraining model: {str(e)}")
    return render_template('retrain.html')

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)