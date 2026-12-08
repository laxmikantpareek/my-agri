"""Flask interface for the trained crop recommendation model."""
from pathlib import Path
import json
import math
import os

import joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
FIELDS = [
    ('N', 'Nitrogen', 'nutrient index', 0, 10000, 'e.g. 90'),
    ('P', 'Phosphorus', 'nutrient index', 0, 10000, 'e.g. 42'),
    ('K', 'Potassium', 'nutrient index', 0, 10000, 'e.g. 43'),
    ('temperature', 'Temperature', '°C', -50, 70, 'e.g. 21'),
    ('humidity', 'Humidity', '%', 0, 100, 'e.g. 82'),
    ('ph', 'Soil pH', 'pH', 0, 14, 'e.g. 6.5'),
    ('rainfall', 'Rainfall', 'mm', 0, 10000, 'e.g. 203'),
]


def create_app(model_path=None):
    app = Flask(__name__)
    path = Path(model_path) if model_path else ROOT / 'models' / 'crop_model.joblib'
    app.config['MODEL_PATH'] = path

    def load_model():
        if not path.is_file():
            raise FileNotFoundError('Model not found. Run python train.py first.')
        return joblib.load(path)

    @app.route('/')
    def home():
        metrics_path = path.parent / 'metrics.json'
        try:
            metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            metrics = None
        return render_template('home.html', metrics=metrics)

    @app.route('/predict', methods=['GET', 'POST'])
    def predict():
        errors, values = {}, {}
        if request.method == 'POST':
            for name, label, unit, minimum, maximum, placeholder in FIELDS:
                raw = request.form.get(name, '').strip()
                values[name] = raw
                try:
                    number = float(raw)
                    if not math.isfinite(number) or not minimum <= number <= maximum:
                        raise ValueError
                except ValueError:
                    errors[name] = f'Enter a finite number from {minimum} to {maximum}.'
            if not errors:
                try:
                    bundle = load_model()
                    row = pd.DataFrame([{name: float(values[name]) for name, *_ in FIELDS}], columns=bundle['features'])
                    probabilities = bundle['model'].predict_proba(row)[0]
                    index = int(probabilities.argmax())
                    crop = str(bundle['model'].classes_[index])
                    outside = [label for name, label, *_ in FIELDS if float(values[name]) < bundle['training_ranges'][name]['min'] or float(values[name]) > bundle['training_ranges'][name]['max']]
                    return render_template('result.html', crop=crop, confidence=float(probabilities[index]) * 100, stats=bundle['crop_stats'][crop], outside=outside, values=values, fields=FIELDS)
                except Exception:  # Report corrupt or incompatible trusted model artifacts safely.
                    app.logger.exception('Prediction unavailable')
                    return render_template('predict.html', fields=FIELDS, values=values, errors={}, model_error='Model unavailable or incompatible. Run python train.py and try again.'), 503
        return render_template('predict.html', fields=FIELDS, values=values, errors=errors), (400 if errors else 200)

    @app.route('/about')
    def about():
        return render_template('about.html')

    return app

app = create_app()
if __name__ == '__main__':
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', '5000')), debug=False)
