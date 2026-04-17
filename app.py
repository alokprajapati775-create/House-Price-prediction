"""
House Price Prediction - Flask Application
============================================
Serves the frontend and provides a /predict POST endpoint
that loads the trained model and returns price predictions.
"""

import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ─── Load model and locations at startup ─────────────────────────────────
MODEL_PATH = os.path.join('model', 'house_price_model.pkl')
LOCATIONS_PATH = os.path.join('model', 'locations.pkl')

model = None
locations = []


def load_model():
    """Load the trained model and locations list."""
    global model, locations
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("[OK] Model loaded successfully.")
    else:
        print("[WARNING] Model not found. Run train_model.py first.")

    if os.path.exists(LOCATIONS_PATH):
        locations = joblib.load(LOCATIONS_PATH)
        print(f"[OK] {len(locations)} locations loaded.")


# ─── Routes ──────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/locations', methods=['GET'])
def get_locations():
    """Return the list of available locations for the dropdown."""
    return jsonify({'locations': sorted(locations)})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accept JSON with area_sqft, bedrooms, bathrooms, location.
    Return predicted price in INR lakhs.
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    try:
        data = request.get_json()

        # Validate required fields
        required = ['area_sqft', 'bedrooms', 'bathrooms', 'location']
        missing = [f for f in required if f not in data or data[f] is None]
        if missing:
            return jsonify({'error': f'Missing required fields: {", ".join(missing)}'}), 400

        area_sqft = float(data['area_sqft'])
        bedrooms = int(data['bedrooms'])
        bathrooms = int(data['bathrooms'])
        location = str(data['location'])

        # Validate ranges
        if area_sqft < 100 or area_sqft > 10000:
            return jsonify({'error': 'Area must be between 100 and 10,000 sq.ft.'}), 400
        if bedrooms < 0 or bedrooms > 10:
            return jsonify({'error': 'Bedrooms must be between RK (0) and 10.'}), 400
        if bathrooms < 1 or bathrooms > 10:
            return jsonify({'error': 'Bathrooms must be between 1 and 10.'}), 400

        # Build input DataFrame
        input_df = pd.DataFrame([{
            'area_sqft': area_sqft,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'location': location
        }])

        # Predict (model outputs log-transformed price)
        log_prediction = model.predict(input_df)[0]
        predicted_price = float(np.expm1(log_prediction))

        # Ensure non-negative
        predicted_price = max(predicted_price, 0)

        # Confidence range (±10%)
        price_low = round(predicted_price * 0.90, 2)
        price_high = round(predicted_price * 1.10, 2)
        predicted_price = round(predicted_price, 2)

        return jsonify({
            'success': True,
            'predicted_price': predicted_price,
            'formatted_price': f'₹{predicted_price:.2f} Lakhs',
            'confidence_range': {
                'low': price_low,
                'high': price_high,
                'formatted_low': f'₹{price_low:.2f} Lakhs',
                'formatted_high': f'₹{price_high:.2f} Lakhs'
            },
            'input': {
                'area_sqft': area_sqft,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'location': location
            }
        })

    except ValueError as e:
        return jsonify({'error': f'Invalid input values: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


# ─── App startup ─────────────────────────────────────────────────────────

with app.app_context():
    load_model()

if __name__ == '__main__':
    app.run(debug=True, port=5000)
