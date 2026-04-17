"""
House Price Prediction - Model Training Script
================================================
Generates a synthetic 5000-row Indian housing dataset (Bengaluru-style),
preprocesses it using a scikit-learn Pipeline, trains a RandomForestRegressor,
evaluates with RMSE and R² score, and serializes the model using joblib.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# ─── Seed for reproducibility ───────────────────────────────────────────
np.random.seed(42)

# ─── Bengaluru locations with base price multipliers ─────────────────────
LOCATIONS = {
    # ── Bengaluru (Karnataka) ──────────────────────────────────────────
    'Whitefield, Bengaluru': 1.0,
    'Sarjapur Road, Bengaluru': 0.95,
    'Electronic City, Bengaluru': 0.80,
    'Marathahalli, Bengaluru': 1.05,
    'Hebbal, Bengaluru': 1.30,
    'Banashankari, Bengaluru': 0.90,
    'JP Nagar, Bengaluru': 1.10,
    'Indira Nagar, Bengaluru': 1.60,
    'Koramangala, Bengaluru': 1.75,
    'HSR Layout, Bengaluru': 1.20,
    'BTM Layout, Bengaluru': 1.00,
    'Yelahanka, Bengaluru': 0.70,
    'Rajaji Nagar, Bengaluru': 1.15,
    'Jayanagar, Bengaluru': 1.25,
    'Bannerghatta Road, Bengaluru': 0.85,
    'KR Puram, Bengaluru': 0.65,
    'Thanisandra, Bengaluru': 0.75,
    'Hennur Road, Bengaluru': 0.78,
    'Bellandur, Bengaluru': 1.10,
    'Akshaya Nagar, Bengaluru': 0.88,
    'Uttarahalli, Bengaluru': 0.72,
    'Kanakapura Road, Bengaluru': 0.68,
    'Nagarbhavi, Bengaluru': 0.82,
    'Devanahalli, Bengaluru': 0.60,
    'Yeshwanthpur, Bengaluru': 0.95,

    # ── Maharashtra ───────────────────────────────────────────────────
    'Andheri, Mumbai': 2.20,
    'Bandra, Mumbai': 3.00,
    'Powai, Mumbai': 2.10,
    'Thane, Mumbai': 1.40,
    'Navi Mumbai': 1.30,
    'Worli, Mumbai': 3.50,
    'Juhu, Mumbai': 3.20,
    'Goregaon, Mumbai': 1.80,
    'Malad, Mumbai': 1.60,
    'Borivali, Mumbai': 1.45,
    'Kothrud, Pune': 1.15,
    'Hinjewadi, Pune': 0.95,
    'Wakad, Pune': 0.90,
    'Baner, Pune': 1.10,
    'Viman Nagar, Pune': 1.05,
    'Kharadi, Pune': 1.00,
    'Hadapsar, Pune': 0.82,
    'Nagpur': 0.55,
    'Nashik': 0.50,
    'Aurangabad': 0.48,

    # ── Gujarat ───────────────────────────────────────────────────────
    'SG Highway, Ahmedabad': 0.90,
    'Prahlad Nagar, Ahmedabad': 1.00,
    'Bopal, Ahmedabad': 0.75,
    'Satellite, Ahmedabad': 1.10,
    'Navrangpura, Ahmedabad': 0.95,
    'Maninagar, Ahmedabad': 0.65,
    'Vastrapur, Ahmedabad': 0.88,
    'Surat': 0.70,
    'Vadodara': 0.60,
    'Rajkot': 0.50,
    'Gandhinagar': 0.72,
    'Bhavnagar': 0.42,
}

LOCATION_NAMES = list(LOCATIONS.keys())
N_SAMPLES = 8000


def generate_synthetic_dataset(n=N_SAMPLES):
    """Generate a realistic synthetic Bengaluru housing dataset."""
    locations = np.random.choice(LOCATION_NAMES, size=n)
    # 0 = RK (Room Kitchen)
    bedrooms = np.random.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.05, 0.10, 0.28, 0.32, 0.18, 0.07])
    bathrooms = np.clip(
        np.where(bedrooms == 0, 1, bedrooms) + np.random.choice([-1, 0, 1], size=n, p=[0.15, 0.55, 0.30]),
        1, 6
    ).astype(int)

    # Area depends on bedrooms
    # RK units are typically smaller (250-450 sq.ft)
    base_area = np.where(bedrooms == 0, 300, 400 + bedrooms * 350)
    area_sqft = (base_area + np.random.normal(0, 150, size=n)).clip(200, 5000).astype(int)

    # Price in lakhs — depends on area, location multiplier, bedrooms
    location_multipliers = np.array([LOCATIONS[loc] for loc in locations])
    base_price = (area_sqft * 0.045) * location_multipliers
    bedroom_bonus = bedrooms * 3.5
    bathroom_bonus = bathrooms * 1.5
    noise = np.random.normal(0, 8, size=n)
    price_lakhs = np.round(base_price + bedroom_bonus + bathroom_bonus + noise, 2)
    price_lakhs = np.clip(price_lakhs, 10, 500)

    df = pd.DataFrame({
        'area_sqft': area_sqft,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'location': locations,
        'price_lakhs': price_lakhs
    })

    # Inject ~3% missing values in area_sqft, bedrooms, bathrooms
    for col in ['area_sqft', 'bedrooms', 'bathrooms']:
        mask = np.random.rand(n) < 0.03
        df.loc[mask, col] = np.nan

    return df


def build_pipeline():
    """Build the scikit-learn preprocessing + model pipeline."""
    numeric_features = ['area_sqft', 'bedrooms', 'bathrooms']
    categorical_features = ['location']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(categories=[LOCATION_NAMES], handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ))
    ])

    return pipeline


def train_and_evaluate():
    """Main training routine."""
    print("=" * 60)
    print("  House Price Prediction — Model Training")
    print("=" * 60)

    # 1. Generate dataset
    print("\n[1/5] Generating synthetic dataset...")
    df = generate_synthetic_dataset()
    print(f"      Dataset shape: {df.shape}")
    print(f"      Missing values:\n{df.isnull().sum().to_string()}")

    # 2. Separate features and target
    print("\n[2/5] Preparing features and target...")
    X = df.drop(columns=['price_lakhs'])
    y = np.log1p(df['price_lakhs'])  # Log-transform the target
    print(f"      Target (log-transformed) range: [{y.min():.2f}, {y.max():.2f}]")

    # 3. Train-test split (80/20)
    print("\n[3/5] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"      Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    # 4. Build and train pipeline
    print("\n[4/5] Training RandomForestRegressor pipeline...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("      [OK] Training complete!")

    # 5. Evaluate
    print("\n[5/5] Evaluating model...")
    y_pred = pipeline.predict(X_test)

    # Reverse log transform for RMSE calculation in original scale
    y_test_original = np.expm1(y_test)
    y_pred_original = np.expm1(y_pred)

    rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
    r2 = r2_score(y_test_original, y_pred_original)

    print(f"      RMSE : Rs.{rmse:.2f} Lakhs")
    print(f"      R2   : {r2:.4f}")

    # 6. Save model
    os.makedirs('model', exist_ok=True)
    model_path = os.path.join('model', 'house_price_model.pkl')
    joblib.dump(pipeline, model_path)
    print(f"\n      [OK] Model saved to: {model_path}")

    # Save locations list for the frontend dropdown
    locations_path = os.path.join('model', 'locations.pkl')
    joblib.dump(LOCATION_NAMES, locations_path)
    print(f"      [OK] Locations saved to: {locations_path}")

    print("\n" + "=" * 60)
    print("  Training complete! Run `flask run` to start the app.")
    print("=" * 60)


if __name__ == '__main__':
    train_and_evaluate()
