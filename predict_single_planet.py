import pandas as pd
import joblib
import pickle

# Input data for one synthetic habitable planet (first row from synthetic_habitable_planets.csv)
input_data = {
    "P. Appar Size (deg)": 2.5194251435452717,
    "P. Zone Class": "Warm",  # 2.0 in the CSV, mapped to 'Warm'
    "P. Radius (EU)": 1.3233816544975112,
    "S. No. Planets HZ": 1.0,
    "P. Teq Min (K)": 260.9307823066627,
    "P. SFlux Mean (EU)": 504.3186953285672,
    "P. SFlux Max (EU)": 659.1679829160287,
    "P. Mag": -18.131525618486965,
    "P. Mean Distance (AU)": 0.08641014744447736,
    "P. Teq Max (K)": 300.1459035230707,
    "P. SFlux Min (EU)": 502.0769557666568,
    "S. Hab Zone Max (AU)": 0.45611589600902464,
    "P. Mass (EU)": 3.5586015984940165,
    "P. Teq Mean (K)": 277.7980529878816,
    "S. Mag from Planet": -27.1653236691005
}

# Convert to DataFrame
X_input = pd.DataFrame([input_data])

# Encode 'P. Zone Class' as during training
zone_class_map = {'Cold': 0, 'Hot': 1, 'Warm': 2}
if 'P. Zone Class' in X_input.columns:
    X_input['P. Zone Class'] = X_input['P. Zone Class'].map(zone_class_map)

# Load scaler, discrete feature info, and top 15 feature order
with open('scaler_continuous.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('discrete_features_info.pkl', 'rb') as f:
    discrete_info = pickle.load(f)
with open('top_15_features.pkl', 'rb') as f:
    top_15_features = pickle.load(f)

# Reorder columns to match model training order
X_input = X_input.reindex(columns=top_15_features)

# Separate columns
discrete_cols = discrete_info['names']
continuous_cols = [col for col in X_input.columns if col not in discrete_cols]

# Scale continuous features
X_input[continuous_cols] = scaler.transform(X_input[continuous_cols])

# Load model
model = joblib.load('xgboost_model.joblib')
print(model.n_features_in_)
# Predict
prediction = model.predict(X_input)
print("Prediction (0=Not Habitable, 1=Habitable):", prediction[0])
print("Probability of being habitable:", model.predict_proba(X_input)[0][1]) 