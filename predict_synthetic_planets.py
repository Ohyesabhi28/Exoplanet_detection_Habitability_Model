import pandas as pd
import joblib
import pickle

# Load synthetic data
df_synth = pd.read_csv('synthetic_habitable_planets.csv')

# If 'P. Zone Class' is numeric, convert to string label for mapping
zone_class_map_reverse = {0: 'Cold', 1: 'Hot', 2: 'Warm'}
if 'P. Zone Class' in df_synth.columns and df_synth['P. Zone Class'].dtype != object:
    df_synth['P. Zone Class'] = df_synth['P. Zone Class'].map(zone_class_map_reverse)

# Encode 'P. Zone Class' as during training
zone_class_map = {'Cold': 0, 'Hot': 1, 'Warm': 2}
df_synth['P. Zone Class'] = df_synth['P. Zone Class'].map(zone_class_map)

# Load scaler, discrete feature info, and top 15 feature order
with open('scaler_continuous.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('discrete_features_info.pkl', 'rb') as f:
    discrete_info = pickle.load(f)
with open('top_15_features.pkl', 'rb') as f:
    top_15_features = pickle.load(f)

# Reorder columns to match model training order
df_synth = df_synth.reindex(columns=top_15_features)

# Separate columns
discrete_cols = discrete_info['names']
continuous_cols = [col for col in df_synth.columns if col not in discrete_cols]

# Scale continuous features
df_synth[continuous_cols] = scaler.transform(df_synth[continuous_cols])

# Load model
model = joblib.load('xgboost_model.joblib')

# Predict
predictions = model.predict(df_synth)
probas = model.predict_proba(df_synth)[:, 1]

for i, (pred, prob) in enumerate(zip(predictions, probas), 1):
    print(f"Synthetic planet {i}: Prediction (0=Not Habitable, 1=Habitable): {pred}, Probability: {prob:.4f}") 