import pandas as pd
from ml_data_analysis import preprocess_data, make_discrete_features_continuous, check_data_leakage, remove_highly_correlated_with_target
from imblearn.over_sampling import SMOTE

# Load and preprocess data
print('Loading and preprocessing data...')
df = pd.read_csv('PHL-EC.csv')
X, y = preprocess_data(df)
leaky_features = check_data_leakage(X, y)
if leaky_features:
    X = X.drop(columns=leaky_features, errors='ignore')
X = remove_highly_correlated_with_target(X, y, threshold=0.7)

# Use only the top 15 features if available
import pickle
try:
    with open('top_15_features.pkl', 'rb') as f:
        top_15_features = pickle.load(f)
    X = X[top_15_features]
except Exception:
    pass

# Apply SMOTE to generate synthetic habitable planets
print('Applying SMOTE to generate synthetic habitable planets...')
smote = SMOTE(sampling_strategy='minority', random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Find the new synthetic samples (those added to the minority class)
import numpy as np
synthetic_indices = np.where((y_res == 1) & (np.arange(len(y_res)) >= len(y)))[0]
synthetic_samples = X_res.iloc[synthetic_indices].head(3)
synthetic_samples['P. Habitable'] = 1

print('Synthetic habitable planet samples:')
print(synthetic_samples)

# Save to CSV for easy addition to dataset
synthetic_samples.to_csv('synthetic_habitable_planets.csv', index=False)
print('Saved 3 synthetic habitable planets to synthetic_habitable_planets.csv') 