import joblib
import pickle
import os

def convert_joblib_to_pickle(joblib_path, pickle_path):
    # Load the model from joblib file
    model = joblib.load(joblib_path)
    # Save the model as a pickle file
    with open(pickle_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Converted {joblib_path} to {pickle_path}")

if __name__ == "__main__":
    # Default conversions
    conversions = [
        ('random_forest_model.joblib', 'random_forest_model.pkl'),
        ('xgboost_model.joblib', 'xgboost_model.pkl'),
    ]
    for joblib_file, pickle_file in conversions:
        if os.path.exists(joblib_file):
            convert_joblib_to_pickle(joblib_file, pickle_file)
        else:
            print(f"File {joblib_file} not found, skipping.") 