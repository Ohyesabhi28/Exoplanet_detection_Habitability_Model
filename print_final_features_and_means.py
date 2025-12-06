import pandas as pd
from sklearn.preprocessing import StandardScaler
from ml_data_analysis import preprocess_data, make_discrete_features_continuous, check_data_leakage, remove_highly_correlated_with_target

if __name__ == "__main__":
    # Load the dataset
    df = pd.read_csv('PHL-EC.csv')
    print(f"Total columns in original dataset: {df.shape[1]}")
    
    # Preprocess data (same as in ml_data_analysis.py)
    X, y = preprocess_data(df)
    X_continuous = make_discrete_features_continuous(X)
    leaky_features = check_data_leakage(X_continuous, y)
    if leaky_features:
        X_continuous = X_continuous.drop(columns=leaky_features, errors='ignore')
    X_continuous = remove_highly_correlated_with_target(X_continuous, y, threshold=0.7)

    print(f"Total features used for modeling: {X_continuous.shape[1]}")
    print(f"Features removed: {df.shape[1] - X_continuous.shape[1]}\n")

    # Print final feature names and count
    print("Final features used for modeling:")
    for i, col in enumerate(X_continuous.columns, 1):
        print(f"{i:2d}. {col}")
    print(f"\nTotal number of features: {len(X_continuous.columns)}\n")

    # Print means before scaling
    print("Means of features BEFORE scaling:")
    means_before = X_continuous.mean()
    for col in X_continuous.columns:
        print(f"{col}: {means_before[col]:.6f}")
    print()

    # Standard scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_continuous)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X_continuous.columns)

    # Print means after scaling
    print("Means of features AFTER scaling (should be very close to 0):")
    means_after = X_scaled_df.mean()
    for col in X_scaled_df.columns:
        print(f"{col}: {means_after[col]:.6f}") 