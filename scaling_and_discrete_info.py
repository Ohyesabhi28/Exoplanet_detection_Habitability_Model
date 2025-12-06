import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from ml_data_analysis import preprocess_data, make_discrete_features_continuous, check_data_leakage, remove_highly_correlated_with_target
from sklearn.ensemble import RandomForestClassifier
import joblib
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Load and preprocess data
    df = pd.read_csv('PHL-EC.csv')
    X, y = preprocess_data(df)
    leaky_features = check_data_leakage(X, y)
    if leaky_features:
        X = X.drop(columns=leaky_features, errors='ignore')
    X = remove_highly_correlated_with_target(X, y, threshold=0.7)

    # Select top 15 features using Random Forest
    rf_selector = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_selector.fit(X, y)
    importances = rf_selector.feature_importances_
    indices = importances.argsort()[::-1][:15]
    top_features = X.columns[indices]
    X_top = X[top_features]

    # Identify discrete features BEFORE adding noise
    discrete_cols = [col for col in X_top.columns if X_top[col].nunique() < 10]
    continuous_cols = [col for col in X_top.columns if col not in discrete_cols]
    discrete_indices = [X_top.columns.get_loc(col) for col in discrete_cols]

    print("Discrete feature names:", discrete_cols)
    print("Discrete feature indices:", discrete_indices)
    print("Continuous feature names:", continuous_cols)
    print(discrete_cols)

    # Only add noise to continuous features
    X_top_cont = X_top[continuous_cols]
    X_top_cont = make_discrete_features_continuous(X_top_cont)

    # Combine back
    X_top_final = pd.concat([X_top_cont, X_top[discrete_cols]], axis=1)[X_top.columns]

    # Fit scaler on continuous features
    scaler = StandardScaler()
    scaler.fit(X_top_final[continuous_cols])

    # Save scaler to pickle file
    with open('scaler_continuous.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    # Save discrete feature info for deployment
    with open('discrete_features_info.pkl', 'wb') as f:
        pickle.dump({'names': discrete_cols, 'indices': discrete_indices}, f)

    # Save the exact feature order for deployment
    with open('top_15_features.pkl', 'wb') as f:
        pickle.dump(list(X_top_final.columns), f)

    # Train and save XGBoost model on top 15 features
    from xgboost import XGBClassifier
    xgb_final = XGBClassifier(n_estimators=50, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_final.fit(X_top_final, y)
    joblib.dump(xgb_final, 'xgboost_model.pkl')
    print("XGBoost model trained and saved on top 15 features as 'xgboost_model.joblib'.")

    print("Scaler for continuous features saved as 'scaler_continuous.pkl'.")
    print("Discrete feature info saved as 'discrete_features_info.pkl'.")

    # Load your trained XGBoost model and feature names
    xgb_model = joblib.load('xgboost_model.pkl')  # or 'xgboost_model.joblib'
    top_features = pd.read_pickle('top_15_features.pkl')  # list of feature names

    # Get feature importances from XGBoost
    importances = xgb_model.feature_importances_

    # Create a DataFrame for easy sorting and plotting
    feat_imp = pd.DataFrame({'Feature': top_features, 'Importance': importances})
    feat_imp = feat_imp.sort_values(by='Importance', ascending=False)

    # Plot
    plt.figure(figsize=(12, 6))
    plt.bar(feat_imp['Feature'], feat_imp['Importance'])
    plt.xticks(rotation=45, ha='right')
    plt.title('Feature Importances (XGBoost)')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.show()
    plt.savefig('xgboost_feature_importance.png', dpi=300) 