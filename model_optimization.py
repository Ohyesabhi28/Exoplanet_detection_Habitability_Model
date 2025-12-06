import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import optuna
import matplotlib.pyplot as plt
import xgboost as xgb
from imblearn.over_sampling import SMOTE

# Load and preprocess data
print("Loading data...")
df = pd.read_csv('PHL-EC.csv')
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
thresh = len(df) * 0.5
df = df.dropna(axis=1, thresh=thresh)

# Prepare target variable first
y = df['P. Habitable'].map({'0': 0, '1': 1, 0: 0, 1: 1, 'Habitable': 1, 'Non-habitable': 0, 'non-habitable': 0, 'habitable': 1})

# Remove target from features
df = df.drop('P. Habitable', axis=1)

# Identify numeric and categorical columns
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

# Convert specific columns that should be numeric
numeric_convert_cols = ['SFlux Min (EU)', 'SFlux Mean (EU)', 'SFlux Max (EU)']
for col in numeric_convert_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        numeric_cols = numeric_cols.append(pd.Index([col]))

# Handle numeric and categorical columns separately
X_numeric = df[numeric_cols].fillna(df[numeric_cols].mean())
X_categorical = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    label_encoders[col] = LabelEncoder()
    X_categorical[col] = label_encoders[col].fit_transform(X_categorical[col].astype(str))

# Combine numeric and encoded categorical features
X = pd.concat([X_numeric, X_categorical], axis=1)

# Split and scale data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply SMOTE to balance the training data
print("\nApplying SMOTE to balance the dataset...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

# Print class distribution before and after SMOTE
print("\nClass distribution before SMOTE:")
print(pd.Series(y_train).value_counts())
print("\nClass distribution after SMOTE:")
print(pd.Series(y_train_balanced).value_counts())

# SVM Optimization
# print("\nOptimizing SVM...")
# def svm_objective(trial):
#     kernel = trial.suggest_categorical('kernel', ['linear', 'poly', 'rbf'])
#     C = trial.suggest_float('C', 1e-5, 1e5, log=True)
#     gamma = trial.suggest_float('gamma', 1e-5, 1e5, log=True)
    
#     if kernel == 'poly':
#         degree = trial.suggest_int('degree', 2, 5)
#         svm = SVC(kernel=kernel, C=C, gamma=gamma, degree=degree, probability=True, random_state=42)
#     else:
#         svm = SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42)
    
#     return cross_val_score(svm, X_train_balanced, y_train_balanced, cv=5, scoring='f1').mean()

study_svm = optuna.create_study(direction='maximize')
study_svm.optimize(svm_objective, n_trials=50)
best_svm_params = study_svm.best_params
print("Best SVM parameters:", best_svm_params)

# Train SVM with best parameters
svm = SVC(**best_svm_params, probability=True, random_state=42)
svm.fit(X_train_balanced, y_train_balanced)
svm_pred = svm.predict(X_test_scaled)
print("\nSVM Classification Report:")
print(classification_report(y_test, svm_pred))

# Random Forest Optimization
print("\nOptimizing Random Forest...")
def rf_objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 500)
    max_depth = trial.suggest_int('max_depth', 3, 30)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
    criterion = trial.suggest_categorical('criterion', ['gini', 'entropy'])
    
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        random_state=42
    )
    
    return cross_val_score(rf, X_train_balanced, y_train_balanced, cv=5, scoring='f1').mean()

study_rf = optuna.create_study(direction='maximize')
study_rf.optimize(rf_objective, n_trials=50)
best_rf_params = study_rf.best_params
print("Best Random Forest parameters:", best_rf_params)

# Train Random Forest with best parameters
rf = RandomForestClassifier(**best_rf_params, random_state=42)
rf.fit(X_train_balanced, y_train_balanced)
rf_pred = rf.predict(X_test_scaled)
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred))

# Plot confusion matrices
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))

# SVM Confusion Matrix
cm_svm = confusion_matrix(y_test, svm_pred)
disp_svm = ConfusionMatrixDisplay(confusion_matrix=cm_svm)
disp_svm.plot(ax=ax1, cmap='Blues')
ax1.set_title('SVM Confusion Matrix')

# Random Forest Confusion Matrix
cm_rf = confusion_matrix(y_test, rf_pred)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf)
disp_rf.plot(ax=ax2, cmap='Blues')
ax2.set_title('Random Forest Confusion Matrix')

# XGBoost Optimization
print("\nOptimizing XGBoost...")
def xgb_objective(trial):
    param = {
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'use_label_encoder': False
    }
    
    xgb_model = xgb.XGBClassifier(**param, random_state=42)
    return cross_val_score(xgb_model, X_train_balanced, y_train_balanced, cv=5, scoring='f1').mean()

study_xgb = optuna.create_study(direction='maximize')
study_xgb.optimize(xgb_objective, n_trials=50)
best_xgb_params = study_xgb.best_params
print("Best XGBoost parameters:", best_xgb_params)

# Train XGBoost with best parameters
xgb_model = xgb.XGBClassifier(**best_xgb_params, random_state=42, use_label_encoder=False)
xgb_model.fit(X_train_balanced, y_train_balanced)
xgb_pred = xgb_model.predict(X_test_scaled)
print("\nXGBoost Classification Report:")
print(classification_report(y_test, xgb_pred))

# XGBoost Confusion Matrix
cm_xgb = confusion_matrix(y_test, xgb_pred)
disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_xgb)
disp_xgb.plot(ax=ax3, cmap='Blues')
ax3.set_title('XGBoost Confusion Matrix')

plt.tight_layout()
plt.show()

# Plot feature importance for both Random Forest and XGBoost
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

# Random Forest Feature Importance
importances_rf = rf.feature_importances_
indices_rf = np.argsort(importances_rf)[::-1]
ax1.bar(range(X.shape[1]), importances_rf[indices_rf], align='center')
ax1.set_title('Feature Importances (Random Forest)')
ax1.set_xticks(range(X.shape[1]))
ax1.set_xticklabels(X.columns[indices_rf], rotation=90)

# XGBoost Feature Importance
importances_xgb = xgb_model.feature_importances_
indices_xgb = np.argsort(importances_xgb)[::-1]
ax2.bar(range(X.shape[1]), importances_xgb[indices_xgb], align='center')
ax2.set_title('Feature Importances (XGBoost)')
ax2.set_xticks(range(X.shape[1]))
ax2.set_xticklabels(X.columns[indices_xgb], rotation=90)

plt.tight_layout()
plt.show() 