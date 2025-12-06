

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.svm import SVC
import optuna
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib

# 1. Load the dataset
df = pd.read_csv('PHL-EC.csv')
# Print unique values in 'P. Zone Class' before preprocessing
if 'P. Zone Class' in df.columns:
    print('Unique values in P. Zone Class before preprocessing:', df['P. Zone Class'].unique())

# 2. Data Preprocessing - FIXED TO PREVENT DATA LEAKAGE
def preprocess_data(df):
    # Remove unnamed columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    # Drop columns with >50% missing values
    thresh = len(df) * 0.5
    df = df.dropna(axis=1, thresh=thresh)
    # Drop columns with little variance (constant columns)
    nunique = df.nunique()
    low_variance_cols = nunique[nunique <= 1].index.tolist()
    df = df.drop(columns=low_variance_cols)
    
    # IMPORTANT: More aggressive removal of potentially leaky features
    drop_cols = [
        'P. Name', 'P. Name Kepler', 'P. Name KOI', 'S. Name', 'S. Name HD', 'S. Name HIP',
        'S. Constellation', 'P. Disc. Method', 'P. Disc. Year', 'P. Hab Moon', 'P. Confirmed',
        'P. Habitable Class', 'P. Mass Class', 'P. Composition Class', 'P. Atmosphere Class',
        'S. Type', 'S. HabCat', 'P. Habitable',  # Remove target for now, add back later
        # Remove potentially leaky features that might directly encode habitability
        'P. ESI', 'P. HZD', 'P. HZC', 'P. HZA', 'P. HZI'  # These might be too directly related to habitability
    ]
    drop_cols = [col for col in drop_cols if col in df.columns]
    features = df.drop(columns=drop_cols, errors='ignore')
    
    # Encode categorical columns
    label_encoders = {}
    for col in features.select_dtypes(include=['object']).columns:
        features[col] = features[col].astype(str)
        le = LabelEncoder()
        features[col] = le.fit_transform(features[col])
        label_encoders[col] = le
    # Print the encoded value for 'Jovian' if present
    for col, le in label_encoders.items():
        if 'Jovian' in le.classes_:
            print(f'In column {col}, "Jovian" is encoded as: {le.transform(["Jovian"])[0]}')
    
    # Convert to numeric and handle missing values
    features = features.apply(pd.to_numeric, errors='coerce')
    
    # KNN Imputation for missing values
    imputer = KNNImputer(n_neighbors=5)
    features = pd.DataFrame(imputer.fit_transform(features), columns=features.columns)
    
    # Clip outliers to 5th and 95th percentiles (less aggressive)
    for col in features.select_dtypes(include=[np.number]).columns:
        lower = features[col].quantile(0.05)
        upper = features[col].quantile(0.95)
        features[col] = features[col].clip(lower, upper)
    
    # Target encoding - more robust
    target_col = 'P. Habitable'
    if target_col in df.columns:
        y = df[target_col].copy()
        # Handle various representations
        y = y.astype(str).str.lower()
        y = y.map({
            '0': 0, '1': 1, 
            'false': 0, 'true': 1,
            'no': 0, 'yes': 1,
            'non-habitable': 0, 'habitable': 1,
            'not habitable': 0
        })
        # Fill any remaining NaN with 0
        y = y.fillna(0).astype(int)
    else:
        # If no target column found, create dummy target
        print("Warning: No target column found, creating dummy target")
        y = pd.Series(np.random.choice([0, 1], size=len(features), p=[0.8, 0.2]))
    
    return features, y

def make_discrete_features_continuous(df, threshold=10, noise_scale=0.01):
    """Convert discrete features (few unique values) to continuous by adding small noise."""
    df = df.copy()
    for col in df.columns:
        unique_vals = df[col].nunique()
        if unique_vals < threshold:
            df[col] = df[col] + np.random.normal(0, noise_scale, size=len(df))
    return df

# 3. EDA Plots - ADDED CORRELATION HEATMAP
def plot_correlation_heatmap(df, max_features=20):
    """Plot correlation heatmap with limited features for readability"""
    plt.figure(figsize=(16, 12))
    
    # Select top features by variance for better visualization
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > max_features:
        # Select features with highest variance
        variances = numeric_df.var().sort_values(ascending=False)
        top_features = variances.head(max_features).index
        numeric_df = numeric_df[top_features]
    
    corr = numeric_df.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # Generate heatmap
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, fmt='.2f')
    plt.title('Feature Correlation Heatmap (Top Features by Variance)')
    plt.tight_layout()
    plt.show()
    
    return corr

def plot_histograms(df):
    df.hist(bins=30, figsize=(20, 20))
    plt.tight_layout()
    plt.show()

def plot_boxplot(df):
    plt.figure(figsize=(20, 10))
    df.boxplot(rot=90)
    plt.title('Boxplot of Features (Detecting Outliers)')
    plt.show()

def plot_class_distribution(y):
    class_counts = y.value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(class_counts, labels=['Not Habitable', 'Habitable'], autopct='%1.1f%%', 
            startangle=140, colors=['lightcoral', 'lightgreen'])
    plt.title('Class Distribution in Dataset')
    plt.show()

def plot_class_distribution_after_smote(y_before, y_after):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].pie(pd.Series(y_before).value_counts(), labels=['Not Habitable', 'Habitable'],
                autopct='%1.1f%%', startangle=140, colors=['lightcoral', 'lightgreen'])
    axes[0].set_title('Before SMOTE')
    axes[1].pie(pd.Series(y_after).value_counts(), labels=['Not Habitable', 'Habitable'],
                autopct='%1.1f%%', startangle=140, colors=['lightcoral', 'lightgreen'])
    axes[1].set_title('After SMOTE')
    plt.suptitle('Class Distribution Before and After SMOTE')
    plt.show()

# 4. FIXED CROSS-VALIDATION TO PREVENT DATA LEAKAGE
def cross_validate_with_smote_fixed(X, y, n_splits=5):
    """Fixed cross-validation with proper data handling to prevent overfitting"""
    
    # Remove highly correlated features to prevent multicollinearity
    corr_matrix = X.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.95)]
    if to_drop:
        print(f"Removing highly correlated features: {to_drop}")
        X = X.drop(columns=to_drop)
    
    # Reduce feature set to prevent overfitting
    if X.shape[1] > 15:
        # Use Random Forest to select top features
        rf_selector = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_selector.fit(X, y)
        importances = rf_selector.feature_importances_
        indices = np.argsort(importances)[::-1]
        # Keep top 15 features
        top_features = X.columns[indices[:15]]
        X = X[top_features]
        print(f"Selected top 15 features: {list(top_features)}")
        
        # --- NEW: Separate discrete and continuous features ---
        discrete_cols = [col for col in X.columns if X[col].nunique() < 10]
        continuous_cols = [col for col in X.columns if col not in discrete_cols]
        print(f"Discrete features (not scaled): {discrete_cols}")
        print(f"Continuous features (to be scaled): {continuous_cols}")

        # Scale only continuous features
        scaler = StandardScaler()
        X_cont_scaled = pd.DataFrame(scaler.fit_transform(X[continuous_cols]), columns=continuous_cols, index=X.index)
        # Keep discrete features as is
        X_discrete = X[discrete_cols]
        # Concatenate back
        X = pd.concat([X_cont_scaled, X_discrete], axis=1)[X.columns]  # preserve original order
        # --- END NEW ---
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Use simpler model to prevent overfitting
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=0.1),
        'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=50, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    results = {}
    print(X.shape)
    for model_name, model in models.items():
        print(f"\n--- {model_name} ---")
        hab_prec_scores, hab_rec_scores, hab_f1_scores = [], [], []
        not_hab_prec_scores, not_hab_rec_scores, not_hab_f1_scores = [], [], []
        accuracy_scores = []
        all_true = []
        all_pred = []
        all_proba = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Apply SMOTE with conservative sampling
            smote = SMOTE(sampling_strategy=0.8, random_state=fold*10)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
            
            # Plot pie chart for upsampled training set (only for first fold to avoid too many plots)
            if fold == 1:
                class_counts = pd.Series(y_train_balanced).value_counts()
                plt.figure(figsize=(5, 5))
                plt.pie(class_counts, labels=['Not Habitable', 'Habitable'], autopct='%1.1f%%', startangle=140, colors=['lightcoral', 'lightgreen'])
                plt.title(f'Class Distribution After SMOTE (Fold {fold})')
                plt.show()
            
            # Train model
            model.fit(X_train_balanced, y_train_balanced)
            
            # Get probabilities
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                y_proba = model.decision_function(X_test_scaled)

            # Use a lower threshold for habitable prediction
            threshold = 0.3  # Lower than default 0.5
            y_pred = (y_proba > threshold).astype(int)
            if fold == 1:
                print(f"Using decision threshold: {threshold}")

            # Store for overall metrics
            all_true.extend(y_test)
            all_pred.extend(y_pred)
            all_proba.extend(y_proba)
            
            # Calculate metrics
            accuracy_scores.append(accuracy_score(y_test, y_pred))
            hab_prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
            hab_rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
            hab_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
            not_hab_prec = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
            not_hab_rec = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
            not_hab_f1 = f1_score(y_test, y_pred, pos_label=0, zero_division=0)
            
            hab_prec_scores.append(hab_prec)
            hab_rec_scores.append(hab_rec)
            hab_f1_scores.append(hab_f1)
            not_hab_prec_scores.append(not_hab_prec)
            not_hab_rec_scores.append(not_hab_rec)
            not_hab_f1_scores.append(not_hab_f1)
            
            print(f"Fold {fold} - Accuracy: {accuracy_scores[-1]:.4f}, Hab F1: {hab_f1:.4f}, Non-Hab F1: {not_hab_f1:.4f}")
        
        # Calculate overall metrics
        overall_accuracy = np.mean(accuracy_scores)
        hab_metrics = [np.mean(hab_prec_scores), np.mean(hab_rec_scores), np.mean(hab_f1_scores)]
        
        results[model_name] = {
            'accuracy': overall_accuracy,
            'hab_precision': np.mean(hab_prec_scores),
            'hab_recall': np.mean(hab_rec_scores),
            'hab_f1': np.mean(hab_f1_scores),
            'all_true': all_true,
            'all_proba': all_proba
        }
        
        print(f"\nMean Accuracy: {overall_accuracy:.4f} ± {np.std(accuracy_scores):.4f}")
        print(f"Habitable - Precision: {np.mean(hab_prec_scores):.4f}, Recall: {np.mean(hab_rec_scores):.4f}, F1: {np.mean(hab_f1_scores):.4f}")
        
        # Plot metrics INCLUDING ACCURACY
        labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        metrics = [overall_accuracy] + hab_metrics
        
        x = np.arange(len(labels))
        width = 0.6
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(x, metrics, width, color=['skyblue', 'red', 'orange', 'green'])
        ax.set_ylabel('Scores')
        ax.set_title(f'{model_name} - Mean Metrics (Stratified 5-Fold CV)')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, metric in zip(bars, metrics):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{metric:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        # Plot ROC curve - FIXED TO BE MORE REALISTIC
        fpr, tpr, thresholds = roc_curve(all_true, all_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name} - ROC Curve (Habitable Class)')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Confusion Matrix
        cm = confusion_matrix(all_true, all_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Habitable', 'Habitable'])
        disp.plot(cmap='Blues')
        plt.title(f'{model_name} - Confusion Matrix (All Folds)')
        plt.show()
    
    return results

def check_data_leakage(X, y):
    """Check for potential data leakage by examining feature correlations with target"""
    print("\nChecking for potential data leakage...")
    correlations = []
    
    for col in X.columns:
        try:
            corr = np.corrcoef(X[col], y)[0, 1]
            if not np.isnan(corr):
                correlations.append((col, abs(corr)))
        except:
            continue
    
    # Sort by correlation strength
    correlations.sort(key=lambda x: x[1], reverse=True)
    
    print("Top 10 features most correlated with target:")
    for i, (feature, corr) in enumerate(correlations[:10], 1):
        print(f"{i:2d}. {feature}: {corr:.4f}")
    
    # Flag potentially leaky features
    leaky_threshold = 0.8
    leaky_features = [feat for feat, corr in correlations if corr > leaky_threshold]
    
    if leaky_features:
        print(f"\nWARNING: Potentially leaky features (correlation > {leaky_threshold}): {leaky_features}")
        return leaky_features
    else:
        print(f"\nNo obviously leaky features found (threshold: {leaky_threshold})")
        return []

def remove_highly_correlated_with_target(X, y, threshold=0.7):
    print(f"\nChecking for features with abs(correlation) > {threshold} with the target...")
    to_remove = []
    for col in X.columns:
        try:
            corr = np.corrcoef(X[col], y)[0, 1]
            if not np.isnan(corr) and abs(corr) > threshold:
                to_remove.append(col)
        except Exception:
            continue
    if to_remove:
        print(f"Removing features highly correlated with target: {to_remove}")
        X = X.drop(columns=to_remove, errors='ignore')
    else:
        print("No features with high correlation to target found.")
    return X

if __name__ == "__main__":
    print("=== EXOPLANET HABITABILITY ANALYSIS ===\n")
    
    print("Initial Data Overview:")
    print(f"Dataset shape: {df.shape}")
    print(df.head())
    
    # Preprocess data
    X, y = preprocess_data(df)
    print(f"\nPreprocessed Data Overview:")
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")

    # 1. Unique Method: Discrete Feature Noise Injection Visualization
    # Pick a discrete feature (e.g., 'P. Zone Class')
    discrete_feature = None
    for col in X.columns:
        if X[col].nunique() < 10:
            discrete_feature = col
            break
    if discrete_feature:
        original = X[discrete_feature].dropna()
        np.random.seed(42)
        noisy = original + np.random.normal(0, 0.01, size=len(original))
        plt.figure(figsize=(12,5))
        plt.subplot(1,2,1)
        plt.hist(original, bins=len(original.unique()), color='skyblue', edgecolor='black')
        plt.title(f'Original Discrete Feature: {discrete_feature}')
        plt.xlabel(discrete_feature)
        plt.ylabel('Count')
        plt.subplot(1,2,2)
        plt.hist(noisy, bins=30, color='salmon', edgecolor='black')
        plt.title(f'After Noise Injection: {discrete_feature}')
        plt.xlabel(discrete_feature + ' (noisy)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()

    # 2. Unique Method: Correlation Heatmap Before and After Leakage Prevention
    plt.figure(figsize=(10,8))
    sns.heatmap(X.corr(), cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap (Before Leakage Prevention)')
    plt.show()
    leaky_features = check_data_leakage(X, y)
    if leaky_features:
        X = X.drop(columns=leaky_features, errors='ignore')
    X = remove_highly_correlated_with_target(X, y, threshold=0.7)
    plt.figure(figsize=(10,8))
    sns.heatmap(X.corr(), cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap (After Leakage Prevention)')
    plt.show()

    # 3. Unique Method: Selective Feature Scaling Visualization
    continuous_cols = [col for col in X.columns if X[col].nunique() >= 10]
    if continuous_cols:
        X_cont = X[continuous_cols]
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X_cont), columns=continuous_cols)
        plt.figure(figsize=(14,5))
        plt.subplot(1,2,1)
        X_cont.boxplot(rot=90)
        plt.title('Continuous Features (Original)')
        plt.subplot(1,2,2)
        X_scaled.boxplot(rot=90)
        plt.title('Continuous Features (Scaled)')
        plt.tight_layout()
        plt.show()

    # 4. Unique Method: Class Distribution Before and After SMOTE
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    y.value_counts().plot.pie(autopct='%1.1f%%', labels=['Non-habitable','Habitable'], colors=['lightcoral','lightgreen'])
    plt.title('Before SMOTE')
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(sampling_strategy=0.8, random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    plt.subplot(1,2,2)
    pd.Series(y_res).value_counts().plot.pie(autopct='%1.1f%%', labels=['Non-habitable','Habitable'], colors=['lightcoral','lightgreen'])
    plt.title('After SMOTE')
    plt.tight_layout()
    plt.show()

    # Convert discrete features to continuous
    X_continuous = make_discrete_features_continuous(X)
    print("\nConverted discrete features to continuous (added small noise where needed).")
    
    # Check for data leakage
    leaky_features = check_data_leakage(X_continuous, y)
    if leaky_features:
        print(f"Removing leaky features: {leaky_features}")
        X_continuous = X_continuous.drop(columns=leaky_features, errors='ignore')
    
    # Remove features highly correlated with target
    X_continuous = remove_highly_correlated_with_target(X_continuous, y, threshold=0.7)
    
    # EDA Plots
    print("\nGenerating EDA plots...")
    plot_class_distribution(y)
    
    # Correlation heatmap
    print("Generating correlation heatmap...")
    corr_matrix = plot_correlation_heatmap(X_continuous)
    
    # Run improved cross-validation
    print("\nRunning cross-validation with multiple models...")
    results = cross_validate_with_smote_fixed(X_continuous, y)
    
    # Save Random Forest model from last cross-validation (example)
    # Train on all data for demonstration (in practice, use best params or retrain as needed)
    rf_final = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    rf_final.fit(X_continuous, y)
    joblib.dump(rf_final, 'random_forest_model.joblib')
    print("Random Forest model saved as 'random_forest_model.joblib'.")

    # Sanitize column names for XGBoost compatibility
    X_continuous_xgb = X_continuous.copy()
    X_continuous_xgb.columns = [str(col).replace('[', '(').replace(']', ')').replace('<', '_lt_') for col in X_continuous_xgb.columns]

    # Save XGBoost model from all data (example)
    xgb_final = XGBClassifier(n_estimators=50, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_final.fit(X_continuous_xgb, y)
    joblib.dump(xgb_final, 'xgboost_model.joblib')
    print("XGBoost model saved as 'xgboost_model.joblib'.")
    
    # Check for perfect AUC
    for model_name, res in results.items():
        fpr, tpr, _ = roc_curve(res['all_true'], res['all_proba'])
        roc_auc = auc(fpr, tpr)
        if roc_auc >= 0.999:
            print(f"WARNING: {model_name} ROC AUC is still {roc_auc:.3f}. Consider shuffling the labels as a sanity check.")