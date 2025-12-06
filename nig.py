# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.decomposition import PCA
# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.impute import KNNImputer
# from sklearn.svm import SVC
# import optuna
# from imblearn.over_sampling import SMOTE

# # 1. Load the dataset
# df = pd.read_csv('PHL-EC.csv')

# # 2. Data Preprocessing
# def preprocess_data(df):
#     # Remove unnamed columns
#     df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
#     # Drop columns with >50% missing values
#     thresh = len(df) * 0.5
#     df = df.dropna(axis=1, thresh=thresh)
#     # Drop columns with little variance (constant columns)
#     nunique = df.nunique()
#     low_variance_cols = nunique[nunique <= 1].index.tolist()
#     df = df.drop(columns=low_variance_cols)
#     # Drop non-informative columns
#     drop_cols = [
#         'P. Name', 'P. Name Kepler', 'P. Name KOI', 'S. Name', 'S. Name HD', 'S. Name HIP',
#         'S. Constellation', 'P. Disc. Method', 'P. Disc. Year', 'P. Hab Moon', 'P. Confirmed',
#         'P. Habitable Class', 'P. Mass Class', 'P. Composition Class', 'P. Atmosphere Class',
#         'S. Type', 'S. HabCat', 'P. Habitable'  # Remove target for now, add back later
#     ]
#     drop_cols = [col for col in drop_cols if col in df.columns]
#     features = df.drop(columns=drop_cols, errors='ignore')
#     # Encode categorical columns
#     for col in features.select_dtypes(include=['object']).columns:
#         features[col] = features[col].astype(str)
#         features[col] = LabelEncoder().fit_transform(features[col])
#     # KNN Imputation for missing values
#     features = features.apply(pd.to_numeric, errors='coerce')
#     imputer = KNNImputer(n_neighbors=5)
#     features = pd.DataFrame(imputer.fit_transform(features), columns=features.columns)
#     # Clip outliers to 1st and 99th percentiles
#     for col in features.select_dtypes(include=[np.number]).columns:
#         lower = features[col].quantile(0.01)
#         upper = features[col].quantile(0.99)
#         features[col] = features[col].clip(lower, upper)
#     # Target encoding
#     y = df['P. Habitable'].map({'0': 0, '1': 1, 0: 0, 1: 1, 'Habitable': 1, 'Non-habitable': 0, 'non-habitable': 0, 'habitable': 1})
#     if y.isnull().any():
#         y = y.fillna(0).astype(int)
#     return features, y

# # 3. EDA Plots
# def plot_histograms(df):
#     df.hist(bins=30, figsize=(20, 20))
#     plt.tight_layout()
#     plt.show()

# def plot_boxplot(df):
#     plt.figure(figsize=(20, 10))
#     df.boxplot(rot=90)
#     plt.title('Boxplot of Features (Detecting Outliers)')
#     plt.show()

# def plot_class_distribution(y):
#     class_counts = y.value_counts()
#     plt.figure(figsize=(6, 6))
#     plt.pie(class_counts, labels=['Not Habitable', 'Habitable'], autopct='%1.1f%%', startangle=140, colors=['lightgreen', 'red'])
#     plt.title('Class Distribution in Dataset')
#     plt.show()

# def plot_mass_radius(df):
#     if 'P. Mass (EU)' in df.columns and 'P. Radius (EU)' in df.columns:
#         plt.figure(figsize=(12, 5))
#         # Mass Distribution
#         plt.subplot(1, 2, 1)
#         df['P. Mass (EU)'].hist(bins=30)
#         plt.title('Planet Mass Distribution')
#         plt.xlabel('Mass (Earth Masses)')
#         plt.ylabel('Count')
#         # Mass vs Radius


        
#         plt.subplot(1, 2, 2)
#         plt.scatter(df['P. Mass (EU)'], df['P. Radius (EU)'], alpha=0.5)
#         plt.title('Mass vs Radius Relationship')
#         plt.xlabel('Mass (Earth Masses)')
#         plt.ylabel('Radius (Earth Radii)')
#         plt.tight_layout()
#         plt.show()

# def plot_correlation_heatmap(df):
#     plt.figure(figsize=(16, 12))
#     corr = df.corr()
#     sns.heatmap(corr, cmap='coolwarm', center=0)
#     plt.title('Feature Correlation Heatmap')
#     plt.show()

# def plot_pairplot(df, y):
#     # Only use a subset of features for pairplot to avoid overload
#     subset = df.iloc[:, :6]
#     subset['Target'] = y.values
#     sns.pairplot(subset, hue='Target', palette='viridis')
#     plt.suptitle('Pairplot of Selected Features', y=1.02)
#     plt.show()

# def plot_scatter_matrix(df):
#     from pandas.plotting import scatter_matrix
#     plt.figure(figsize=(16, 16))
#     scatter_matrix(df.iloc[:, :6], alpha=0.2, figsize=(16, 16), diagonal='hist')
#     plt.suptitle('Scatter Matrix of Selected Features', y=1.02)
#     plt.show()

# def plot_class_distribution_after_smote(y_before, y_after):
#     import matplotlib.pyplot as plt
#     import pandas as pd
#     fig, axes = plt.subplots(1, 2, figsize=(12, 6))
#     axes[0].pie(pd.Series(y_before).value_counts(), labels=['Not Habitable', 'Habitable'],
#                 autopct='%1.1f%%', startangle=140, colors=['lightgreen', 'red'])
#     axes[0].set_title('Before SMOTE')
#     axes[1].pie(pd.Series(y_after).value_counts(), labels=['Not Habitable', 'Habitable'],
#                 autopct='%1.1f%%', startangle=140, colors=['lightgreen', 'red'])
#     axes[1].set_title('After SMOTE')
#     plt.suptitle('Class Distribution Before and After SMOTE')
#     plt.show()

# # 4. Dimensionality Reduction
# # def plot_lda_pca(X, y):
# #     scaler = StandardScaler()
# #     X_scaled = scaler.fit_transform(X)
# #     # PCA
# #     pca = PCA(n_components=2)
# #     X_pca = pca.fit_transform(X_scaled)
# #     plt.figure(figsize=(8, 6))
# #     plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.7)
# #     plt.colorbar(label='Target')
# #     plt.title('PCA Projection with 2 Components')
# #     plt.xlabel('Principal Component 1')
# #     plt.ylabel('Principal Component 2')
# #     plt.show()
#     # LDA (only works if more than 1 class)
#     # try:
#     #     lda = LDA(n_components=1)
#     #     X_lda = lda.fit_transform(X_scaled, y)
#     #     plt.figure(figsize=(8, 6))
#     #     plt.scatter(X_lda, y, c=y, cmap='viridis', alpha=0.7)
#     #     plt.colorbar(label='Target Label')
#     #     plt.title('LDA Projection (1 Component)')
#     #     plt.xlabel('LDA Component 1')
#     #     plt.ylabel('Target Class')
#     #     plt.show()
#     # except Exception as e:
#     #     print(f"LDA could not be performed: {e}")

# # 5. Modeling and Evaluation
# def run_model(X, y):
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)
#     X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=7, stratify=y)
    
#     # Apply SMOTE to fully upsample the minority class (habitable planets)
#     print("\nApplying SMOTE to fully upsample the minority class...")
#     smote = SMOTE(sampling_strategy=1.0, random_state=42)
#     X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
#     print("\nClass distribution before SMOTE:")
#     print(pd.Series(y_train).value_counts())
#     print("\nClass distribution after SMOTE:")
#     print(pd.Series(y_train_balanced).value_counts())
#     print(f"\nAchieved ratio: {sum(y_train_balanced == 0) / sum(y_train_balanced == 1):.2f}:1")
#     plot_class_distribution_after_smote(y_train, y_train_balanced)

#     # 10-fold cross-validation ONLY on the upsampled training set
#     print("\n10-fold cross-validation on upsampled training set (Logistic Regression):")
#     clf = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=7)
#     cv_scores = cross_val_score(clf, X_train_balanced, y_train_balanced, cv=10, scoring='f1')
#     for i, score in enumerate(cv_scores, 1):
#         print(f"Fold {i} F1 score: {score:.4f}")
#     print(f"Mean F1 score (CV): {cv_scores.mean():.4f} | Std: {cv_scores.std():.4f}")

#     # Train on upsampled training set, evaluate on untouched test set
#     clf.fit(X_train_balanced, y_train_balanced)
#     y_pred = clf.predict(X_test)
#     print("Logistic Regression Classification Report:")
#     print(classification_report(y_test, y_pred))
#     acc = accuracy_score(y_test, y_pred)
#     prec = precision_score(y_test, y_pred, zero_division=0)
#     rec = recall_score(y_test, y_pred, zero_division=0)
#     f1 = f1_score(y_test, y_pred, zero_division=0)
#     print(f"Accuracy: {acc:.4f}")
#     print(f"Precision: {prec:.4f}")
#     print(f"Recall: {rec:.4f}")
#     print(f"F1 Score: {f1:.4f}")
#     cm = confusion_matrix(y_test, y_pred)
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm)
#     disp.plot(cmap='Blues')
#     plt.title('Confusion Matrix: Logistic Regression')
#     plt.show()
#     # Feature importance (Random Forest)
#     rf = RandomForestClassifier(n_estimators=100, random_state=42)
#     rf.fit(X_train_balanced, y_train_balanced)
#     importances = rf.feature_importances_
#     indices = np.argsort(importances)[::-1]
#     plt.figure(figsize=(12, 6))
#     plt.title('Feature Importances (Random Forest)')
#     plt.bar(range(X.shape[1]), importances[indices], align='center')
#     plt.xticks(range(X.shape[1]), X.columns[indices], rotation=90)
#     plt.tight_layout()
#     plt.show()

# def optimize_and_train_models(X, y):
#     """
#     Optimize and train SVM and Random Forest models using Optuna
#     10-fold cross-validation is performed ONLY on the upsampled training set.
#     """
#     # Split the data
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
#     # Scale the features
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)
    
#     # Apply SMOTE to fully upsample the minority class (habitable planets)
#     print("\nApplying SMOTE to fully upsample the minority class...")
#     smote = SMOTE(sampling_strategy=1.0, random_state=42)
#     X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
#     print("\nClass distribution before SMOTE:")
#     print(pd.Series(y_train).value_counts())
#     print("\nClass distribution after SMOTE:")
#     print(pd.Series(y_train_balanced).value_counts())
#     print(f"\nAchieved ratio: {sum(y_train_balanced == 0) / sum(y_train_balanced == 1):.2f}:1")
#     plot_class_distribution_after_smote(y_train, y_train_balanced)

#     def objective_rf(trial):
#         n_estimators = trial.suggest_int('n_estimators', 50, 500)
#         max_depth = trial.suggest_int('max_depth', 3, 30)
#         min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
#         min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
#         criterion = trial.suggest_categorical('criterion', ['gini', 'entropy'])
#         rf = RandomForestClassifier(
#             n_estimators=n_estimators,
#             max_depth=max_depth,
#             min_samples_split=min_samples_split,
#             min_samples_leaf=min_samples_leaf,
#             criterion=criterion,
#             random_state=42
#         )
#         # 10-fold cross-validation ONLY on the upsampled training set
#         score = cross_val_score(rf, X_train_balanced, y_train_balanced, cv=10, scoring='f1').mean()
#         return score

#     # Optimize Random Forest
#     print("\nOptimizing Random Forest...")
#     study_rf = optuna.create_study(direction='maximize')
#     study_rf.optimize(objective_rf, n_trials=50)
#     # Train final models with best parameters
#     # best_rf_params = study_rf.best_params
#     # Train and evaluate Random Forest
#     rf = RandomForestClassifier(**study_rf.best_params, random_state=42)
#     rf.fit(X_train_balanced, y_train_balanced)
#     rf_pred = rf.predict(X_test_scaled)
#     print("\nRandom Forest Classification Report:")
#     print(classification_report(y_test, rf_pred))
#     # Plot confusion matrices
#     fig, ax = plt.subplots(1, 1, figsize=(15, 5))
#     # Random Forest Confusion Matrix
#     cm_rf = confusion_matrix(y_test, rf_pred)
#     disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf)
#     disp_rf.plot(ax=ax, cmap='Blues')
#     ax.set_title('Random Forest Confusion Matrix')
#     plt.tight_layout()
#     plt.show()
#     # Plot feature importance for Random Forest
#     importances = rf.feature_importances_
#     indices = np.argsort(importances)[::-1]
#     plt.figure(figsize=(12, 6))
#     plt.title('Feature Importances (Random Forest)')
#     plt.bar(range(X.shape[1]), importances[indices], align='center')
#     plt.xticks(range(X.shape[1]), X.columns[indices], rotation=90)
#     plt.tight_layout()
#     plt.show()

# if __name__ == "__main__":
#     print("Initial Data Overview:")
#     print(df.head())
#     X, y = preprocess_data(df)
#     print("\nPreprocessed Data Overview:")
#     print(X.head())
#     plot_histograms(X)
#     plot_boxplot(X)
#     plot_class_distribution(y)
#     plot_mass_radius(df)
#     plot_correlation_heatmap(X)
#     plot_pairplot(X, y)
#     plot_scatter_matrix(X)
#     plot_lda_pca(X, y)
#     run_model(X, y)
#     # optimize_and_train_models(X, y) 