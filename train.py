import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
df = pd.read_csv(os.path.join(DATA_DIR, 'merged_features.csv'))

# Features & labels
X = df.drop(['user', 'is_red_team'], axis=1)
y_true = df['is_red_team']

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 1. Isolation Forest
# =========================
iso = IsolationForest(contamination=0.1, random_state=42)
iso.fit(X_scaled)
iso_scores = -iso.score_samples(X_scaled)
joblib.dump(iso, os.path.join(MODEL_DIR, 'isolation_forest.pkl'))

# =========================
# 2. One-Class SVM
# =========================
svm = OneClassSVM(nu=0.1, kernel='rbf', gamma='scale')
svm.fit(X_scaled)
svm_scores = -svm.decision_function(X_scaled)
joblib.dump(svm, os.path.join(MODEL_DIR, 'oneclass_svm.pkl'))

# =========================
# 3. Autoencoder (MLP)
# =========================
auto = MLPRegressor(hidden_layer_sizes=(8,4,8), max_iter=1000, random_state=42)
auto.fit(X_scaled, X_scaled)
auto_recon = np.mean((X_scaled - auto.predict(X_scaled))**2, axis=1)
joblib.dump(auto, os.path.join(MODEL_DIR, 'autoencoder.pkl'))

# =========================
# Save anomaly scores
# =========================
scores = pd.DataFrame({
    'user': df['user'],
    'is_red_team': y_true,
    'isolation_forest': iso_scores,
    'oneclass_svm': svm_scores,
    'autoencoder': auto_recon
})

scores.to_csv(os.path.join(DATA_DIR, 'anomaly_scores.csv'), index=False)

# =========================
# Model Evaluation
# =========================

def get_predictions(scores):
    threshold = np.percentile(scores, 90)  # top 10% anomalies
    return (scores >= threshold).astype(int)

def evaluate(y_true, y_pred, scores):
    return {
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, scores)
    }

# Predictions
iso_pred = get_predictions(iso_scores)
svm_pred = get_predictions(svm_scores)
auto_pred = get_predictions(auto_recon)

# Evaluate
results = {
    "Isolation Forest": evaluate(y_true, iso_pred, iso_scores),
    "One-Class SVM": evaluate(y_true, svm_pred, svm_scores),
    "Autoencoder": evaluate(y_true, auto_pred, auto_recon)
}

results_df = pd.DataFrame(results).T

# Save comparison
results_df.to_csv(os.path.join(DATA_DIR, "model_comparison.csv"))

# Print output
print("\n📊 MODEL COMPARISON:\n")
print(results_df)

