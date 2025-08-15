# Healthcare AI Weekly - XAI for Time Series Analysis
# Explainable AI for Medical Signal Analysis using SHAP
# A practical guide for healthcare professionals

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import shap

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

def generate_synthetic_medical_timeseries(n_samples=1000, n_timepoints=100, n_features=5):
    """
    Generate synthetic medical time series data resembling ECG, EEG, or vital signs

    Parameters:
    - n_samples: Number of patients/episodes
    - n_timepoints: Length of time series (e.g., seconds, minutes)
    - n_features: Number of features (e.g., heart rate, blood pressure, temperature)

    Returns:
    - X: Time series data (n_samples, n_features * n_timepoints)
    - y: Binary outcome (0: normal, 1: abnormal/critical)
    """
    np.random.seed(42)

    # Generate base time series patterns
    time = np.linspace(0, 10, n_timepoints)
    X = np.zeros((n_samples, n_features, n_timepoints))
    y = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        # Create different patterns for normal vs abnormal cases
        if i < n_samples // 2:  # Normal cases
            # Feature 1: Heart rate (normal rhythm)
            X[i, 0] = 70 + 10 * np.sin(0.8 * time) + np.random.normal(0, 2, n_timepoints)
            # Feature 2: Blood pressure systolic
            X[i, 1] = 120 + 5 * np.sin(0.5 * time) + np.random.normal(0, 3, n_timepoints)
            # Feature 3: Temperature
            X[i, 2] = 36.5 + 0.5 * np.sin(0.3 * time) + np.random.normal(0, 0.2, n_timepoints)
            # Feature 4: Respiratory rate
            X[i, 3] = 16 + 2 * np.sin(0.6 * time) + np.random.normal(0, 1, n_timepoints)
            # Feature 5: SpO2 (oxygen saturation)
            X[i, 4] = 98 + 1 * np.sin(0.4 * time) + np.random.normal(0, 0.5, n_timepoints)
            y[i] = 0  # Normal
        else:  # Abnormal cases
            anomaly_start = np.random.randint(20, 80)
            anomaly_duration = np.random.randint(10, 30)

            # Feature 1: Heart rate (arrhythmia)
            X[i, 0] = 70 + 10 * np.sin(0.8 * time) + np.random.normal(0, 2, n_timepoints)
            X[i, 0, anomaly_start:anomaly_start+anomaly_duration] *= 1.5  # Tachycardia
            # Feature 2: Blood pressure (hypertension)
            X[i, 1] = 120 + 5 * np.sin(0.5 * time) + np.random.normal(0, 3, n_timepoints)
            X[i, 1, anomaly_start:anomaly_start+anomaly_duration] += 40  # Spike
            # Feature 3: Temperature (fever)
            X[i, 2] = 36.5 + 0.5 * np.sin(0.3 * time) + np.random.normal(0, 0.2, n_timepoints)
            X[i, 2, anomaly_start:anomaly_start+anomaly_duration] += 2.5  # Fever
            # Feature 4: Respiratory rate (tachypnea)
            X[i, 3] = 16 + 2 * np.sin(0.6 * time) + np.random.normal(0, 1, n_timepoints)
            X[i, 3, anomaly_start:anomaly_start+anomaly_duration] *= 1.8
            # Feature 5: SpO2 (hypoxemia)
            X[i, 4] = 98 + 1 * np.sin(0.4 * time) + np.random.normal(0, 0.5, n_timepoints)
            X[i, 4, anomaly_start:anomaly_start+anomaly_duration] -= 8  # Desaturation
            y[i] = 1  # Abnormal

    # Reshape for sklearn (flatten time dimension)
    X_flat = X.reshape(n_samples, -1)
    return X_flat, y, X

def create_feature_names(n_features=5, n_timepoints=100):
    """Create meaningful feature names for medical time series"""
    feature_names = ['HeartRate', 'BloodPressure', 'Temperature', 'RespRate', 'SpO2']
    all_feature_names = []
    for feat in feature_names[:n_features]:
        for t in range(n_timepoints):
            all_feature_names.append(f"{feat}_t{t}")
    return all_feature_names

def explain_time_series_prediction(model, X_test, feature_names, sample_idx=0, top_k=20):
    """
    Generate SHAP explanations for time series predictions

    Parameters:
    - model: Trained ML model
    - X_test: Test data
    - feature_names: List of feature names
    - sample_idx: Index of sample to explain
    - top_k: Number of top features to visualize
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:100])

    if isinstance(shap_values, list) and len(shap_values) == 2:  # Binary classification
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    # Waterfall plot for a single prediction
    print(f"\n=== Explaining Prediction for Sample {sample_idx} ===")
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_vals[sample_idx],
            base_values=explainer.expected_value[1] if isinstance(shap_values, list) else explainer.expected_value,
            data=X_test[sample_idx],
            feature_names=feature_names
        ),
        max_display=top_k,
        show=False
    )
    plt.title(f"SHAP Waterfall Plot - Sample {sample_idx}")
    plt.tight_layout()
    plt.show()

    # Time-based feature importance
    print("\n=== Time-based Feature Importance ===")
    plot_temporal_feature_importance(shap_vals, feature_names, n_features=5, n_timepoints=100)

    # SHAP summary plot
    print("\n=== SHAP Summary Plot ===")
    shap.summary_plot(
        shap_vals,
        X_test[:100],
        feature_names=feature_names,
        max_display=top_k,
        show=False
    )
    plt.title("SHAP Summary Plot - Top Contributing Features")
    plt.tight_layout()
    plt.show()

    return shap_vals

def plot_temporal_feature_importance(shap_vals, feature_names, n_features=5, n_timepoints=100):
    """
    Plot feature importance across time for time series data
    """
    n_samples = shap_vals.shape[0]
    reshaped = shap_vals.reshape(n_samples, n_features, n_timepoints)
    mean_abs = np.mean(np.abs(reshaped), axis=0)

    fig, axes = plt.subplots(n_features, 1, figsize=(12, 8), sharex=True)
    labels = ['Heart Rate', 'Blood Pressure', 'Temperature', 'Resp Rate', 'SpO2']
    colors = plt.cm.Set3(np.linspace(0, 1, n_features))

    for i in range(n_features):
        axes[i].plot(mean_abs[i], color=colors[i], linewidth=2)
        axes[i].set_ylabel(f"{labels[i]}\nSHAP Importance")
        axes[i].grid(True, alpha=0.3)
        peaks = np.where(mean_abs[i] > np.percentile(mean_abs[i], 90))[0]
        axes[i].scatter(peaks, mean_abs[i][peaks], color='red', s=30, alpha=0.7)

    axes[-1].set_xlabel("Time Steps")
    plt.suptitle("Feature Importance Over Time (Mean |SHAP| Values)", fontsize=14)
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function demonstrating XAI for medical time series
    """
    print("🏥 Healthcare AI Weekly - Explainable AI for Medical Time Series")
    print("=" * 60)

    # Step 1: Generate data
    print("\n📊 Step 1: Generating synthetic medical time series data...")
    X, y, _ = generate_synthetic_medical_timeseries(n_samples=500, n_timepoints=100, n_features=5)
    print(f"Data shape: {X.shape}")
    print(f"Target distribution: Normal={np.sum(y==0)}, Abnormal={np.sum(y==1)}")

    # Step 2: Feature names
    feature_names = create_feature_names(n_features=5, n_timepoints=100)

    # Step 3: Train/test split
    print("\n🔄 Step 2: Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Step 4: Train model
    print("\n🤖 Step 3: Training Random Forest classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Step 5: Evaluate model
    print("\n📈 Step 4: Model evaluation...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Abnormal']))

    # Step 6: SHAP explanations
    print("\n🔍 Step 5: Generating SHAP explanations...")
    shap_vals = explain_time_series_prediction(model, X_test, feature_names, sample_idx=0, top_k=15)

    # Step 7: Clinical insights
    print("\n🩺 Clinical Insights:")
    print("=" * 30)
    print("• SHAP values help identify which vital signs contribute most to predictions")
    print("• Temporal patterns reveal critical time windows for intervention")
    print("• Feature importance can guide clinician attention to key measurements")
    print("• Explainability builds trust in AI-assisted clinical decision making")

    print("\n✅ XAI analysis complete! Ready for clinical implementation.")
    return model, shap_vals

if __name__ == "__main__":
    model, shap_vals = main()
