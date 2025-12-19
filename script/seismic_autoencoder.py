import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense

# ============================================================================
# STEP 1: CREATE REALISTIC SEISMIC DATA WITH TIME WINDOWS
# ============================================================================

n_samples = 1000
window_size = 50  # 50 time steps per window

np.random.seed(42)
data = []
labels = []

print("Generating synthetic seismic data...")
for i in range(n_samples):
    if np.random.rand() > 0.1:  # 90% normal
        # Normal: low amplitude background noise
        window = np.random.randn(window_size) * 0.1
        label = 0
    else:  # 10% anomaly
        # Anomaly: seismic event with high amplitude spike
        window = np.random.randn(window_size) * 0.1
        event_start = np.random.randint(10, 40)
        window[event_start:event_start+10] += np.random.randn(10) * 2.0
        label = 1
    
    data.append(window)
    labels.append(label)

X = np.array(data)  # Shape: (1000, 50)
y = np.array(labels)

print(f"Data shape: {X.shape}")
print(f"Normal samples: {(y==0).sum()}, Anomalous samples: {(y==1).sum()}")

# ============================================================================
# STEP 2: SPLIT AND NORMALIZE DATA
# ============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=21, stratify=y
)

# Normalize to [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Only transform, don't fit!

# Filter for normal data (y=0) - we only train on normal data!
normal_train_data = X_train_scaled[y_train == 0]
normal_test_data = X_test_scaled[y_test == 0]
anomalous_test_data = X_test_scaled[y_test == 1]

print(f"\nTraining set (normal only): {normal_train_data.shape}")
print(f"Test set (normal): {normal_test_data.shape}")
print(f"Test set (anomalous): {anomalous_test_data.shape}")

# ============================================================================
# STEP 3: DEFINE AUTOENCODER MODEL
# ============================================================================

class AnomalyDetector(Model):
    def __init__(self, input_dim):
        super(AnomalyDetector, self).__init__()
        self.encoder = tf.keras.Sequential([
            Dense(32, activation="relu"),
            Dense(16, activation="relu"),
            Dense(8, activation="relu")])
        
        self.decoder = tf.keras.Sequential([
            Dense(16, activation="relu"),
            Dense(32, activation="relu"),
            Dense(input_dim, activation="sigmoid")])
    
    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# ============================================================================
# STEP 4: TRAIN THE AUTOENCODER (ON NORMAL DATA ONLY)
# ============================================================================

print("\n" + "="*60)
print("TRAINING AUTOENCODER ON NORMAL DATA")
print("="*60)

autoencoder = AnomalyDetector(input_dim=X_train_scaled.shape[1])
autoencoder.compile(optimizer='adam', loss='mae')

history = autoencoder.fit(
    normal_train_data, normal_train_data,  # Train to reconstruct itself
    epochs=50,
    batch_size=32,
    validation_data=(normal_test_data, normal_test_data),
    shuffle=True,
    verbose=1
)

# Plot training history
plt.figure(figsize=(10, 4))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MAE)')
plt.legend()
plt.title('Autoencoder Training History')
plt.grid(True)
plt.show()

# ============================================================================
# STEP 5: CALCULATE RECONSTRUCTION ERRORS
# ============================================================================

print("\n" + "="*60)
print("CALCULATING RECONSTRUCTION ERRORS")
print("="*60)

# Get reconstructions
normal_reconstructions = autoencoder.predict(normal_test_data)
anomalous_reconstructions = autoencoder.predict(anomalous_test_data)

# Calculate reconstruction error (MAE per sample)
normal_errors = tf.keras.losses.mae(normal_reconstructions, normal_test_data).numpy()
anomalous_errors = tf.keras.losses.mae(anomalous_reconstructions, anomalous_test_data).numpy()

print(f"Normal reconstruction error (mean ± std): {np.mean(normal_errors):.4f} ± {np.std(normal_errors):.4f}")
print(f"Anomalous reconstruction error (mean ± std): {np.mean(anomalous_errors):.4f} ± {np.std(anomalous_errors):.4f}")

# ============================================================================
# STEP 6: SET THRESHOLD AND VISUALIZE
# ============================================================================

# Set threshold: mean + 2*std of normal errors
threshold = np.mean(normal_errors) + 2 * np.std(normal_errors)
print(f"\nSelected Threshold: {threshold:.4f}")

# Visualize error distributions
plt.figure(figsize=(12, 4))
plt.hist(normal_errors, bins=50, alpha=0.7, label='Normal', color='blue')
plt.hist(anomalous_errors, bins=50, alpha=0.7, label='Anomalous', color='red')
plt.axvline(x=threshold, color='green', linestyle='--', linewidth=2, label='Threshold')
plt.xlabel('Reconstruction Error')
plt.ylabel('Frequency')
plt.legend()
plt.title('Reconstruction Error Distribution')
plt.grid(True)
plt.show()

# ============================================================================
# STEP 7: PREDICTION FUNCTION
# ============================================================================

def predict_anomaly(autoencoder, data, threshold):
    """
    Predict anomalies based on reconstruction error
    
    Args:
        autoencoder: trained model
        data: normalized data to predict
        threshold: reconstruction error threshold
    
    Returns:
        predictions: 0 for normal, 1 for anomaly
        errors: reconstruction errors for each sample
    """
    reconstructions = autoencoder.predict(data, verbose=0)
    errors = tf.keras.losses.mae(reconstructions, data).numpy()
    predictions = (errors > threshold).astype(int)
    return predictions, errors

# ============================================================================
# STEP 8: EVALUATE ON TEST SET
# ============================================================================

print("\n" + "="*60)
print("EVALUATING ON TEST SET")
print("="*60)

# Combine normal and anomalous test data
all_test_data = np.vstack([normal_test_data, anomalous_test_data])
all_test_labels = np.concatenate([
    np.zeros(len(normal_test_data)), 
    np.ones(len(anomalous_test_data))
])

# Make predictions
predictions, errors = predict_anomaly(autoencoder, all_test_data, threshold)

# Evaluation metrics
print("\nClassification Report:")
print(classification_report(all_test_labels, predictions, 
                          target_names=['Normal', 'Anomaly']))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_test_labels, predictions)
print(cm)
print(f"\nTrue Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")

# Visualize predictions
plt.figure(figsize=(14, 5))
plt.plot(errors[:len(normal_test_data)], 'bo', label='Normal', alpha=0.6, markersize=4)
plt.plot(range(len(normal_test_data), len(errors)), 
         errors[len(normal_test_data):], 'ro', label='Anomaly', alpha=0.6, markersize=4)
plt.axhline(y=threshold, color='g', linestyle='--', linewidth=2, label='Threshold')
plt.xlabel('Sample Index')
plt.ylabel('Reconstruction Error')
plt.legend()
plt.title('Reconstruction Errors vs Threshold')
plt.grid(True)
plt.show()

# ============================================================================
# STEP 9: FUNCTION TO DETECT ANOMALIES IN NEW DATA
# ============================================================================

def detect_seismic_anomalies(autoencoder, new_data, scaler, threshold):
    """
    Detect anomalies in new seismic data
    
    Args:
        autoencoder: trained model
        new_data: raw data to analyze (shape: [n_samples, window_size])
        scaler: fitted MinMaxScaler
        threshold: reconstruction error threshold
    
    Returns:
        predictions: 0=normal, 1=anomaly
        errors: reconstruction errors
        confidence: distance from threshold (normalized)
    """
    # Normalize new data
    data_scaled = scaler.transform(new_data)
    
    # Get predictions
    predictions, errors = predict_anomaly(autoencoder, data_scaled, threshold)
    
    # Calculate confidence (distance from threshold)
    confidence = np.abs(errors - threshold) / threshold
    
    return predictions, errors, confidence

# ============================================================================
# STEP 10: EXAMPLE - PREDICT ON NEW DATA
# ============================================================================

print("\n" + "="*60)
print("EXAMPLE: PREDICTING ON NEW DATA")
print("="*60)

# Generate some new test samples
new_normal = np.random.randn(5, window_size) * 0.1
new_anomaly = np.random.randn(5, window_size) * 0.1
for i in range(5):
    event_start = np.random.randint(10, 40)
    new_anomaly[i, event_start:event_start+10] += np.random.randn(10) * 2.0

new_data = np.vstack([new_normal, new_anomaly])
new_labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Detect anomalies
predictions, errors, confidence = detect_seismic_anomalies(
    autoencoder, new_data, scaler, threshold
)

print("\nPredictions on new data:")
for i, (pred, err, conf, true_label) in enumerate(zip(predictions, errors, confidence, new_labels)):
    status = "ANOMALY" if pred == 1 else "Normal"
    correct = "✓" if pred == true_label else "✗"
    print(f"Sample {i}: {status:8s} (error={err:.4f}, confidence={conf:.2f}) {correct}")

print("\n" + "="*60)
print("DONE! Model is ready for deployment.")
print("="*60)
