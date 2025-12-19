import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ============================================================================
# STEP 1: PREPARE YOUR DATA
# ============================================================================
# Assuming you already have:
# X: your seismic windows (shape: [n_samples, window_size])
# y: your labels (0=normal background noise, 1=seismic event)

print("="*70)
print("DATA PREPARATION")
print("="*70)

# Create balanced dataset for training (90% normal, 10% anomaly)
def create_balanced_dataset(X, y, normal_ratio=0.9, random_state=42):
    """
    Create balanced dataset by keeping all normal samples 
    and undersampling anomalies
    """
    normal_mask = (y == 0)
    anomaly_mask = (y == 1)
    
    X_normal = X[normal_mask]
    y_normal = y[normal_mask]
    X_anomaly = X[anomaly_mask]
    y_anomaly = y[anomaly_mask]
    
    n_normal = len(y_normal)
    n_anomaly_needed = int(n_normal * (1 - normal_ratio) / normal_ratio)
    
    print(f"Normal samples: {n_normal}")
    print(f"Anomaly samples available: {len(y_anomaly)}")
    print(f"Anomaly samples needed for {normal_ratio:.0%} ratio: {n_anomaly_needed}")
    
    # Undersample anomalies
    np.random.seed(random_state)
    sampled_indices = np.random.choice(
        len(y_anomaly), 
        size=min(n_anomaly_needed, len(y_anomaly)), 
        replace=False
    )
    
    X_anomaly_sampled = X_anomaly[sampled_indices]
    y_anomaly_sampled = y_anomaly[sampled_indices]
    
    # Combine
    X_balanced = np.vstack([X_normal, X_anomaly_sampled])
    y_balanced = np.concatenate([y_normal, y_anomaly_sampled])
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(y_balanced))
    X_balanced = X_balanced[shuffle_idx]
    y_balanced = y_balanced[shuffle_idx]
    
    print(f"\nFinal balanced dataset:")
    print(f"  Total: {len(y_balanced)}")
    print(f"  Normal: {np.sum(y_balanced==0)} ({np.sum(y_balanced==0)/len(y_balanced):.2%})")
    print(f"  Anomaly: {np.sum(y_balanced==1)} ({np.sum(y_balanced==1)/len(y_balanced):.2%})")
    
    return X_balanced, y_balanced

# Create balanced training set
X_balanced, y_balanced = create_balanced_dataset(X, y, normal_ratio=0.9)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, 
    test_size=0.2, 
    random_state=21, 
    stratify=y_balanced
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"  Normal: {np.sum(y_train==0)} ({np.sum(y_train==0)/len(y_train):.2%})")
print(f"  Anomaly: {np.sum(y_train==1)} ({np.sum(y_train==1)/len(y_train):.2%})")

print(f"\nTest set: {len(X_test)} samples")
print(f"  Normal: {np.sum(y_test==0)} ({np.sum(y_test==0)/len(y_test):.2%})")
print(f"  Anomaly: {np.sum(y_test==1)} ({np.sum(y_test==1)/len(y_test):.2%})")

# ============================================================================
# STEP 2: NORMALIZE DATA
# ============================================================================

print("\n" + "="*70)
print("NORMALIZATION")
print("="*70)

scaler = MinMaxScaler(feature_range=(0, 1))
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training data range: [{X_train_scaled.min():.4f}, {X_train_scaled.max():.4f}]")
print(f"Test data range: [{X_test_scaled.min():.4f}, {X_test_scaled.max():.4f}]")

# ============================================================================
# STEP 3: BUILD SUPERVISED CLASSIFICATION MODEL
# ============================================================================

print("\n" + "="*70)
print("MODEL ARCHITECTURE")
print("="*70)

# Calculate class weights to handle any remaining imbalance
n_normal = np.sum(y_train == 0)
n_anomaly = np.sum(y_train == 1)
total = len(y_train)

weight_for_0 = (1 / n_normal) * (total / 2.0)
weight_for_1 = (1 / n_anomaly) * (total / 2.0)
class_weight = {0: weight_for_0, 1: weight_for_1}

print(f"Class weights: Normal={weight_for_0:.4f}, Anomaly={weight_for_1:.4f}")

# Build model
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    BatchNormalization(),
    Dropout(0.3),
    
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    
    Dense(16, activation='relu'),
    Dropout(0.2),
    
    Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc')
    ]
)

model.summary()

# ============================================================================
# STEP 4: TRAIN THE MODEL
# ============================================================================

print("\n" + "="*70)
print("TRAINING")
print("="*70)

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=0.00001,
    verbose=1
)

# Train
history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=256,
    validation_split=0.2,
    class_weight=class_weight,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# ============================================================================
# STEP 5: EVALUATE ON TEST SET
# ============================================================================

print("\n" + "="*70)
print("EVALUATION ON TEST SET")
print("="*70)

# Get predictions
y_pred_proba = model.predict(X_test_scaled).flatten()
y_pred = (y_pred_proba > 0.5).astype(int)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Seismic Event']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print(f"\nTrue Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")

# Additional metrics
tn, fp, fn, tp = cm.ravel()
print(f"\nAdditional Metrics:")
print(f"Sensitivity (Recall): {tp/(tp+fn):.4f}")
print(f"Specificity: {tn/(tn+fp):.4f}")
print(f"False Positive Rate: {fp/(fp+tn):.4f}")
print(f"False Negative Rate: {fn/(fn+tp):.4f}")

# ROC-AUC
auc_score = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC Score: {auc_score:.4f}")

# ============================================================================
# STEP 6: VISUALIZATIONS
# ============================================================================

# Plot 1: Training history
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Loss
axes[0, 0].plot(history.history['loss'], label='Training Loss')
axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Model Loss')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Accuracy
axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Model Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Precision
axes[1, 0].plot(history.history['precision'], label='Training Precision')
axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].set_title('Model Precision')
axes[1, 0].legend()
axes[1, 0].grid(True)

# Recall
axes[1, 1].plot(history.history['recall'], label='Training Recall')
axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Recall')
axes[1, 1].set_title('Model Recall')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()

# Plot 2: ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()

# Plot 3: Prediction probability distribution
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(y_pred_proba[y_test == 0], bins=50, alpha=0.7, label='Normal', color='blue')
plt.hist(y_pred_proba[y_test == 1], bins=50, alpha=0.7, label='Seismic Event', color='red')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.title('Distribution of Predicted Probabilities')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(range(len(y_pred_proba)), y_pred_proba, 
           c=y_test, cmap='coolwarm', alpha=0.5, s=1)
plt.axhline(y=0.5, color='green', linestyle='--', linewidth=2, label='Threshold = 0.5')
plt.xlabel('Sample Index')
plt.ylabel('Predicted Probability')
plt.title('Predicted Probabilities vs True Labels')
plt.colorbar(label='True Label (0=Normal, 1=Event)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Plot 4: Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Normal', 'Seismic Event'])
plt.yticks(tick_marks, ['Normal', 'Seismic Event'])

# Add text annotations
thresh = cm.max() / 2.
for i, j in np.ndindex(cm.shape):
    plt.text(j, i, format(cm[i, j], 'd'),
            ha="center", va="center",
            color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()

# ============================================================================
# STEP 7: FUNCTION TO PREDICT ON NEW DATA
# ============================================================================

def predict_seismic_events(model, new_data, scaler, threshold=0.5):
    """
    Predict seismic events in new data
    
    Args:
        model: trained classifier
        new_data: raw seismic windows (shape: [n_samples, window_size])
        scaler: fitted MinMaxScaler
        threshold: probability threshold for classification (default: 0.5)
    
    Returns:
        predictions: binary predictions (0=normal, 1=event)
        probabilities: prediction probabilities
    """
    # Normalize
    data_scaled = scaler.transform(new_data)
    
    # Predict
    probabilities = model.predict(data_scaled, verbose=0).flatten()
    predictions = (probabilities > threshold).astype(int)
    
    return predictions, probabilities

print("\n" + "="*70)
print("MODEL READY FOR DEPLOYMENT")
print("="*70)
print("\nTo predict on new data, use:")
print("predictions, probabilities = predict_seismic_events(model, new_data, scaler)")
print("\nYou can adjust the threshold for different sensitivity:")
print("predictions, probabilities = predict_seismic_events(model, new_data, scaler, threshold=0.3)")
print("  - Lower threshold (e.g., 0.3): More sensitive, catches more events but more false alarms")
print("  - Higher threshold (e.g., 0.7): Less sensitive, fewer false alarms but might miss events")

# ============================================================================
# STEP 8: EXAMPLE - PREDICT ON NEW DATA
# ============================================================================

print("\n" + "="*70)
print("EXAMPLE: PREDICTING ON NEW DATA")
print("="*70)

# Simulate new data (in practice, this would be your real new seismic data)
# Take some samples from the original data that weren't in train/test
remaining_indices = np.setdiff1d(np.arange(len(X)), 
                                 np.concatenate([np.where(y_balanced)[0]]))[:100]
new_data = X[remaining_indices]
new_labels = y[remaining_indices]

# Predict
predictions, probabilities = predict_seismic_events(model, new_data, scaler, threshold=0.5)

# Show results
print(f"\nPredicted on {len(new_data)} new samples:")
print(f"  Detected as Normal: {np.sum(predictions==0)} ({np.sum(predictions==0)/len(predictions):.2%})")
print(f"  Detected as Seismic Event: {np.sum(predictions==1)} ({np.sum(predictions==1)/len(predictions):.2%})")

if len(new_labels) > 0:
    accuracy = np.mean(predictions == new_labels)
    print(f"\nAccuracy on new data: {accuracy:.4f}")
    
    print("\nFirst 10 predictions:")
    for i in range(min(10, len(predictions))):
        status = "Event" if predictions[i] == 1 else "Normal"
        true_status = "Event" if new_labels[i] == 1 else "Normal"
        correct = "✓" if predictions[i] == new_labels[i] else "✗"
        print(f"  Sample {i}: Predicted={status:8s} (prob={probabilities[i]:.4f}), "
              f"True={true_status:8s} {correct}")

print("\n" + "="*70)
print("COMPLETE!")
print("="*70)
