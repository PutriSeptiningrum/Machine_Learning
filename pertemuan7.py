import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, f1_score, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# === 1. LOAD DATA ===
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Standarisasi
sc = StandardScaler()
Xs = sc.fit_transform(X)

# Split data (70/15/15)
X_train, X_temp, y_train, y_temp = train_test_split(Xs, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
print(X_train.shape, X_val.shape, X_test.shape)

# === 2. ARSITEKTUR MODEL (Eksperimen dengan neuron & optimizer) ===
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

optimizer = keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
# ganti Adam ke SGD utk eksperimen; kamu bisa coba Adam(1e-3) juga

model.compile(
    optimizer=optimizer,
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="AUC")]
)

model.summary()

# === 3. TRAINING ===
es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[es],
    verbose=1
)

# === 4. EVALUASI ===
loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
print(f"Test Accuracy: {acc:.3f} | F1: {f1:.3f} | ROC-AUC: {roc_auc:.3f}")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3))

# === 5. VISUALISASI ===
# Learning Curve
plt.figure(figsize=(6,4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Learning Curve")
plt.legend()
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=120)
plt.close()

# Confusion Matrix plot
plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0,1],[0,1],'--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=120)
plt.close()

print("✅ Grafik dan hasil evaluasi tersimpan (learning_curve.png, confusion_matrix.png, roc_curve.png)")
