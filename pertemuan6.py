import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import joblib
import seaborn as sns


# === 1. Load Dataset ===
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Split: 70% train, 15% val, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)
print(X_train.shape, X_val.shape, X_test.shape)

# === 2. Preprocessing Pipeline ===
num_cols = X_train.select_dtypes(include="number").columns
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols)
])

# === 3. Baseline Model ===
rf_baseline = RandomForestClassifier(
    n_estimators=100, random_state=42, class_weight="balanced"
)
pipe_baseline = Pipeline([("pre", pre), ("clf", rf_baseline)])
pipe_baseline.fit(X_train, y_train)
y_val_pred = pipe_baseline.predict(X_val)

print("\n=== BASELINE (RandomForest) ===")
print("F1(val):", f1_score(y_val, y_val_pred, average="macro"))
print("Precision:", precision_score(y_val, y_val_pred))
print("Recall:", recall_score(y_val, y_val_pred))
print(classification_report(y_val, y_val_pred, digits=3))

# === 4. Cross Validation (5-Fold) ===
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe_baseline, X_train, y_train, cv=skf, scoring="f1_macro")
print(f"CV F1-macro: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# === 5. Hyperparameter Tuning (GridSearchCV) ===
param_grid = {
    "clf__max_depth": [None, 10, 20, 30],
    "clf__min_samples_split": [2, 5, 10]
}
gs = GridSearchCV(pipe_baseline, param_grid, cv=skf, scoring="f1_macro", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)

print("\n=== MODEL TUNING ===")
print("Best params:", gs.best_params_)
best_model = gs.best_estimator_
y_val_best = best_model.predict(X_val)

print("Best RF — F1(val):", f1_score(y_val, y_val_best, average="macro"))
print("Precision:", precision_score(y_val, y_val_best))
print("Recall:", recall_score(y_val, y_val_best))

# === 6. Evaluasi di Test Set ===
final_model = best_model
y_test_pred = final_model.predict(X_test)

print("\n=== EVALUASI TEST SET ===")
print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print("Precision:", precision_score(y_test, y_test_pred))
print("Recall:", recall_score(y_test, y_test_pred))
print(classification_report(y_test, y_test_pred, digits=3))

# ROC-AUC (kalau ada proba)
if hasattr(final_model, "predict_proba"):
    y_proba = final_model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print("ROC-AUC(test):", auc)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC={auc:.2f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Test Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=120)

    # Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Test Set")
    plt.tight_layout()
    plt.savefig("pr_curve.png", dpi=120)

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix — Test Set")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("conf_matrix.png", dpi=120)
plt.close()

# === 7. Feature Importance ===
importances = final_model.named_steps["clf"].feature_importances_
feature_names = final_model.named_steps["pre"].get_feature_names_out()
feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

print("\n=== FEATURE IMPORTANCE (Top 3) ===")
for name, val in feat_imp[:3]:
    print(f"{name}: {val:.4f}")

print("\nImplikasi:")
print("1️⃣ Fitur dengan importance tertinggi paling berpengaruh terhadap prediksi kelulusan.")
print("2️⃣ Jika 'IPK_x_Study' tinggi → kemungkinan lulus meningkat.")
print("3️⃣ 'Rasio_Absensi' yang rendah bisa menurunkan peluang lulus karena menunjukkan ketidakhadiran.")

# === 8. Save Model ===
joblib.dump(final_model, "rf_model.pkl")
print("\nModel disimpan sebagai rf_model.pkl")

# === 9. Tes Prediksi Sekali Jalan ===
sample = pd.DataFrame([{
    "IPK": 3.4,
    "Jumlah_Absensi": 4,
    "Waktu_Belajar_Jam": 7,
    "Rasio_Absensi": 4/14,
    "IPK_x_Study": 3.4*7
}])
print("\nPrediksi sample:", int(final_model.predict(sample)[0]))
