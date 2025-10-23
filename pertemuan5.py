# pertemuan5_fixed.py
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# 1. Load data
df = pd.read_csv("processed_kelulusan.csv")

# 2. Split X / y
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# If stratify fails on extremely small classes, remove stratify or ensure classes >=2 each.
# Here we attempt stratify; if it raises, fallback to non-stratified split.
try:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )
except ValueError as e:
    print("Warning: stratify failed:", e)
    print("Falling back to non-stratified split.")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

print("Shapes (train, val, test):", X_train.shape, X_val.shape, X_test.shape)
print("Class counts (train):\n", y_train.value_counts())
print("Class counts (val):\n", y_val.value_counts())
print("Class counts (test):\n", y_test.value_counts())

# 3. Preprocessing pipeline
num_cols = X_train.select_dtypes(include="number").columns.tolist()

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
], remainder="drop")

# 4. Baseline: Logistic Regression pipeline
pipe_lr = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])

# Fit baseline
pipe_lr.fit(X_train, y_train)

# Evaluate baseline on validation set
y_val_pred_lr = pipe_lr.predict(X_val)
lr_f1_val = f1_score(y_val, y_val_pred_lr, average="macro")
print("\nBaseline (LogReg) F1(val):", lr_f1_val)
print(classification_report(y_val, y_val_pred_lr, digits=3))

# Optional: cross-validated score on training (to check overfit) - cv=3 or less if data small
cv_splits = 3
if min(y_train.value_counts()) < cv_splits:
    cv_splits = max(2, min(y_train.value_counts()))
skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
cv_lr = cross_val_score(pipe_lr, X_train, y_train, cv=skf, scoring="f1_macro")
print("Baseline CV (f1_macro) on train: mean={:.3f}, std={:.3f}".format(cv_lr.mean(), cv_lr.std()))

# 5. Model alternatif: Random Forest with GridSearchCV
pipe_rf = Pipeline([
    ("pre", pre),
    ("clf", RandomForestClassifier(class_weight="balanced", random_state=42))
])

param_grid = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [None, 5, 10],
    "clf__max_features": ["sqrt", "log2"]
}

# use StratifiedKFold with safe n_splits
cv_splits = 3
if min(y_train.value_counts()) < cv_splits:
    cv_splits = max(2, min(y_train.value_counts()))
skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

gs_rf = GridSearchCV(pipe_rf, param_grid, scoring="f1_macro", cv=skf, n_jobs=-1, verbose=0, refit=True)
gs_rf.fit(X_train, y_train)

print("\nRandomForest GridSearch best params:", gs_rf.best_params_)
print("RandomForest best CV f1_macro:", gs_rf.best_score_)

# Evaluate best RF on validation
best_rf = gs_rf.best_estimator_
y_val_pred_rf = best_rf.predict(X_val)
rf_f1_val = f1_score(y_val, y_val_pred_rf, average="macro")
print("RandomForest F1(val):", rf_f1_val)
print(classification_report(y_val, y_val_pred_rf, digits=3))

# 6. Pilih final model berdasarkan F1 (val) — fair comparison
if rf_f1_val > lr_f1_val:
    final_model = best_rf
    chosen = "RandomForest (tuned)"
    chosen_val_f1 = rf_f1_val
else:
    final_model = pipe_lr
    chosen = "LogisticRegression (baseline)"
    chosen_val_f1 = lr_f1_val

print(f"\nSelected final model: {chosen} with F1(val) = {chosen_val_f1:.3f}")

# 7. Evaluasi akhir pada test set
y_test_pred = final_model.predict(X_test)
test_f1 = f1_score(y_test, y_test_pred, average="macro")
print("\n=== Final Evaluation on TEST SET ===")
print("F1(test):", test_f1)
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

# ROC-AUC jika predict_proba tersedia
if hasattr(final_model, "predict_proba"):
    try:
        y_test_proba = final_model.predict_proba(X_test)[:, 1]
        # If all true labels same or not enough pos/neg, roc_auc_score may fail
        if len(set(y_test)) > 1:
            print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
            fpr, tpr, _ = roc_curve(y_test, y_test_proba)
            plt.figure(); plt.plot(fpr, tpr); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (test)")
            plt.tight_layout(); plt.savefig("roc_test.png", dpi=150)
            print("ROC curve saved to roc_test.png")
        else:
            print("ROC-AUC skipped: only one class present in y_test.")
    except Exception as e:
        print("ROC-AUC calculation failed:", e)
else:
    print("Final model has no predict_proba; ROC-AUC skipped.")
