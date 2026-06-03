import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

print("Loading features...")

thermal = np.load("../thermal_features.npy")
labels  = np.load("../thermal_labels.npy")
behavior = np.load("../behavior_features.npy")

# --------------------------
# Match sizes
# --------------------------

n = len(thermal)
behavior = behavior[:n]

# --------------------------
# Combine features
# --------------------------

X = np.concatenate([thermal, behavior], axis=1)
y = labels

# --------------------------
# Scale features
# --------------------------

scaler = StandardScaler()
X = scaler.fit_transform(X)

# --------------------------
# Cross Validation
# --------------------------

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

top1_acc = []
top2_acc = []

fold = 1

for train_idx, test_idx in kf.split(X, y):

    print(f"\n--- Fold {fold} ---")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    # probabilities
    probs = model.predict_proba(X_test)

    # --------------------------
    # Top-1 Accuracy
    # --------------------------

    pred1 = np.argmax(probs, axis=1)
    acc1 = accuracy_score(y_test, pred1)

    # --------------------------
    # Top-2 Accuracy
    # --------------------------

    top2 = np.argsort(probs, axis=1)[:, -2:]

    correct_top2 = [
        y_test[i] in top2[i] for i in range(len(y_test))
    ]

    acc2 = np.mean(correct_top2)

    print("Top-1 Accuracy:", acc1 * 100)
    print("Top-2 Accuracy:", acc2 * 100)

    top1_acc.append(acc1)
    top2_acc.append(acc2)

    fold += 1

# --------------------------
# Final Results
# --------------------------

print("\n==============================")
print("FINAL RESULTS")
print("==============================")

print("Top-1 Accuracy:", np.mean(top1_acc) * 100)
print("Top-2 Accuracy:", np.mean(top2_acc) * 100)