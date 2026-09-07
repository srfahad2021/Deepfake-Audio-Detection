!pip install librosa soundfile --quiet

# IMPORT LIBRARIES
import os
import warnings
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

# Suppress warnings
warnings.filterwarnings("ignore")


# DATASET PATHS

# SceneFake
BASE_PATH = "/kaggle/input/datasets/mohammedabdeldayem/scenefake"

train_real = f"{BASE_PATH}/train/real"
train_fake = f"{BASE_PATH}/train/fake"

dev_real = f"{BASE_PATH}/dev/real"
dev_fake = f"{BASE_PATH}/dev/fake"

eval_real = f"{BASE_PATH}/eval/real"
eval_fake = f"{BASE_PATH}/eval/fake"

# FOR DATASET 
FOR_PATH = "/kaggle/input/datasets/mohammedabdeldayem/the-fake-or-real-dataset/for-original/for-original"

for_train_real = f"{FOR_PATH}/training/real"
for_train_fake = f"{FOR_PATH}/training/fake"

for_test_real_1 = f"{FOR_PATH}/testing/real"
for_test_real_2 = f"{FOR_PATH}/validation/real"


# FEATURE EXTRACTION (SAFE)
def extract_features(file_path, n_mfcc=20):
    try:
        audio, sr = librosa.load(file_path, sr=16000)

        # Skip empty or very short audio
        if audio is None or len(audio) < 1000:
            return None

        audio = librosa.util.normalize(audio)

        # MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

        if mfcc.shape[1] == 0:
            return None

        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        # Spectral features
        zcr = librosa.feature.zero_crossing_rate(audio)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)

        # Safe chroma
        try:
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            if chroma.shape[1] == 0:
                chroma = np.zeros((12, 1))
        except:
            chroma = np.zeros((12, 1))

        # Combine features
        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(mfcc_delta, axis=1),
            np.mean(mfcc_delta2, axis=1),
            np.mean(zcr),
            np.mean(centroid),
            np.mean(rolloff),
            np.mean(chroma, axis=1)
        ])

        # Final safety check
        if np.any(np.isnan(features)) or np.any(np.isinf(features)):
            return None

        return features

    except:
        return None


# LOAD DATA FUNCTION
def load_dataset(folder, label):
    features = []
    labels = []

    if not os.path.exists(folder):
        print("Missing:", folder)
        return features, labels

    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)

            feat = extract_features(path)

            if feat is not None:
                features.append(feat)
                labels.append(label)

    print(f"Loaded from {folder}: {len(features)} samples")

    return features, labels


# LOAD TRAIN + DEV (SCENEFAKE + FOR)

tr_r, tr_l = load_dataset(train_real, 0)
tr_f, tf_l = load_dataset(train_fake, 1)

dv_r, dv_l = load_dataset(dev_real, 0)
dv_f, df_l = load_dataset(dev_fake, 1)

for_tr_r, for_tr_l = load_dataset(for_train_real, 0)
for_tr_f, for_tf_l = load_dataset(for_train_fake, 1)

X_train = np.array(
    tr_r + tr_f + dv_r + dv_f +
    for_tr_r + for_tr_f
)

y_train = np.array(
    tr_l + tf_l + dv_l + df_l +
    for_tr_l + for_tf_l
)

print("Total Training Samples:", X_train.shape)

# LOAD TEST DATA

er, el = load_dataset(eval_real, 0)
ef, el2 = load_dataset(eval_fake, 1)

for_te_r1, for_te_l1 = load_dataset(for_test_real_1, 0)
for_te_r2, for_te_l2 = load_dataset(for_test_real_2, 0)

X_test = np.array(
    er + ef + for_te_r1 + for_te_r2
)

y_test = np.array(
    el + el2 + for_te_l1 + for_te_l2
)

print("Total Testing Samples:", X_test.shape)


# SVM PIPELINE + GRID SEARCH

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(probability=True, random_state=42))
])

param_grid = {
    'svm__C': [0.1, 1, 10, 100],
    'svm__gamma': ['scale', 0.01, 0.001, 0.0001],
    'svm__kernel': ['rbf']
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    n_jobs=-1,
    verbose=1
)


grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)
print("Best CV Accuracy:", grid.best_score_)


# FINAL EVALUATION

best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

print("\n===== FINAL TEST RESULTS =====")
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


# ROC Curve
from sklearn.metrics import roc_curve, auc

# Probability scores
y_score = best_model.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.4f}')
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

# Precision-Recall Curve
from sklearn.metrics import precision_recall_curve, average_precision_score

precision, recall, _ = precision_recall_curve(y_test, y_score)
ap = average_precision_score(y_test, y_score)

plt.figure(figsize=(6,5))
plt.plot(recall, precision, linewidth=2,
         label=f'AP = {ap:.4f}')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid(True)
plt.show()

# Threshold vs Precision & Recall
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(y_test, y_score)

plt.figure(figsize=(7,5))
plt.plot(thresholds, precision[:-1], label='Precision')
plt.plot(thresholds, recall[:-1], label='Recall')

plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.title("Threshold Sweep Analysis (Precision & Recall)")
plt.legend()
plt.grid(True)
plt.show()


# Threshold vs F1-score
f1 = 2 * precision * recall / (precision + recall + 1e-10)

plt.figure(figsize=(7,5))
plt.plot(thresholds, f1[:-1], color='green')

plt.xlabel("Decision Threshold")
plt.ylabel("F1-score")
plt.title("Threshold vs F1-score")
plt.grid(True)
plt.show()

# Normalized (Percentage) Confusion Matrix
cm_norm = confusion_matrix(y_test, y_pred, normalize='true')

plt.figure(figsize=(5,4))
sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2%",
    cmap="Blues",
    xticklabels=["Real","Fake"],
    yticklabels=["Real","Fake"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Normalized Confusion Matrix (%)")
plt.show()

# Cross-Validation Accuracy Across Folds graph
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    best_model,
    X_train,
    y_train,
    cv=cv,
    scoring='accuracy'
)

plt.figure(figsize=(6,4))
plt.plot(range(1, len(scores)+1), scores, marker='o')

plt.xticks(range(1, len(scores)+1))
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.title("5-Fold Cross Validation Accuracy")
plt.grid(True)
plt.show()

print("Fold Accuracies:", scores)
print("Mean Accuracy:", scores.mean())