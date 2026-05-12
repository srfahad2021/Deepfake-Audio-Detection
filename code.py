# pip install librosa soundfile --quiet

import os
import warnings
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold

warnings.filterwarnings("ignore")

base_path = "/kaggle/input/datasets/mohammedabdeldayem/scenefake"

train_real = f"{base_path}/train/real"
train_fake = f"{base_path}/train/fake"

dev_real = f"{base_path}/dev/real"
dev_fake = f"{base_path}/dev/fake"

eval_real = f"{base_path}/eval/real"
eval_fake = f"{base_path}/eval/fake"


for_path = "/kaggle/input/datasets/mohammedabdeldayem/the-fake-or-real-dataset/for-original/for-original"

for_train_real = f"{for_path}/training/real"
for_train_fake = f"{for_path}/training/fake"

for_test_real_1 = f"{for_path}/testing/real"
for_test_real_2 = f"{for_path}/validation/real"


def extract_features(file_path, n_mfcc=20):

    try:
        audio, sr = librosa.load(file_path, sr=16000)

        if audio is None or len(audio) < 1000:
            return None

        audio = librosa.util.normalize(audio)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=n_mfcc
        )

        if mfcc.shape[1] == 0:
            return None

        delta1 = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        zcr = librosa.feature.zero_crossing_rate(audio)

        centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )

        rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=sr
        )

        try:
            chroma = librosa.feature.chroma_stft(
                y=audio,
                sr=sr
            )

            if chroma.shape[1] == 0:
                chroma = np.zeros((12, 1))

        except:
            chroma = np.zeros((12, 1))

        feature_vector = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(delta1, axis=1),
            np.mean(delta2, axis=1),
            np.mean(zcr),
            np.mean(centroid),
            np.mean(rolloff),
            np.mean(chroma, axis=1)
        ])

        if np.any(np.isnan(feature_vector)):
            return None

        if np.any(np.isinf(feature_vector)):
            return None

        return feature_vector

    except:
        return None


def load_dataset(folder, label):

    x = []
    y = []

    if not os.path.exists(folder):
        return x, y

    for file_name in os.listdir(folder):

        if not file_name.endswith(".wav"):
            continue

        full_path = os.path.join(folder, file_name)

        features = extract_features(full_path)

        if features is None:
            continue

        x.append(features)
        y.append(label)

    return x, y


tr_real_x, tr_real_y = load_dataset(train_real, 0)
tr_fake_x, tr_fake_y = load_dataset(train_fake, 1)

dev_real_x, dev_real_y = load_dataset(dev_real, 0)
dev_fake_x, dev_fake_y = load_dataset(dev_fake, 1)

for_real_x, for_real_y = load_dataset(for_train_real, 0)
for_fake_x, for_fake_y = load_dataset(for_train_fake, 1)


X_train = np.array(
    tr_real_x +
    tr_fake_x +
    dev_real_x +
    dev_fake_x +
    for_real_x +
    for_fake_x
)

y_train = np.array(
    tr_real_y +
    tr_fake_y +
    dev_real_y +
    dev_fake_y +
    for_real_y +
    for_fake_y
)


eval_real_x, eval_real_y = load_dataset(eval_real, 0)
eval_fake_x, eval_fake_y = load_dataset(eval_fake, 1)

test_real_x1, test_real_y1 = load_dataset(for_test_real_1, 0)
test_real_x2, test_real_y2 = load_dataset(for_test_real_2, 0)


X_test = np.array(
    eval_real_x +
    eval_fake_x +
    test_real_x1 +
    test_real_x2
)

y_test = np.array(
    eval_real_y +
    eval_fake_y +
    test_real_y1 +
    test_real_y2
)


pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])


param_grid = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.001, 0.0001],
    "svm__kernel": ["rbf"]
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    n_jobs=-1
)


grid_search.fit(X_train, y_train)

model = grid_search.best_estimator_

predictions = model.predict(X_test)


acc = accuracy_score(y_test, predictions)

print("Accuracy:", acc)

print(classification_report(y_test, predictions))


cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(5, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()