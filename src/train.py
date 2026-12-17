import os
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from src.features import extract_features

DATA_DIR = "data/kth_tips"
MODEL_DIR = "models"

def load_dataset(data_dir):
    images, labels = [], []
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    for label_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".tif")):
                img_path = os.path.join(cls_dir, fname)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
                    labels.append(label_idx)
    return images, np.array(labels), classes

def chi2_distance(a, b):
    return 0.5 * np.sum(((a - b) ** 2) / (a + b + 1e-10))

def train_and_save():
    os.makedirs(MODEL_DIR, exist_ok=True)
    images, labels, classes = load_dataset(DATA_DIR)
    idx_train, idx_test, y_train, y_test = train_test_split(
        np.arange(len(images)), labels, test_size=0.5, stratify=labels, random_state=42
    )
    configs = ["(8,1)", "(16,2)", "concat"]
    for cfg in configs:
        X_train = np.array([extract_features(images[i], config=cfg) for i in idx_train])
        scaler = StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)

        svm = LinearSVC(C=1.0, max_iter=5000, random_state=42)
        svm.fit(X_train_scaled, y_train)

        knn = KNeighborsClassifier(n_neighbors=1, metric=chi2_distance)
        knn.fit(X_train, y_train)

        tag = cfg.replace("(", "").replace(")", "").replace(",", "_")
        joblib.dump({"svm": svm, "scaler": scaler, "knn": knn, "classes": classes},
                    os.path.join(MODEL_DIR, f"model_{tag}.joblib"))
        print(f"[INFO] Saved models for LBP config: {cfg}")

if __name__ == "__main__":
    train_and_save()
