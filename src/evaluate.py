import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from src.features import extract_features
from src.train import load_dataset, chi2_distance

DATA_DIR = "data/kth_tips"
MODEL_DIR = "models"
RESULTS_DIR = "results"

def rotate_image(image, angle):
    if angle == 0:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def evaluate_all():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    images, labels, classes = load_dataset(DATA_DIR)
    _, idx_test, _, y_test = train_test_split(
        np.arange(len(images)), labels, test_size=0.5, stratify=labels, random_state=42
    )

    configs = ["(8,1)", "(16,2)", "concat"]
    angles = [0, 30, 60, 90]

    print(f"{'LBP (P,R)':<10} | {'Classifier':<12} | " + " | ".join([f"{a:>5}°" for a in angles]))
    print("-" * 60)

    for cfg in configs:
        tag = cfg.replace("(", "").replace(")", "").replace(",", "_")
        bundle = joblib.load(os.path.join(MODEL_DIR, f"model_{tag}.joblib"))
        svm, scaler, knn = bundle["svm"], bundle["scaler"], bundle["knn"]

        knn_accs, svm_accs = [], []
        for angle in angles:
            X_test = np.array([extract_features(rotate_image(images[i], angle), config=cfg) for i in idx_test])
            X_test_scaled = scaler.transform(X_test)

            knn_accs.append(accuracy_score(y_test, knn.predict(X_test)) * 100)
            svm_accs.append(accuracy_score(y_test, svm.predict(X_test_scaled)) * 100)

        print(f"{cfg:<10} | {'1-NN (chi2)':<12} | " + " | ".join([f"{acc:6.2f}" for acc in knn_accs]))
        print(f"{cfg:<10} | {'Linear SVM':<12} | " + " | ".join([f"{acc:6.2f}" for acc in svm_accs]))

    # Plot Chi-Square distance matrix between class means for 'concat'
    X_all = np.array([extract_features(images[i], config="concat") for i in idx_test])
    class_means = np.array([X_all[y_test == c].mean(axis=0) for c in range(len(classes))])
    n_cls = len(classes)
    dist_matrix = np.zeros((n_cls, n_cls))
    for i in range(n_cls):
        for j in range(n_cls):
            dist_matrix[i, j] = chi2_distance(class_means[i], class_means[j])

    plt.figure(figsize=(8, 6))
    sns.heatmap(dist_matrix, xticklabels=classes, yticklabels=classes, annot=True, fmt=".2f", cmap="viridis")
    plt.title("Chi-Square Distance Matrix Between Class Means (LBP concat)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "chi2_class_means_heatmap.png"), dpi=150)
    print(f"[INFO] Saved heatmap to {RESULTS_DIR}/chi2_class_means_heatmap.png")

if __name__ == "__main__":
    evaluate_all()
