# Texture Classification with Rotation-Invariant LBP

- **Student:** Sama Ammar Saleh Ibrahim Al-Nuaimi (سما عمار صالح ابراهيم النعيمي)
- **Course:** COM404 — Computer Vision (Fourth Stage, Morning Study)
- **Project Code:** CV-005

## Problem
Classify 10 real-world material textures (e.g., aluminium foil, brown bread, corduroy, cotton, cracker, linen, orange peel, sandpaper, sponge, styrofoam) under variations in scale, pose, lighting, and in-plane rotation using rotation-invariant uniform Local Binary Patterns ($\text{LBP}^{\text{riu2}}$). Success is measured by classification accuracy on unrotated (0°) and rotated (30°, 60°, 90°) test images.

## Dataset
- **Name:** KTH-TIPS Texture Database (greyscale, 200×200)
- **Source:** https://www.csc.kth.se/cvap/databases/kth-tips/
- **Size & Split:** 10 material classes (810 images total), stratified 50/50 train/test split per class (405 train / 405 test, fixed seed `42`).

## How to Run (from a fresh clone)
```bash
git clone https://github.com/sama183/COM404-CV005-Sama-Ammar-.git
cd COM404-CV005-Sama-Ammar-
pip install -r requirements.txt
python data/download_data.py
python -m src.train
python -m src.evaluate
```
## Results

| LBP (P, R) | Dim | Classifier | 0° (%) | 30° (%) | 60° (%) | 90° (%) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| (8,1) | 10 | 1-NN (chi2) | 83.21 | 34.07 | 36.54 | 80.00 |
| (8,1) | 10 | Linear SVM | 75.80 | 43.95 | 43.46 | 73.83 |
| (16,2) | 18 | 1-NN (chi2) | 87.41 | 52.10 | 51.85 | 85.43 |
| (16,2) | 18 | Linear SVM | 81.23 | 61.73 | 59.75 | 79.75 |
| concat | 28 | 1-NN (chi2) | 91.85 | 54.32 | 55.06 | 88.89 |
| concat | 28 | Linear SVM | 87.41 | 57.78 | 57.78 | 84.20 |

![Chi-Square Distance Matrix](results/chi2_class_means_heatmap.png)

## Report
- [Two-Page Report (PDF)](report/Report.pdf)

## References & Acknowledgments
- Dataset: Hayman et al., *On the significance of real-world conditions for material classification*, KTH-TIPS Database.
- Libraries: `scikit-image`, `scikit-learn`, `OpenCV`, `NumPy`, `Matplotlib`, `Seaborn`.
- AI assistance was used to structure and review the code and documentation; all experiments and reported numbers were produced by running this repository.
