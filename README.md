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
