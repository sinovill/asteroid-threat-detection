# Predicting Potentially Hazardous Asteroids (PHA)

A machine learning project that predicts whether an asteroid is **Potentially Hazardous (PHA)**
based on its orbital elements, using NASA Small-Body orbital data. The project covers the full
pipeline: exploratory data analysis, cleaning, preprocessing, class balancing (SMOTE), and a
comparison of traditional ML models against deep learning (ANN) models.

> **Target variable:** `pha` — Potentially Hazardous Asteroid (`Y` / `N`). This is a highly
> imbalanced binary classification problem (hazardous asteroids are very rare).

---

## Dataset

This project uses the **Asteroid Dataset** (NASA / JPL Small-Body orbital elements), available on Kaggle:

**https://www.kaggle.com/datasets/sakhawat18/asteroid-dataset**

The raw dataset is large (~958k rows) and is **not** included in this repository. To reproduce the results:

1. Download the dataset from the Kaggle link above.
2. Place the file in the project root and name it **`dataset.csv`**.
3. Run the notebooks in order (see below).

---

## Project Structure

```
.
├── 01_EDA_and_Cleaning.ipynb            # Phase 1: EDA, cleaning -> asteroid_cleaned.csv
├── 02_Preprocessing_and_Balancing.ipynb # Phase 2: encoding, scaling, train/test split, SMOTE
├── 03_Traditional_ML_Models.ipynb        # Phase 3: Random Forest, Logistic Regression, KNN, etc.
├── 04_Deep_Learning.ipynb                # Phase 4: ANN models (baseline, deeper, enhanced)
├── feature_names.txt                     # Full feature list after preprocessing
├── feature_names_selected.txt            # Reduced/selected feature subset
├── table7_model_comparison.csv           # Final model comparison results
└── report/
    └── IEEE_Report.tex                   # IEEE-format write-up of the project
```

> **Note:** Running the notebooks generates additional files/folders (`asteroid_cleaned.csv`,
> `processed_data/`, `saved_models/`). These are intentionally excluded from the repo via
> `.gitignore` because they are large and reproducible.

---

## Pipeline Overview

| Phase | Notebook | What it does |
|-------|----------|--------------|
| 1 | `01_EDA_and_Cleaning.ipynb` | Loads `dataset.csv`, drops rows with missing `pha` label, drops unusable columns, handles missing values, and saves `asteroid_cleaned.csv`. |
| 2 | `02_Preprocessing_and_Balancing.ipynb` | Label-encodes the target, one-hot encodes orbit `class`, performs a stratified 80/20 train/test split, standardizes features, and balances the training set with **SMOTE**. |
| 3 | `03_Traditional_ML_Models.ipynb` | Trains and evaluates Random Forest, Logistic Regression, KNN, Decision Tree, and Gaussian Naive Bayes. |
| 4 | `04_Deep_Learning.ipynb` | Trains and evaluates several ANN architectures (baseline, deeper, enhanced). |

---

## Results

Model comparison on the held-out test set (see `table7_model_comparison.csv`):

| Type | Model | Accuracy | Precision | Recall | F1 | AUC |
|------|-------|---------:|----------:|-------:|---:|----:|
| ML | Random Forest | 0.9945 | 0.2744 | 0.9201 | **0.4227** | **0.9979** |
| DL | ANN Enhanced | 0.9910 | 0.1844 | 0.8983 | 0.3060 | 0.9963 |
| DL | ANN Deeper | 0.9910 | 0.1853 | 0.9128 | 0.3081 | 0.9962 |
| DL | ANN Baseline | 0.9867 | 0.1398 | 0.9831 | 0.2447 | 0.9961 |
| ML | Logistic Regression | 0.9817 | 0.1055 | 0.9806 | 0.1905 | 0.9950 |
| ML | KNN | 0.9803 | 0.0997 | 0.9903 | 0.1811 | 0.9925 |
| ML | Gaussian NB | 0.9777 | 0.0895 | 0.9952 | 0.1642 | 0.9876 |
| ML | Decision Tree | 0.9923 | 0.2126 | 0.9322 | 0.3462 | 0.9711 |

Because the dataset is extremely imbalanced, **F1 and AUC are more meaningful than raw accuracy**.
**Random Forest** achieved the best overall balance (highest F1 and AUC).

---

## How to Run

1. Clone the repository and download the dataset (see [Dataset](#dataset)).
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter and run the notebooks **in order** (01 → 04):

```bash
jupyter notebook
```

Each notebook reads the outputs produced by the previous one, so they must be run sequentially.

---

## Requirements

See `requirements.txt`. Core libraries: `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`
(for SMOTE), `tensorflow`/`keras` (for the ANN models), `matplotlib`, `seaborn`, and `joblib`.

---

## Report

A full IEEE-format write-up of the methodology and results is available in
[`report/IEEE_Report.tex`](report/IEEE_Report.tex).
