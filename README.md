# Face Clustering

Unsupervised clustering of human face images from the **Labeled Faces in the Wild (LFW)** dataset. The project explores the full pipeline — filtering, class balancing, feature extraction, dimensionality reduction, and clustering — and compares classical clustering algorithms with a Self-Organizing Map (SOM).

> **Course:** Machine Learning (AIC-301) — Complex Computing Problem · BS(AI)-5(A) · Bahria University, Karachi Campus

## Pipeline

1. **Data loading & filtering** — keep only individuals with at least 10 distinct images; analyze class imbalance.
2. **Preprocessing** — convert to grayscale, resize to 512 × 512, and normalize.
3. **Feature extraction** — Local Binary Patterns (LBP) and Histogram of Oriented Gradients (HOG).
4. **Dimensionality reduction** — Incremental PCA on the extracted features.
5. **Class balancing** — SMOTE upsampling so every selected individual has an equal number of samples.
6. **Clustering**
   - K-Means (optimal `K` explored with the Elbow method and Silhouette analysis, `K = 2…19`)
   - Agglomerative Clustering
   - DBSCAN
   - Self-Organizing Map (MiniSom) with U-matrix visualization as a benchmark
7. **Evaluation** — Silhouette Score, Davies–Bouldin Index, Calinski–Harabasz Index, intra-class and inter-class distances.

## Key Findings

- The **Self-Organizing Map** produced the most structurally sound grouping, with the lowest Davies–Bouldin Index (**2.4599**).
- K-Means clusters were not pure by identity; they grouped faces by shared visual attributes (e.g., formal attire, open expressions), showing that the features capture visual style more than identity.

## Repository Structure

```text
.
├── face_clustering.ipynb   # Data prep, feature extraction, PCA, SMOTE, clustering and evaluation
├── report.pdf              # Detailed project report
└── README.md
```

## Dataset

This project uses the **LFW Deep-Funneled** dataset (downloaded separately; not included here). Extract it so that each person has a folder of images:

```text
lfw-deepfunneled/
├── Person_Name_1/
│   ├── image1.jpg
│   └── ...
└── Person_Name_2/
    └── ...
```

By default the notebook reads `lfw-deepfunneled/` from the working directory. To use another location, set the `LFW_DATASET_PATH` environment variable.

## Getting Started

```bash
pip install numpy pandas matplotlib seaborn opencv-python scikit-image scikit-learn imbalanced-learn minisom kneed tqdm
jupyter notebook face_clustering.ipynb
```

> The original notebook contained a machine-specific dataset path; it has been replaced with an `os.getenv()` lookup and a relative default.

## Author

- **Yusra Yaseen**

**Submitted to:** Dr. Humera Farooq
