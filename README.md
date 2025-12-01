# Code Assessment with Segmentation Pipeline Scripts: Preprocessing, Feature Generation & ML Training

## Overview

This repository contains the full Python-based automation pipeline used in the CAGE (Code Assessment and Grading Environment) ecosystem. It includes all steps required to prepare code segments, extract features, build datasets, train machine learning models, and evaluate grading accuracy.

The scripts are organized into three phases:

1. Segmentation & Reference Grade Preparation  
2. Feature Generation & Dataset Construction  
3. Machine Learning Training & Evaluation  

## Key Features

### 1. Automated Code Segmentation & Validation
- Creates per-segment files using instructor-defined markers.
- Ensures every code segment is properly extracted and aligned.
- Detects missing or violated segments.
- Consolidates reference grades from multiple sources.

### 2. Reference Grade Processing
- Normalizes raw instructor grades.
- Merges grading sheets into a unified dataset.
- Ensures consistent segment–grade mapping.

### 3. Advanced Feature Generation
- Graph-based embeddings (AST, CFG, DDG).
- Multiple graph kernels:
  - Weisfeiler–Lehman
  - Graphlet Sampling
  - Edge/Vertex Histogram
  - Pyramid Match Kernel
- Code metrics: complexity, structure, similarities.

### 4. Dataset Construction
- Combines all generated features into CSV/SQLite datasets.
- Creates labels (True Grade vs. Reference Grade).
- Cleans and preprocesses data for ML training.

### 5. Machine Learning Model Training
- Baseline model training with multiple algorithms.
- Feature selection and dimensionality reduction.
- Hyperparameter tuning via grid search and cross-validation.

### 6. Accuracy Evaluation & Consolidation
- Consolidates predictions from multiple trained models.
- Computes:
  - F1
  - Spearman correlation
- Produces summary accuracy reports.

## Requirements
- Python 3.10 or later
- Libraries:
  - pandas, numpy
  - scikit-learn
  - networkx
  - xgboost, lightgbm
  - graph kernel libraries
  - sqlite3

## License

This repository is licensed under the MIT License.

## Citation

If you use this pipeline for academic research, please cite:

https://doi.org/10.1109/UBMK63289.2024.10773535
