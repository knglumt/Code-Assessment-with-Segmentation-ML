# Code Assessment with Segmentation Pipeline Scripts: Preprocessing, Feature Generation & ML Training

## Overview

This repository contains the full Python-based automation pipeline used in the CAGE (Code Assessment and Grading Environment) ecosystem. It includes all steps required to prepare code segments, extract features, build datasets, train machine learning models, and evaluate grading accuracy.

The scripts are organized into three phases:

1. Segmentation & Reference Grade Preparation  
2. Feature Generation & Dataset Construction  
3. Machine Learning Training & Evaluation  

All scripts were updated recently (last week).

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
  - Accuracy
  - MSE / MAE
  - Spearman correlation
- Produces summary accuracy reports.

## Script Descriptions

### 1. Segmentation & Preprocessing

#### 1.1 – Create segment files.py
Extracts segments from student submissions using code markers.

#### 1.2 – Consolidate Reference Grades.py
Combines instructor-assigned grades from multiple sources.

#### 1.3 – Prepare Segment Grades.py
Normalizes and aligns reference grades with segment files.

#### 1.4 – Find segment scores.py
Parses segment-level scoring and aligns numerical scores.

#### 1.5 – Find Violated Segments.py
Detects missing or inconsistent segments and generates violation reports.

### 2. Feature Generation & Dataset Construction

#### 2.1 – CAGE Feature Generator with Embeddings and Kernels.py
Generates graph-based embeddings, kernel similarities, and code metrics.

#### 2.2 – Create Dataset.py
Merges features into a consolidated dataset (CSV or SQLite).

#### 2.3 – Prepare training data.py
Creates clean, filtered, ML-ready training datasets.

### 3. Machine Learning Training & Evaluation

#### 3.1 – Train Code Assessment ML Models – Feature Selection.py
Runs baseline model training with selected feature sets.

#### 3.2 – Train Code Assessment ML Models – Fine Tuning.py
Performs grid search and cross-validation for optimal models.

#### 3.3 – CSV Consolidator.py
Merges prediction outputs into a single consolidated file.

#### 3.4 – ML Models Accuracy.py
Computes accuracy metrics and generates model performance reports.

## Getting Started

### Requirements
- Python 3.10 or later
- Libraries:
  - pandas, numpy
  - scikit-learn
  - networkx
  - xgboost, lightgbm
  - graph kernel libraries
  - sqlite3

### Run Instructions
Run any script directly:
