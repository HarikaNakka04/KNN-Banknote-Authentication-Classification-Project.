
# KNN Banknote Authentication Classification

## Project Overview
This project implements the K-Nearest Neighbors (KNN) classification algorithm to identify whether a banknote is Genuine or Forged.

The project uses the Banknote Authentication Dataset and performs binary classification using four different distance metrics.

## Dataset
Dataset: Banknote Authentication Dataset

Source:
https://archive.ics.uci.edu/dataset/267/banknote+authentication

### Features
- Variance
- Skewness
- Curtosis
- Entropy

### Target Variable
- 0 - Genuine Banknote
- 1 - Forged Banknote

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Machine Learning Algorithm
K-Nearest Neighbors (KNN) Classification

### Distance Metrics
1. Minkowski
2. Manhattan
3. Hamming
4. Chebyshev

## Project Workflow
1. Dataset loading
2. Exploratory Data Analysis
3. Data preprocessing
4. Feature and target separation
5. Train-test splitting
6. Feature scaling using StandardScaler
7. KNN model implementation
8. Model training and prediction
9. Accuracy evaluation
10. Distance metric comparison
11. Prediction using unseen data

## Model Evaluation
The models are evaluated using:
- Accuracy Score
- Confusion Matrix
- Classification Report

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd KNN-Banknote-Classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Application Features
- Select different KNN distance metrics.
- View model accuracy.
- Compare distance metric performance.
- Enter new banknote measurements.
- Predict whether a banknote is Genuine or Forged.

## Conclusion
This project demonstrates how KNN classification can be used for binary classification. It also compares different distance metrics to understand their effect on model performance.

The project provides practical experience with preprocessing, feature scaling, model training, evaluation, and prediction.
