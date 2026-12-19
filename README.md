
# Innovations in Stroke Identification Using Neuro Images

## Project Overview

This project explores machine learning techniques
for analysing MRI/CT neuroimaging data to identify
patterns associated with stroke.

The system uses image preprocessing, feature
extraction and machine learning classification.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Scikit-image
- Machine Learning

## Algorithms

1. Random Forest
2. Support Vector Machine (SVM)
3. Neural Network (MLP)

## Workflow

1. Load labelled neuroimaging datasets.
2. Preprocess MRI/CT images.
3. Resize and normalize images.
4. Extract HOG image features.
5. Select relevant features.
6. Train machine learning models.
7. Evaluate model performance.
8. Save the best-performing model.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Install dependencies:

pip install -r requirements.txt

Run the project:

python src/train.py

## Output

The project generates:

- Model performance comparison
- Classification reports
- Confusion matrices
- Saved trained model

## Disclaimer

This project is an educational machine learning
prototype and is not intended for clinical diagnosis
or medical decision-making.
