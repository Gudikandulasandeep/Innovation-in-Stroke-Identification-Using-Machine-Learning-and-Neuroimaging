
import os
import cv2
import joblib
import numpy as np
import pandas as pd

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# -----------------------------------
# CONFIGURATION
# -----------------------------------

DATASET_PATH = "dataset"
MODEL_PATH = "models"

IMAGE_SIZE = (128, 128)
TEST_SIZE = 0.20
RANDOM_STATE = 42

os.makedirs(MODEL_PATH, exist_ok=True)


# -----------------------------------
# IMAGE PREPROCESSING
# -----------------------------------

def preprocess_image(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)

    # Noise reduction
    image = cv2.GaussianBlur(image, (3, 3), 0)

    # Normalize pixel values
    image = image.astype("float32") / 255.0

    return image


# -----------------------------------
# FEATURE EXTRACTION
# -----------------------------------

def extract_features(image):

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# -----------------------------------
# LOAD DATASET
# -----------------------------------

def load_dataset():

    X = []
    y = []

    if not os.path.isdir(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH}"
        )

    classes = sorted([
        folder for folder in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, folder))
    ])

    if len(classes) != 2:
        raise ValueError(
            "Expected exactly two class folders: "
            "no_stroke and stroke."
        )

    print("Loading dataset...")

    for label, class_name in enumerate(classes):

        class_path = os.path.join(DATASET_PATH, class_name)

        for filename in os.listdir(class_path):

            if not filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            ):
                continue

            image_path = os.path.join(class_path, filename)

            image = preprocess_image(image_path)

            if image is None:
                print("Skipping invalid image:", image_path)
                continue

            features = extract_features(image)

            X.append(features)
            y.append(label)

    if len(X) == 0:
        raise ValueError("No valid images found in dataset.")

    X = np.array(X)
    y = np.array(y)

    print("Dataset loaded successfully!")
    print("Total images:", len(X))
    print("Classes:", classes)

    return X, y, classes


# -----------------------------------
# MACHINE LEARNING MODELS
# -----------------------------------

def create_models():

    models = {

        "Random Forest": Pipeline([
            ("feature_selection",
             SelectKBest(f_classif, k=100)),
            ("classifier",
             RandomForestClassifier(
                 n_estimators=100,
                 random_state=RANDOM_STATE,
                 class_weight="balanced"
             ))
        ]),

        "SVM": Pipeline([
            ("feature_selection",
             SelectKBest(f_classif, k=100)),
            ("scaler", StandardScaler()),
            ("classifier",
             SVC(
                 kernel="rbf",
                 C=1.0,
                 class_weight="balanced"
             ))
        ]),

        "Neural Network": Pipeline([
            ("feature_selection",
             SelectKBest(f_classif, k=100)),
            ("scaler", StandardScaler()),
            ("classifier",
             MLPClassifier(
                 hidden_layer_sizes=(128, 64),
                 max_iter=500,
                 random_state=RANDOM_STATE,
                 early_stopping=True
             ))
        ])
    }

    return models


# -----------------------------------
# MODEL EVALUATION
# -----------------------------------

def evaluate_models(X_train, X_test, y_train, y_test, classes):

    models = create_models()

    results = []
    best_model = None
    best_score = -1
    best_name = ""

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            labels=np.arange(len(classes)),
            target_names=classes,
            zero_division=0
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(
            y_test,
            predictions,
            labels=np.arange(len(classes))
        ))

        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name

    # Save evaluation results
    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        "model_results.csv",
        index=False
    )

    # Save best model and class labels
    joblib.dump(
        {
            "model": best_model,
            "classes": classes,
            "image_size": IMAGE_SIZE
        },
        os.path.join(MODEL_PATH, "best_stroke_model.pkl")
    )

    print("\nBest Model:", best_name)
    print("Best Macro F1 Score:", round(best_score, 4))
    print("Model saved successfully!")

    return best_model


# -----------------------------------
# MAIN FUNCTION
# -----------------------------------

def main():

    X, y, classes = load_dataset()

    # Stratified split preserves class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        classes
    )


if __name__ == "__main__":
    main()
