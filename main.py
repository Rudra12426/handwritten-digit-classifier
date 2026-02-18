"""
Handwritten Digit Classification using SVM
Author: Rudra
Description: This project trains a Support Vector Machine (SVM)
model on the sklearn digits dataset to classify handwritten digits (0–9).
"""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import random


def main():
    # Load dataset
    digits = load_digits()

    # Features and labels
    X = digits.data
    y = digits.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train SVM model
    model = SVC(kernel='linear')
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")

    # Show random prediction
    index = random.randint(0, len(digits.images) - 1)

    actual = digits.target[index]
    predicted = model.predict([digits.data[index]])[0]

    plt.imshow(digits.images[index], cmap='gray')
    plt.title(f"Actual: {actual} | Predicted: {predicted}")
    plt.axis('off')
    plt.show()


