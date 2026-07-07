# ==========================================
# Advanced Crop Recommendation System
# Using SVM Algorithm
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import ConfusionMatrixDisplay

import pyttsx3
from datetime import datetime


engine = pyttsx3.init()

# Load Dataset

df = pd.read_csv(r"C:\Users\DELL\OneDrive\Desktop\python\Crop_recommendation.csv")

print("\nDataset Loaded Successfully")
print(df.head())


# Dataset Information

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")
print(df.isnull().sum())


# Encode Labels

label_encoder = LabelEncoder()

df['label'] = label_encoder.fit_transform(df['label'])


# Features and Target

X = df[['N', 'P', 'K', 'temperature',
        'humidity', 'ph', 'rainfall']]

y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = SVC(kernel='rbf')

model.fit(X_train, y_train)

print("\nSVM Model Trained Successfully")


# Accuracy Check

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")


# Classification Report

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# Confusion Matrix

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

plt.title("Confusion Matrix")
plt.show()


# User Input Section

print("\nEnter Soil and Weather Details")

N = float(input("Enter Nitrogen (N): "))
P = float(input("Enter Phosphorus (P): "))
K = float(input("Enter Potassium (K): "))

temperature = float(input("Enter Temperature: "))
humidity = float(input("Enter Humidity: "))
ph = float(input("Enter pH Value: "))
rainfall = float(input("Enter Rainfall: "))


# Prediction

user_data = [[
    N,
    P,
    K,
    temperature,
    humidity,
    ph,
    rainfall
]]

prediction = model.predict(user_data)

crop_name = label_encoder.inverse_transform(prediction)

print("\n================================")
print("Recommended Crop:", crop_name[0])
print("================================")


# Voice Output

engine.say(f"The recommended crop is {crop_name[0]}")
engine.runAndWait()


# Bar Graph

parameters = [
    'N',
    'P',
    'K',
    'Temperature',
    'Humidity',
    'pH',
    'Rainfall'
]

values = [
    N,
    P,
    K,
    temperature,
    humidity,
    ph,
    rainfall
]

plt.figure(figsize=(10, 5))

plt.bar(parameters, values)

plt.title(f"User Input Parameters for {crop_name[0]}")
plt.xlabel("Parameters")
plt.ylabel("Values")

plt.grid(True)

plt.show()


# Pie Chart

plt.figure(figsize=(8, 8))

plt.pie(
    values,
    labels=parameters,
    autopct='%1.1f%%'
)

plt.title("Input Parameters Distribution")

plt.show()

# Crop Images
crop_images = {
    'rice': 'rice.jpg',
    'wheat': 'wheat.jpg',
    'maize': 'maize.jpg',
    'cotton': 'cotton.jpg',
    'sugarcane': 'sugarcane.jpg',
    'coffee': 'coffee.jpg',
    'mango': 'mango.jpg'
}

predicted_crop = crop_name[0].lower()

if predicted_crop in crop_images:

    try:
        img = plt.imread(crop_images[predicted_crop])

        plt.figure(figsize=(6, 6))
        plt.imshow(img)

        plt.axis('off')

        plt.title(f"Predicted Crop: {crop_name[0]}")

        plt.show()

    except FileNotFoundError:
        print("Image file not found.")

else:
    print("Image not available for this crop.")


# Fertilizer Suggestion

print("\nFertilizer Suggestion:")

if N < 50:
    print("Use Nitrogen-rich fertilizer")

elif P < 40:
    print("Use Phosphorus-rich fertilizer")

elif K < 40:
    print("Use Potassium-rich fertilizer")

else:
    print("Soil nutrients are balanced")

# Weather Analysis

print("\nWeather Analysis:")

if rainfall < 50:
    print("Low rainfall detected")

elif rainfall > 200:
    print("Heavy rainfall detected")

else:
    print("Rainfall is suitable")

# Save Prediction Report

report_file = "crop_prediction_report.txt"

with open(report_file, 'a') as file:

    file.write("\n==============================")

    file.write(f"\nDate: {datetime.now()}")

    file.write(f"\nRecommended Crop: {crop_name[0]}")

    file.write(f"\nAccuracy: {accuracy * 100:.2f}%")

    file.write(f"\nN: {N}")
    file.write(f"\nP: {P}")
    file.write(f"\nK: {K}")

    file.write(f"\nTemperature: {temperature}")

    file.write(f"\nHumidity: {humidity}")

    file.write(f"\npH: {ph}")

    file.write(f"\nRainfall: {rainfall}")

    file.write("\n==============================")

print("\nPrediction Report Saved Successfully")