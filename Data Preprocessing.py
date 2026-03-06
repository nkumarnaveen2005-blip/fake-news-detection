# Fake News Detection Project

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true])
data = data.sample(frac=1).reset_index(drop=True)

print("Dataset Loaded Successfully")


# Select features and labels
X = data["text"]
y = data["label"]


# Convert text to numerical features
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

print("Text converted to TF-IDF features")


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Dataset split completed")


# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

print("Model training completed")


# Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# News prediction function
def predict_news(news):
    news_vector = vectorizer.transform([news])
    prediction = model.predict(news_vector)

    if prediction[0] == 0:
        return "FAKE NEWS"
    else:
        return "TRUE NEWS"


# User input
news = input("\nEnter news text: ").lower()

result = predict_news(news)

print("Prediction:", result)
# Function to predict news
def predict_news(news_text):
    
    # Convert text to TF-IDF
    news_vector = vectorizer.transform([news_text])
    
    # Predict
    prediction = model.predict(news_vector)
    
    if prediction[0] == 1:
        print("Result: TRUE NEWS")
    else:
        print("Result: FAKE NEWS")


# User input
news = input("Enter news text: ").lower()

predict_news(news)
# Function to predict news
def predict_news(news):
    news_vector = vectorizer.transform([news])
    prediction = model.predict(news_vector)

    if prediction[0] == 1:
        print("Result: TRUE NEWS")
    else:
        print("Result: FAKE NEWS")


# Take user input
news = input("Enter news text: ").lower()

predict_news(news)