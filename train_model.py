import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data.csv")

# Clean text
data["transaction_text"] = data["transaction_text"].str.lower().str.strip()

X = data["transaction_text"]
y = data["category"]

# TF-IDF with better settings
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words="english",
    max_features=5000
)

X_vectorized = vectorizer.fit_transform(X)

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Stronger model for text
model = LinearSVC(class_weight="balanced")
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully!")
print("Accuracy:", round(accuracy, 2))

print("\n===== Expense Category Predictor =====")

# User input loop
while True:
    user_input = input("\nEnter expense description (or type 'exit' to quit): ").lower().strip()

    if user_input == "exit":
        print("Exiting program. Goodbye!")
        break

    user_vector = vectorizer.transform([user_input])
    prediction = model.predict(user_vector)

    print("Predicted Category:", prediction[0])