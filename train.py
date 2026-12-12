import os
import joblib
import pandas as pd

from preprocess import preprocess_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
# Huấn luyện và đánh giá mô hình Multinomial Naive Bayes
# ============================
# 1. Đọc dữ liệu
# ============================

data = pd.read_csv("dataset/bbc-text.csv")

# Xóa dữ liệu trùng
data = data.drop_duplicates()

print("Số lượng dữ liệu:", len(data))

# ============================
# 2. Tiền xử lý văn bản
# ============================

data["text"] = data["text"].apply(preprocess_text)

# ============================
# 3. Tách dữ liệu
# ============================

X = data["text"]
y = data["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================
# 4. Vector hóa
# ============================

vectorizer = CountVectorizer()

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# ============================
# 5. Huấn luyện mô hình
# ============================

model = MultinomialNB()

model.fit(X_train_vector, y_train)

# ============================
# 6. Dự đoán
# ============================

y_pred = model.predict(X_test_vector)

# ============================
# 7. Đánh giá
# ============================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# ============================
# 8. Lưu model
# ============================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/naive_bayes.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel đã được lưu vào thư mục models/")