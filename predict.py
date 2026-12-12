import joblib

from preprocess import preprocess_text


model = joblib.load("models/naive_bayes.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")
# Phân loại văn bản tin tức bằng mô hình đã huấn luyện
print("===== TEXT CLASSIFICATION =====")

while True:

    text = input("\nNhập văn bản (gõ 'exit' để thoát): ")

    if text.lower() == "exit":
        break

    text = preprocess_text(text)

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)
    probability = model.predict_proba(text_vector)

    print("\nKết quả:", prediction[0])

    print("\nĐộ tin cậy:")

    for label, prob in zip(model.classes_, probability[0]):
        print(f"{label:15}: {prob*100:.2f}%")

        
