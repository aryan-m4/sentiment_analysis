from src.predict import predict_sentiment

text = input("Enter text: ")
result = predict_sentiment(text)

print("Sentiment:", result)