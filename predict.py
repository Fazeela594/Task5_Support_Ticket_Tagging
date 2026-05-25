import joblib

# Load trained model
model = joblib.load("model.pkl")

print("\n Support Ticket Classifier Ready ✔")
print("Type 'exit' to stop")

while True:
    text = input("\nEnter support ticket: ")

    if text.lower() == "exit":
        print("Goodbye 👋")
        break

    prediction = model.predict([text])[0]
    print("Predicted Tag:", prediction)