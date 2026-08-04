import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from dataSplitting import X_train, X_test, y_train, y_test
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

lstm_model = Sequential([
    LSTM(
        units=64,
        input_shape=(30, 12)
    ),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(3, activation="softmax")
])

lstm_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = lstm_model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_data=(X_test, y_test)
)

loss, accuracy = lstm_model.evaluate(X_test, y_test)

print("LSTM Test Accuracy:", accuracy)

# Predictions
y_pred = lstm_model.predict(X_test)
y_pred = y_pred.argmax(axis=1)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

lstm_acc = accuracy
lstm_precision = precision
lstm_recall = recall
lstm_f1 = f1