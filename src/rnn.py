import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from dataSplitting import X_train, X_test, y_train, y_test
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

rnn_model = Sequential([
    SimpleRNN(
        units=64,
        activation="tanh",
        input_shape=(30, 12)
    ),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(3, activation="softmax")
])

rnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = rnn_model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_data=(X_test, y_test)
)

loss, accuracy = rnn_model.evaluate(X_test, y_test)

print("RNN Test Accuracy:", accuracy)


# Predictions
y_pred = rnn_model.predict(X_test)
y_pred = y_pred.argmax(axis=1)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

rnn_acc = accuracy
rnn_precision = precision
rnn_recall = recall
rnn_f1 = f1