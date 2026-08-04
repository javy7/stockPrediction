import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.layers import Dense, Dropout
from dataSplitting import X_train, X_test, y_train, y_test
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

#1. CNN
cnn_model = Sequential([
    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        input_shape=(30, 12)
    ),

    MaxPooling1D(pool_size=2),

    Flatten(),

    Dense(64, activation="relu"),

    Dropout(0.3),

    Dense(3, activation="softmax")
])

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = cnn_model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_data=(X_test, y_test)
)
loss, accuracy = cnn_model.evaluate(X_test, y_test)


# Predictions
y_pred = cnn_model.predict(X_test)
y_pred = y_pred.argmax(axis=1)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
cnn_acc = accuracy
cnn_precision = precision
cnn_recall = recall
cnn_f1 = f1