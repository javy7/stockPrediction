import keras_tuner as kt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from dataSplitting import X_train, X_test, y_train, y_test


# Build Model
def build_model(hp):

    model = Sequential()

    model.add(
        LSTM(
            units=hp.Choice("units", [32, 64, 128]),
            input_shape=(30, 12)
        )
    )

    model.add(
        Dropout(
            hp.Choice("dropout", [0.2, 0.3, 0.5])
        )
    )

    model.add(
        Dense(
            hp.Choice("dense_units", [32, 64]),
            activation="relu"
        )
    )

    model.add(Dense(3, activation="softmax"))

    model.compile(
        optimizer=Adam(
            learning_rate=hp.Choice(
                "learning_rate",
                [0.01, 0.001, 0.0001]
            )
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Hyperparameter Tuner
tuner = kt.RandomSearch(
    build_model,
    objective="val_accuracy",
    max_trials=5,          # Reduced from 10
    overwrite=True,
    directory="tuner_results",
    project_name="lstm_tuning"
)


# Stop if validation doesn't improve
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)


# Start Search
tuner.search(
    X_train,
    y_train,
    epochs=5,              # Reduced from 10
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)


# Best Model
best_model = tuner.get_best_models(num_models=1)[0]


# Best Hyperparameters
best_hp = tuner.get_best_hyperparameters(1)[0]

print("\n========== BEST HYPERPARAMETERS ==========")
print("LSTM Units    :", best_hp.get("units"))
print("Dropout       :", best_hp.get("dropout"))
print("Dense Units   :", best_hp.get("dense_units"))
print("Learning Rate :", best_hp.get("learning_rate"))


# Final Evaluation
loss, accuracy = best_model.evaluate(X_test, y_test)

print("\nFINAL RESULT")
print("Test Loss     :", loss)
print("Test Accuracy :", accuracy)