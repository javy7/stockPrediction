import pandas as pd
from cnn import cnn_acc
from rnn import rnn_acc
from lstm import lstm_acc
from cnn import cnn_acc, cnn_precision, cnn_recall, cnn_f1
from rnn import rnn_acc, rnn_precision, rnn_recall, rnn_f1
from lstm import lstm_acc, lstm_precision, lstm_recall, lstm_f1

# Results obtained after evaluating each model
results = {
    "Model": ["CNN", "RNN", "LSTM"],
    "Accuracy": [cnn_acc, rnn_acc, lstm_acc],
    "Precision": [cnn_precision, rnn_precision, lstm_precision],
    "Recall": [cnn_recall, rnn_recall, lstm_recall],
    "F1-Score": [cnn_f1, rnn_f1, lstm_f1],
}

comparison_df = pd.DataFrame(results)

print(comparison_df)

# Best model based on F1-score
best_model = comparison_df.loc[comparison_df["F1-Score"].idxmax()]

print("\nBest Model")
print(best_model)