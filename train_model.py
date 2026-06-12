import tensorflow as tf
import pickle

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Dense,
    Dropout
)
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Constants
VOCAB_SIZE = 10000
MAX_LENGTH = 200
EMBED_DIM = 64


# Load Dataset
print("Loading IMDB Dataset...")

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)


# Padding
X_train = pad_sequences(
    X_train,
    maxlen=MAX_LENGTH
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LENGTH
)


# Build GRU Model
model = Sequential([
    Embedding(
        VOCAB_SIZE,
        EMBED_DIM
    ),

    GRU(
        64
    ),

    Dropout(
        0.5
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])


# Compile
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# Train
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.2
)


# Evaluate
loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(
    f"Test Accuracy: {accuracy:.4f}"
)


# Save Model
model.save(
    "gru_model.keras"
)


# Save Dictionary
word_index = imdb.get_word_index()

with open(
    "word_index.pkl",
    "wb"
) as file:
    pickle.dump(
        word_index,
        file
    )


# Save History
with open(
    "history.pkl",
    "wb"
) as file:
    pickle.dump(
        history.history,
        file
    )


# Save Metrics
metrics = {
    "accuracy": accuracy,
    "loss": loss
}

with open(
    "metrics.pkl",
    "wb"
) as file:
    pickle.dump(
        metrics,
        file
    )


print(
    "GRU Model Training Completed!"
)