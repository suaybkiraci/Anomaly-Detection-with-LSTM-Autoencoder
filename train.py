import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Load preprocessed data
X_train = np.load("X_train.npy")

timesteps = X_train.shape[1] # window size
input_dim = X_train.shape[2] # number of features

# LSTM Autoencoder Model Definition
inputs = Input(shape=(timesteps, input_dim))
encoded = LSTM(64, activation='relu', return_sequences=False)(inputs)
latent = RepeatVector(timesteps)(encoded)
decoded = LSTM(64, activation='relu', return_sequences=True)(latent)
outputs = TimeDistributed(Dense(input_dim))(decoded)

autoencoder = Model(inputs, outputs)
autoencoder.compile(optimizer='adam', loss='mse')
early_stopping = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

# Model Training
history = autoencoder.fit(X_train, X_train, epochs=50, batch_size=32, callbacks=[early_stopping], shuffle=True)

plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.show()

# Save the trained model
autoencoder.save("lstm_autoencoder.keras")