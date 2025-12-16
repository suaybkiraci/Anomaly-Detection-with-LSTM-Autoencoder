import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import joblib
from preprocessing import create_sliding_windows

model=load_model("lstm_autoencoder.keras", compile=False)
scaler=joblib.load("scaler.save")
X_train=np.load("X_train.npy")

df=pd.read_csv("synthetic_data.csv")
values=df["value"].values.reshape(-1,1)

normalized_values=scaler.transform(values)

WINDOW_SIZE=10

X=create_sliding_windows(normalized_values,WINDOW_SIZE)
X=X.reshape((X.shape[0], X.shape[1], 1))

# Get reconstruction from the model
X_pred=model.predict(X)

mse_list=np.mean(np.square(X-X_pred), axis=(1,2))

# Determine anomaly threshold
threshold=np.percentile(mse_list, 95)

# Identify anomalies
anomalies=mse_list > threshold

df_results=df.iloc[WINDOW_SIZE-1:].copy()
df_results["reconstruction_error"]=mse_list
df_results["anomaly"]=anomalies

df_results.to_csv("anomaly_results.csv", index=False)

# Visualization
plt.figure(figsize=(12,6))
plt.plot(df_results["timestamp"], df_results["value"], label="Value")
plt.scatter(df_results[df_results["anomaly"]]["timestamp"], 
            df_results[df_results["anomaly"]]["value"], 
            color='red', label="Anomalies")
plt.xlabel("Timestamp")
plt.ylabel("Value")
plt.title("Anomaly Detection using LSTM Autoencoder")
plt.legend()
plt.show()

