import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import joblib

df=pd.read_csv("synthetic_data.csv")

values=df["value"].values.reshape(-1,1)

# Normalize the data
scaler=MinMaxScaler()
normalized_values=scaler.fit_transform(values)
joblib.dump(scaler, "scaler.save")  #save the scaler for later use

# Sliding window function
def create_sliding_windows(data, window_size):
    """
    Windows the data for LSTM input.
    """
    windows=[]
    for i in range(len(data) - window_size + 1):
        windows.append(data[i:i + window_size])
    return np.array(windows)

window_size=10
X=create_sliding_windows(normalized_values, window_size)

X= X.reshape((X.shape[0], X.shape[1], 1))

np.save("X_train.npy", X)  #save the preprocessed data
