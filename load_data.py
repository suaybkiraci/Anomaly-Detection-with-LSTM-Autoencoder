"""
Anomaly Detection with LSTM Autoencoder

Problem Definition: our model will learn normal patterns and identify deviations as anomalies.

dataset:  
    - sinus wave with injected anomalies
    - anomalies are in 3 areas: (positive spike, negative spike)
    - hourly data, 1000 timesteps for each hour

plan:
    load_data.py: synthetic data generation, csv saving and visualization
    preprocessing.py: data normalization, sliding window
    train.py: LSTM autoencoder model definition, training
    test.py: Reconstruction error calculation, anomaly detection, visualization


libraries:
    pip install numpy pandas matplotlib scikit-learn tensorflow

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

#timesteps (0 to 999)
t=np.arange(0, 1000)

data=np.sin(0.02*t) + 0.1 * np.random.normal(size=len(t))  #base sinusoidal wave

data[200:210]+=2  #positive spike anomaly
data[500:510]-=3  #negative spike anomaly
data[800:805]+=1.5 

df=pd.DataFrame(
    {
        "timestamp": pd.date_range(start="2025-12-16", periods=len(t), freq="H"),
        "value": data
    }
)
print(df.head())

#save to csv
df.to_csv("synthetic_data.csv", index=False)

#visualization
plt.figure()
plt.plot(df["timestamp"], df["value"], label="Value")
plt.xlabel("Timestamp")
plt.ylabel("Value")
plt.title("Synthetic Time Series Data with Anomalies")
plt.legend()
plt.show()