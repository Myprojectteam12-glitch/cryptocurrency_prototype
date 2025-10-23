import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from datetime import datetime

# ----------------- Fetch Crypto Data -----------------
def get_crypto_data(crypto="bitcoin", days=90):
    url = f"https://api.coingecko.com/api/v3/coins/{crypto}/market_chart?vs_currency=usd&days={days}"
    response = requests.get(url).json()
    prices = response["prices"]
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df

# ----------------- Prepare Data for LSTM -----------------
def prepare_data(prices, time_steps=60):
    data = prices.values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(time_steps, len(scaled_data)):
        X.append(scaled_data[i-time_steps:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    return X, y, scaler

# ----------------- Build LSTM Model -----------------
def build_lstm(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(50))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mean_squared_error")
    return model

# ----------------- Streamlit App -----------------
st.title("📈 Advanced Crypto Price Prediction App")
st.write("Predict cryptocurrency prices using *LSTM Neural Network*")

crypto_list = ["bitcoin", "ethereum", "dogecoin", "solana"]
crypto = st.selectbox("Select Cryptocurrency:", crypto_list)
days = st.slider("Number of past days for analysis:", 60, 365, 120)
future_days = st.slider("Predict next N days:", 1, 7, 3)

if st.button("Fetch & Predict"):
    with st.spinner("Fetching and processing data..."):
        df = get_crypto_data(crypto, days)
        st.subheader(f"📊 Historical Prices for {crypto.capitalize()}")
        st.line_chart(df.set_index("timestamp")["price"])

        prices = df["price"]
        X, y, scaler = prepare_data(prices)
        
        model = build_lstm((X.shape[1], 1))
        model.fit(X, y, epochs=10, batch_size=32, verbose=0)
        
        # Predict next N days
        last_60 = X[-1]
        predictions = []
        current_input = last_60.reshape(1, X.shape[1], 1)

        for _ in range(future_days):
            pred = model.predict(current_input)[0][0]
            predictions.append(pred)
            current_input = np.append(current_input[:, 1:, :], [[[pred]]], axis=1)

        predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

    st.success("✅ Prediction Completed!")
    st.subheader(f"Next {future_days} Day Predictions:")
    for i, price in enumerate(predictions, start=1):
        st.write(f"Day {i}: *${price[0]:.2f}*")

    # Plot Predictions
    fig, ax = plt.subplots()
    ax.plot(df["timestamp"], df["price"], label="Historical Price")
    future_dates = [df["timestamp"].iloc[-1] + pd.Timedelta(days=i) for i in range(1, future_days+1)]
    ax.plot(future_dates, predictions, marker="o", color="red", label="Predicted Price")
    ax.legend()
    st.pyplot(fig)