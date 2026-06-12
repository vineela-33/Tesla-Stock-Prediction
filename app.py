import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
from tensorflow.keras.models import load_model

# Load model and scalerp
model = load_model('tesla_lstm_model.keras')
scaler = pickle.load(open('scaler.pkl', 'rb'))

st.set_page_config(page_title="Tesla Stock Predictor", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&display=swap');
* { font-family: 'DM Sans', sans-serif; }
.stApp { background: #070B14; color: #E8EDF5; }
.main .block-container { padding: 2rem 3rem; }
.hero { text-align: center; padding: 2rem 0; }
.hero h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 3rem !important;
    background: linear-gradient(135deg, #FFFFFF, #00D2FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
}
.metric-card {
    background: rgba(0,210,255,0.05);
    border: 1px solid rgba(0,210,255,0.2);
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00D2FF;
}
.metric-label {
    font-size: 0.75rem;
    color: #6B7FA3;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# Hero
st.markdown("""
<div class="hero">
    <div style="color:#00D2FF;font-size:0.7rem;letter-spacing:0.2em;text-transform:uppercase;margin-bottom:0.5rem">
        ⚡ AI-Powered Forecasting
    </div>
    <h1>Tesla Stock Predictor</h1>
    <p style="color:#6B7FA3">LSTM Neural Network powered stock price forecasting</p>
</div>
""", unsafe_allow_html=True)

# Fetch live data
@st.cache_data
def load_data():
    df = yf.download('TSLA', start='2019-01-01', end='2024-01-01')
    df.columns = df.columns.get_level_values(0)
    return df[['Close']]

df = load_data()

# Metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">${df['Close'].iloc[-1]:.2f}</div>
        <div class="metric-label">Latest Price</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">${df['Close'].max():.2f}</div>
        <div class="metric-label">All Time High</div>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">${df['Close'].min():.2f}</div>
        <div class="metric-label">All Time Low</div>
    </div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">{len(df)}</div>
        <div class="metric-label">Trading Days</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Historical chart
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=df.index, y=df['Close'],
    line=dict(color='#00D2FF', width=1.5),
    name='Close Price'
))
fig1.update_layout(
    title='Tesla Historical Stock Price',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#E8EDF5'),
    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Price (USD)'),
    height=400
)
st.plotly_chart(fig1, use_container_width=True)

# Forecast button
if st.button("🔮 Generate 30-Day Forecast", use_container_width=True):
    with st.spinner("LSTM model predicting..."):
        scaled = scaler.transform(df)
        last_60 = scaled[-60:].reshape(1, 60, 1)
        future_preds = []
        batch = last_60.copy()
        for _ in range(30):
            pred = model.predict(batch, verbose=0)
            future_preds.append(pred[0,0])
            batch = np.append(batch[:,1:,:], [[pred[0]]], axis=1)

        future_prices = scaler.inverse_transform(
            np.array(future_preds).reshape(-1,1)
        )
        last_date = df.index[-1]
        future_dates = pd.date_range(start=last_date, periods=31, freq='B')[1:]

        # Forecast chart
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df.index[-60:], y=df['Close'].iloc[-60:],
            line=dict(color='#00D2FF', width=2),
            name='Historical'
        ))
        fig2.add_trace(go.Scatter(
            x=future_dates, y=future_prices.flatten(),
            line=dict(color='#00FF88', width=2, dash='dash'),
            name='30-Day Forecast'
        ))
        fig2.update_layout(
            title='30-Day Price Forecast',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#E8EDF5'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Price (USD)'),
            height=400
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown(f"""
        <div style="background:rgba(0,255,136,0.05);border:1px solid rgba(0,255,136,0.2);
        border-radius:16px;padding:1.5rem;text-align:center;margin-top:1rem;">
            <div style="color:#00FF88;font-size:0.7rem;letter-spacing:0.2em;text-transform:uppercase">
                30-Day Forecast
            </div>
            <div style="font-family:'Syne',sans-serif;font-size:2.5rem;font-weight:800;color:#00FF88">
                ${future_prices[-1][0]:.2f}
            </div>
            <div style="color:#6B7FA3;font-size:0.85rem;margin-top:0.5rem">
                ⚠️ For educational purposes only. Not financial advice.
            </div>
        </div>
        """, unsafe_allow_html=True)