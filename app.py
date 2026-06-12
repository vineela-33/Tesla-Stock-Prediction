import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
import os
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = load_model(os.path.join(BASE_DIR, 'tesla_lstm_model.keras'))
scaler = pickle.load(open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb'))

st.set_page_config(page_title="TSLA Terminal", page_icon="⚡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

* { font-family: 'Inter', sans-serif; }
.stApp { background: #0A0A0A; color: #E0D5C1; }
.main .block-container { padding: 1.5rem 2.5rem 4rem; max-width: 1200px; }

.terminal-bar {
    background: #111111;
    border: 1px solid #2A2A2A;
    border-radius: 8px;
    padding: 0.8rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 2rem;
}
.terminal-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #F0A500;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    font-weight: 700;
}
.terminal-status {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #4A4A4A;
}

.ticker-display {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    border-bottom: 1px solid #1A1A1A;
    margin-bottom: 2rem;
}
.ticker-symbol {
    font-family: 'Space Mono', monospace;
    font-size: 1rem;
    color: #F0A500;
    letter-spacing: 0.3em;
    margin-bottom: 0.5rem;
}
.ticker-name {
    font-size: 3.5rem;
    font-weight: 600;
    color: #F5F0E8;
    letter-spacing: -0.02em;
    line-height: 1;
    margin-bottom: 0.5rem;
}
.ticker-sub {
    font-size: 0.85rem;
    color: #4A4A4A;
    font-weight: 300;
}

.data-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: #1A1A1A;
    border: 1px solid #1A1A1A;
    border-radius: 8px;
    overflow: hidden;
    margin-bottom: 2rem;
}
.data-cell { background: #0F0F0F; padding: 1.2rem 1.5rem; }
.data-cell-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    color: #4A4A4A;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin-bottom: 0.4rem;
}
.data-cell-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #F0A500;
}
.data-cell-value.green { color: #00C853; }
.data-cell-value.red { color: #FF3D3D; }

.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #4A4A4A;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    padding-bottom: 0.8rem;
    border-bottom: 1px solid #1A1A1A;
    margin-bottom: 1.5rem;
}

.forecast-result {
    background: #0F0F0F;
    border: 1px solid #2A2A2A;
    border-left: 3px solid #F0A500;
    border-radius: 0 8px 8px 0;
    padding: 2rem;
    margin-top: 1.5rem;
    text-align: center;
}
.forecast-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #4A4A4A;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.forecast-price {
    font-family: 'Space Mono', monospace;
    font-size: 3rem;
    font-weight: 700;
    color: #F0A500;
    line-height: 1;
}
.forecast-disclaimer {
    font-size: 0.72rem;
    color: #3A3A3A;
    margin-top: 1rem;
    font-style: italic;
}

.stButton > button {
    width: 100%;
    background: #F0A500 !important;
    color: #0A0A0A !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.9rem !important;
}
.stButton > button:hover {
    background: #FFB800 !important;
    box-shadow: 0 4px 20px rgba(240,165,0,0.3) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="terminal-bar">
    <div class="terminal-title">⚡ TSLA · Neural Forecast Terminal</div>
    <div class="terminal-status">● LIVE DATA · LSTM v2.0 · NASDAQ</div>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = yf.download('TSLA', start='2019-01-01', end='2024-01-01')
    df.columns = df.columns.get_level_values(0)
    return df[['Close', 'High', 'Low', 'Volume']]

df = load_data()
close_df = df[['Close']]
latest = df['Close'].iloc[-1]

st.markdown(f"""
<div class="ticker-display">
    <div class="ticker-symbol">TSLA · NASDAQ</div>
    <div class="ticker-name">Tesla, Inc.</div>
    <div class="ticker-sub">LSTM Neural Network · 30-Day Price Forecasting</div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="data-grid">
    <div class="data-cell">
        <div class="data-cell-label">Last Close</div>
        <div class="data-cell-value">${latest:.2f}</div>
    </div>
    <div class="data-cell">
        <div class="data-cell-label">52W High</div>
        <div class="data-cell-value green">${df['Close'].max():.2f}</div>
    </div>
    <div class="data-cell">
        <div class="data-cell-label">52W Low</div>
        <div class="data-cell-value red">${df['Close'].min():.2f}</div>
    </div>
    <div class="data-cell">
        <div class="data-cell-label">Avg Price</div>
        <div class="data-cell-value">${df['Close'].mean():.2f}</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-header">// Price History · 2019 – 2024</div>', unsafe_allow_html=True)

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=df.index, y=df['Close'],
    fill='tozeroy',
    fillcolor='rgba(240,165,0,0.04)',
    line=dict(color='#F0A500', width=1.5),
    name='TSLA Close'
))
fig1.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#4A4A4A', family='Space Mono'),
    xaxis=dict(gridcolor='rgba(255,255,255,0.03)', tickfont=dict(size=10)),
    yaxis=dict(gridcolor='rgba(255,255,255,0.03)', tickfont=dict(size=10), title='USD'),
    height=350,
    margin=dict(l=0, r=0, t=10, b=0),
    showlegend=False,
    hovermode='x unified'
)
st.plotly_chart(fig1, use_container_width=True)

st.markdown('<div class="section-header">// Neural Forecast · 30-Day Projection</div>', unsafe_allow_html=True)

if st.button("⚡ RUN FORECAST MODEL"):
    with st.spinner("Running LSTM inference..."):
        scaled = scaler.transform(close_df)
        last_60 = scaled[-60:].reshape(1, 60, 1)
        future_preds = []
        batch = last_60.copy()
        for _ in range(30):
            pred = model.predict(batch, verbose=0)
            future_preds.append(pred[0, 0])
            batch = np.append(batch[:, 1:, :], [[pred[0]]], axis=1)

        future_prices = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))
        last_date = close_df.index[-1]
        future_dates = pd.date_range(start=last_date, periods=31, freq='B')[1:]

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=close_df.index[-90:], y=close_df['Close'].iloc[-90:],
            line=dict(color='#F0A500', width=1.5), name='Historical'
        ))
        fig2.add_trace(go.Scatter(
            x=future_dates, y=future_prices.flatten(),
            line=dict(color='#00C853', width=2, dash='dot'),
            name='Forecast',
            fill='tozeroy', fillcolor='rgba(0,200,83,0.04)'
        ))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#4A4A4A', family='Space Mono'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.03)', tickfont=dict(size=10)),
            yaxis=dict(gridcolor='rgba(255,255,255,0.03)', tickfont=dict(size=10), title='USD'),
            height=350,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=10, color='#4A4A4A'))
        )
        st.plotly_chart(fig2, use_container_width=True)

        final_price = future_prices[-1][0]
        direction = "BULLISH ▲" if final_price > latest else "BEARISH ▼"
        dir_color = "#00C853" if final_price > latest else "#FF3D3D"

        st.markdown(f"""
        <div class="forecast-result">
            <div class="forecast-label">30-Day Price Target</div>
            <div class="forecast-price">${final_price:.2f}</div>
            <div style="font-family:'Space Mono',monospace;font-size:0.75rem;
                color:{dir_color};margin-top:0.8rem;letter-spacing:0.1em;">{direction}</div>
            <div class="forecast-disclaimer">
                Model: LSTM · MAE ~$11.93 · Training: 2019–2024<br>
                ⚠ For educational purposes only. Not financial advice.
            </div>
        </div>
        """, unsafe_allow_html=True)
