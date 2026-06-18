import streamlit as st
import pandas as pd

@st.cache_data(show_spinner=False)
def fetch_data(ticker, period):
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval="1d")
        if df.empty:
            return None, "No data found. Check ticker symbol."
        df.reset_index(inplace=True)
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        df = df[["date", "open", "high", "low", "close", "volume"]]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df, None
    except Exception as e:
        return None, f"Unable to fetch real market data for {ticker}: {e}"
