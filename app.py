import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import time
import os
import random

# Silence TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.preprocessing import StandardScaler
from vnstock import Vnstock
from industry_tickers import INDUSTRY_TICKERS

# ----------------- CONFIGURATION & APP INITIALIZATION -----------------
st.set_page_config(
    page_title="LSTM-GRU Portfolio Optimization",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling (Glassmorphism & Dark Aesthetics)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main {
        background-color: #0E1117;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 700;
        color: #00e676;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 14px;
        color: #B0BEC5;
    }
    /* Glassmorphic Widget Card */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(5px);
    }
    .metric-title {
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #8A9A86;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 30px;
        font-weight: bold;
        color: #00E676;
    }
    .metric-sub {
        font-size: 12px;
        color: #78909C;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State Variables
if "raw_data" not in st.session_state:
    st.session_state.raw_data = None
if "selected_tickers" not in st.session_state:
    st.session_state.selected_tickers = []
if "top_assets" not in st.session_state:
    st.session_state.top_assets = []
if "sharpe_ratios" not in st.session_state:
    st.session_state.sharpe_ratios = None
if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "test_weights" not in st.session_state:
    st.session_state.test_weights = None
if "history" not in st.session_state:
    st.session_state.history = None
if "dates" not in st.session_state:
    st.session_state.dates = None
if "y_test" not in st.session_state:
    st.session_state.y_test = None
if "actual_test_returns" not in st.session_state:
    st.session_state.actual_test_returns = None

# Helper function to seed TensorFlow and NumPy
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# ----------------- DATA DOWNLOAD WITH CACHING -----------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_ticker(ticker, start_date, end_date):
    """
    Downloads stock data for a single ticker and caches it.
    Caching per ticker prevents full downloads if list changes slightly.
    """
    try:
        stock = Vnstock().stock(symbol=ticker, source="KBS")
        df = stock.quote.history(start=start_date, end=end_date, interval="1D")
        if df is None or df.empty:
            return None
        df = df.copy()
        df["ticker"] = ticker
        
        # Unify time column name
        if "time" not in df.columns:
            if "date" in df.columns:
                df["time"] = df["date"]
            elif "datetime" in df.columns:
                df["time"] = df["datetime"]
            else:
                return None
        
        keep_cols = [c for c in ["time", "open", "high", "low", "close", "volume", "ticker"] if c in df.columns]
        df = df[keep_cols]
        return df
    except Exception:
        return None

def fetch_all_tickers(tickers, start_date, end_date):
    """
    Sequentially downloads a list of tickers, updating a Streamlit progress bar.
    """
    all_data = []
    failed_tickers = []
    
    progress_bar = st.progress(0.0)
    status_text = st.empty()
    
    for i, ticker in enumerate(tickers):
        status_text.text(f"Đang tải dữ liệu {ticker}... ({i+1}/{len(tickers)})")
        df = fetch_single_ticker(ticker, start_date, end_date)
        if df is not None:
            all_data.append(df)
        else:
            failed_tickers.append(ticker)
        progress_bar.progress((i + 1) / len(tickers))
        time.sleep(0.1)  # Rate limiting safety
        
    status_text.empty()
    progress_bar.empty()
    return all_data, failed_tickers

# ----------------- FEATURE ENGINEERING & MODEL PREPARATION -----------------
def compute_rsi(price_df, period=14):
    delta = price_df.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def build_features(price_df, return_df):
    common_idx = price_df.index.intersection(return_df.index)
    price_df = price_df.loc[common_idx].copy()
    return_df = return_df.loc[common_idx].copy()

    price_df = price_df.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    return_df = return_df.replace([np.inf, -np.inf], np.nan).fillna(0)

    feat_list = []

    ret_1 = return_df.copy()
    ret_1.columns = [f"{c}_ret1" for c in ret_1.columns]
    feat_list.append(ret_1)

    ret_5 = price_df.pct_change(5)
    ret_5.columns = [f"{c}_ret5" for c in ret_5.columns]
    feat_list.append(ret_5)

    ret_10 = price_df.pct_change(10)
    ret_10.columns = [f"{c}_ret10" for c in ret_10.columns]
    feat_list.append(ret_10)

    ma5_ratio = price_df / (price_df.rolling(5, min_periods=5).mean() + 1e-9) - 1
    ma5_ratio.columns = [f"{c}_ma5_ratio" for c in ma5_ratio.columns]
    feat_list.append(ma5_ratio)

    ma10_ratio = price_df / (price_df.rolling(10, min_periods=10).mean() + 1e-9) - 1
    ma10_ratio.columns = [f"{c}_ma10_ratio" for c in ma10_ratio.columns]
    feat_list.append(ma10_ratio)

    vol5 = return_df.rolling(5, min_periods=5).std()
    vol5.columns = [f"{c}_vol5" for c in vol5.columns]
    feat_list.append(vol5)

    vol10 = return_df.rolling(10, min_periods=10).std()
    vol10.columns = [f"{c}_vol10" for c in vol10.columns]
    feat_list.append(vol10)

    mom5 = price_df.pct_change(5)
    mom5.columns = [f"{c}_mom5" for c in mom5.columns]
    feat_list.append(mom5)

    rsi14 = compute_rsi(price_df, period=14) / 100.0
    rsi14.columns = [f"{c}_rsi14" for c in rsi14.columns]
    feat_list.append(rsi14)

    features = pd.concat(feat_list, axis=1)
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.dropna(axis=0, how="any")

    return features

def create_sequences_and_targets(features_df, target_returns_df, window_size, horizon=5):
    X, y, dates = [], [], []
    feat_values = features_df.values.astype(np.float32)
    target_values = target_returns_df.values.astype(np.float32)
    idx = features_df.index

    for i in range(len(features_df) - window_size - horizon + 1):
        X.append(feat_values[i:i + window_size])
        y.append(target_values[i + window_size:i + window_size + horizon].mean(axis=0))
        dates.append(idx[i + window_size + horizon - 1])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), pd.Index(dates)

# Loss builder
def make_sharpe_loss(rf_annual, trading_days, lambda_entropy=0.01):
    def sharpe_loss(y_true, y_pred):
        portfolio_returns = K.sum(y_true * y_pred, axis=1)
        portfolio_returns = portfolio_returns - (rf_annual / trading_days)
        mean_returns = K.mean(portfolio_returns)
        std_returns = K.std(portfolio_returns)
        sharpe = mean_returns / (std_returns + 1e-9)
        entropy = -K.sum(y_pred * K.log(y_pred + 1e-9), axis=1)
        entropy = K.mean(entropy)
        return -sharpe - lambda_entropy * entropy
    return sharpe_loss

# Model Builder
def build_lstm_gru_model(timesteps, n_features, n_assets, lstm_units=96, gru_units=48):
    model = Sequential([
        Input(shape=(timesteps, n_features)),
        LSTM(
            lstm_units,
            return_sequences=True,
            activation="tanh",
            recurrent_activation="sigmoid"
        ),
        Dropout(0.2),
        GRU(
            gru_units,
            return_sequences=False,
            activation="tanh",
            recurrent_activation="sigmoid"
        ),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.1),
        Dense(n_assets, activation="softmax")
    ])
    return model

# Streamlit Training Callback for Live Updates
class StreamlitTrainingCallback(tf.keras.callbacks.Callback):
    def __init__(self, epochs, progress_bar, status_text):
        super().__init__()
        self.epochs = epochs
        self.progress_bar = progress_bar
        self.status_text = status_text
        
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get('val_loss', 0)
        train_loss = logs.get('loss', 0)
        self.progress_bar.progress((epoch + 1) / self.epochs)
        self.status_text.markdown(
            f"**Huấn luyện:** Epoch `{epoch+1}/{self.epochs}`  "
            f"| Train Loss: `{train_loss:.4f}` | Val Loss: `{val_loss:.4f}`"
        )

# ----------------- SIDEBAR INTERFACE -----------------
st.sidebar.markdown("<h2 style='text-align: center; color: #4CAF50;'>⚙️ Cấu Hình</h2>", unsafe_allow_html=True)

# 1. Asset & Industry Selection
st.sidebar.subheader("🗂️ Nhóm Ngành & Cổ Phiếu")
industry = st.sidebar.selectbox("Chọn Nhóm Ngành", list(INDUSTRY_TICKERS.keys()), index=0)
top_n = st.sidebar.slider("Số Cổ Phiếu Lọc (Sharpe Ratio)", 3, 15, 10)

# 2. Date Selection
st.sidebar.subheader("📅 Khoảng Thời Gian")
train_start = st.sidebar.date_input("Huấn Luyện - Bắt Đầu", value=pd.to_datetime("2015-01-01"))
train_end = st.sidebar.date_input("Huấn Luyện - Kết Thúc", value=pd.to_datetime("2024-12-31"))
test_start = st.sidebar.date_input("Kiểm Thử - Bắt Đầu", value=pd.to_datetime("2025-01-01"))
test_end = st.sidebar.date_input("Kiểm Thử - Kết Thúc", value=pd.to_datetime("2025-12-31"))

# 3. Model Hyperparameters
st.sidebar.subheader("🤖 Tham Số Học Máy")
window_size = st.sidebar.number_input("Window Size (Ngày)", min_value=5, max_value=60, value=30)
horizon = st.sidebar.number_input("Horizon (Ngày dự báo)", min_value=1, max_value=20, value=5)
epochs = st.sidebar.number_input("Epochs", min_value=10, max_value=300, value=100)
batch_size = st.sidebar.number_input("Batch Size", min_value=8, max_value=128, value=32)
learning_rate = st.sidebar.number_input("Learning Rate", min_value=1e-5, max_value=1e-2, value=0.0005, format="%.5f")
seed = st.sidebar.number_input("Random Seed", value=42)

# 4. Portfolio Settings
st.sidebar.subheader("💰 Thiết Lập Danh Mục")
rf_annual = st.sidebar.number_input("Lãi Suất Phi Rủi Ro/Năm", value=0.045, format="%.4f")
trading_days = st.sidebar.number_input("Số Ngày Giao Dịch/Năm", value=252)

# Verify periods do not overlap incorrectly
if train_end >= test_start:
    st.sidebar.error("Lỗi: Ngày kết thúc Huấn luyện phải nhỏ hơn ngày bắt đầu Kiểm thử.")

# ----------------- MAIN PANEL INTERFACE -----------------
st.markdown("<h1 style='text-align: center; color: #FFFFFF;'>📈 LSTM-GRU Portfolio Optimization Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #B0BEC5;'>Tối ưu hóa phân bổ danh mục đầu tư năng động dựa trên mạng LSTM-GRU & Sharpe Loss</p>", unsafe_allow_html=True)
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📊 Dữ Liệu & Chọn Cổ Phiếu", "🧠 Huấn Luyện Mô Hình", "🏆 Tối Ưu Hóa & Kết Quả"])

# --- TAB 1: DATA & ASSET SELECTION ---
with tab1:
    st.subheader("1. Tải dữ liệu giá lịch sử")
    
    col1, col2 = st.columns([3, 1])
    tickers = INDUSTRY_TICKERS[industry]
    col1.markdown(f"**Nhóm ngành đã chọn:** `{industry}` | **Tổng số mã:** `{len(tickers)}` cổ phiếu.")
    
    start_dl = col2.button("Tải Dữ Liệu Ngành", use_container_width=True)
    
    if start_dl or st.session_state.raw_data is not None:
        if start_dl:
            # Clean session state to avoid stale runs
            st.session_state.trained_model = None
            st.session_state.test_weights = None
            
            with st.spinner("Đang tải dữ liệu chứng khoán từ KBS API..."):
                # Download using the safe single-tickercached function
                all_data, failed_tickers = fetch_all_tickers(tickers, train_start, test_end)
                
            if all_data:
                st.session_state.raw_data = pd.concat(all_data, ignore_index=True)
                st.session_state.selected_tickers = sorted(list(set(st.session_state.raw_data["ticker"].unique())))
                st.success(f"Tải thành công: {len(st.session_state.selected_tickers)} mã. Thất bại: {len(failed_tickers)} mã.")
                if failed_tickers:
                    st.info(f"Các mã lỗi: {failed_tickers}")
            else:
                st.error("Không tải được dữ liệu cho bất kỳ mã nào. Vui lòng kiểm tra lại kết nối mạng hoặc thử lại.")
                st.stop()
                
        # Display dataset preview
        raw_df = st.session_state.raw_data
        st.dataframe(raw_df.head(), use_container_width=True)
        
        # 2. Sharpe Ratio Analysis
        st.subheader("2. Phân tích Sharpe Ratio & Lọc cổ phiếu")
        
        # Pivot the dataframe for closing prices
        pivot_df = raw_df.pivot_table(
            index="time",
            columns="ticker",
            values="close",
            aggfunc="last"
        ).sort_index()
        
        pivot_df.index = pd.to_datetime(pivot_df.index)
        pivot_filled = pivot_df.ffill()
        returns_df = pivot_filled.pct_change()
        returns_df = returns_df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
        
        # Filter for train period
        train_rets = returns_df.loc[str(train_start):str(train_end)]
        
        if train_rets.empty:
            st.error("Dữ liệu trong giai đoạn Huấn Luyện trống. Vui lòng kéo rộng khoảng thời gian Huấn Luyện.")
            st.stop()
            
        # Compute Sharpe ratio
        rf_daily = rf_annual / trading_days
        mean_ret = train_rets.mean()
        std_ret = train_rets.std().replace(0, np.nan)
        sharpe_ratio = ((mean_ret - rf_daily) / std_ret).dropna().sort_values(ascending=False)
        
        st.session_state.sharpe_ratios = sharpe_ratio
        
        # Filter top N
        top_assets = sharpe_ratio.head(top_n).index.tolist()
        st.session_state.top_assets = top_assets
        
        st.markdown(f"**Top {top_n} mã có Sharpe Ratio tốt nhất:** {top_assets}")
        
        # Plot Sharpe Ratios using Plotly
        fig_sharpe = go.Figure()
        colors = ['#00e676' if asset in top_assets else '#37474F' for asset in sharpe_ratio.index]
        fig_sharpe.add_trace(go.Bar(
            x=sharpe_ratio.index,
            y=sharpe_ratio.values,
            marker_color=colors,
            name="Sharpe Ratio"
        ))
        fig_sharpe.update_layout(
            title=f"Phân tích Sharpe Ratio của các mã thuộc nhóm {industry} (Train Period)",
            xaxis_title="Mã Cổ Phiếu",
            yaxis_title="Sharpe Ratio (Daily)",
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_sharpe, use_container_width=True)

# --- TAB 2: MODEL TRAINING ---
with tab2:
    st.subheader("Huấn luyện mạng LSTM-GRU")
    
    if st.session_state.raw_data is None:
        st.warning("Vui lòng tải dữ liệu ở Tab 1 trước khi bắt đầu huấn luyện.")
    else:
        # Prepare datasets
        raw_df = st.session_state.raw_data
        top_assets = st.session_state.top_assets
        
        # Pivot table of clean prices & returns
        pivot_df = raw_df.pivot_table(index="time", columns="ticker", values="close", aggfunc="last").sort_index()
        pivot_df.index = pd.to_datetime(pivot_df.index)
        
        # Clean price data
        price_clean = pivot_df[top_assets].copy()
        returns_clean = price_clean.ffill().pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Train / Test split
        train_prices = price_clean.loc[str(train_start):str(train_end)].ffill().bfill()
        test_prices = price_clean.loc[str(test_start):str(test_end)].ffill().bfill()
        
        train_returns = returns_clean.loc[str(train_start):str(train_end)].fillna(0)
        test_returns = returns_clean.loc[str(test_start):str(test_end)].fillna(0)
        
        # Feature engineering
        train_features = build_features(train_prices, train_returns)
        test_features = build_features(test_prices, test_returns)
        
        # Scale
        scaler = StandardScaler()
        train_feat_scaled = pd.DataFrame(scaler.fit_transform(train_features), index=train_features.index, columns=train_features.columns)
        test_feat_scaled = pd.DataFrame(scaler.transform(test_features), index=test_features.index, columns=test_features.columns)
        
        # Target align
        train_target = train_returns.loc[train_feat_scaled.index].copy()
        test_target = test_returns.loc[test_feat_scaled.index].copy()
        
        # Build sequences
        X_train, y_train, train_seq_dates = create_sequences_and_targets(train_feat_scaled, train_target, window_size, horizon)
        X_test, y_test, test_seq_dates = create_sequences_and_targets(test_feat_scaled, test_target, window_size, horizon)
        
        # Inform inputs
        st.markdown(f"**Kích thước tập dữ liệu:**")
        col_s1, col_s2 = st.columns(2)
        col_s1.markdown(f"- X_train: `{X_train.shape}` | y_train: `{y_train.shape}`")
        col_s2.markdown(f"- X_test: `{X_test.shape}` | y_test: `{y_test.shape}`")
        
        st.markdown("---")
        
        # Trigger training
        start_train = st.button("Bắt Đầu Huấn Luyện (Start Training)", type="primary")
        
        if start_train:
            set_seed(seed)
            
            # Setup callback containers
            prog_bar = st.progress(0.0)
            status_text = st.empty()
            
            # Build and compile Keras model
            model = build_lstm_gru_model(
                timesteps=X_train.shape[1],
                n_features=X_train.shape[2],
                n_assets=y_train.shape[1]
            )
            
            loss_func = make_sharpe_loss(rf_annual, trading_days)
            model.compile(optimizer=Adam(learning_rate=learning_rate), loss=loss_func)
            
            # Train
            st_callback = StreamlitTrainingCallback(epochs, prog_bar, status_text)
            callbacks = [
                st_callback,
                EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
            ]
            
            history = model.fit(
                X_train,
                y_train,
                epochs=epochs,
                batch_size=batch_size,
                shuffle=False,
                validation_split=0.2,
                callbacks=callbacks,
                verbose=0
            )
            
            prog_bar.empty()
            status_text.empty()
            st.success("Huấn luyện hoàn tất thành công!")
            
            # Run predictions
            pred_weights = model.predict(X_test, verbose=0)
            
            # Save objects in Session State
            st.session_state.trained_model = model
            st.session_state.scaler = scaler
            st.session_state.test_weights = pred_weights
            st.session_state.history = history.history
            st.session_state.dates = test_seq_dates
            st.session_state.y_test = y_test
            st.session_state.actual_test_returns = test_returns.loc[test_seq_dates]
            
        # Display training loss graph if available
        if st.session_state.history is not None:
            hist = st.session_state.history
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(y=hist['loss'], mode='lines', name='Train Loss', line=dict(color='#00e676')))
            fig_loss.add_trace(go.Scatter(y=hist['val_loss'], mode='lines', name='Val Loss', line=dict(color='#ff9100')))
            fig_loss.update_layout(
                title="Đồ thị Lịch sử Loss (Sharpe Loss)",
                xaxis_title="Epochs",
                yaxis_title="Loss",
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_loss, use_container_width=True)

# --- TAB 3: OPTIMIZATION & RESULTS ---
with tab3:
    st.subheader("Kết quả tối ưu hóa danh mục đầu tư")
    
    if st.session_state.test_weights is None:
        st.warning("Vui lòng huấn luyện mô hình ở Tab 2 trước khi xem kết quả.")
    else:
        pred_weights = st.session_state.test_weights
        dates = st.session_state.dates
        top_assets = st.session_state.top_assets
        y_test = st.session_state.y_test
        actual_test_rets = st.session_state.actual_test_returns
        
        # Build weight DataFrame
        weights_df = pd.DataFrame(pred_weights, index=dates, columns=top_assets)
        
        # 1. Show Average Weights
        avg_weights = weights_df.mean().sort_values(ascending=False).reset_index()
        avg_weights.columns = ["Asset", "Tỷ trọng trung bình"]
        
        col_res1, col_res2 = st.columns([1, 1])
        
        with col_res1:
            st.markdown("**Bảng tỷ trọng phân bổ trung bình:**")
            st.dataframe(avg_weights.style.format({"Tỷ trọng trung bình": "{:.2%}"}), use_container_width=True)
            
        with col_res2:
            # Pie chart for average weights
            fig_pie = px.pie(
                avg_weights,
                values="Tỷ trọng trung bình",
                names="Asset",
                title="Cơ cấu phân bổ tài sản trung bình",
                template="plotly_dark",
                color_discrete_sequence=px.colors.sequential.Greens_r
            )
            fig_pie.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("---")
        
        # 2. Dynamic weights area chart
        st.markdown("**Đồ thị tỷ trọng phân bổ động theo thời gian:**")
        fig_area = go.Figure()
        for asset in top_assets:
            fig_area.add_trace(go.Scatter(
                x=weights_df.index,
                y=weights_df[asset],
                mode='lines',
                stackgroup='one',
                name=asset
            ))
        fig_area.update_layout(
            title="Sự biến động tỷ trọng các cổ phiếu theo thời gian",
            xaxis_title="Ngày",
            yaxis_title="Tỷ Trọng Phân Bổ",
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_area, use_container_width=True)
        
        st.markdown("---")
        
        # 3. Backtesting Performance Comparison
        # Compute portfolio returns (based on target returns for comparison with notebook)
        y_test_df = pd.DataFrame(y_test, index=dates, columns=top_assets)
        opt_rets_target = (weights_df * y_test_df).sum(axis=1)
        
        # Standard annualized metrics on the test target returns
        er_target = opt_rets_target.mean() * trading_days
        std_target = opt_rets_target.std() * np.sqrt(trading_days)
        sharpe_target = (er_target - rf_annual) / (std_target + 1e-12)
        
        # Real-time actual daily return backtesting
        opt_rets_actual = (weights_df * actual_test_rets).sum(axis=1)
        eq_rets_actual = (actual_test_rets * (1.0 / len(top_assets))).sum(axis=1)
        
        # Actual annualized metrics
        opt_er_actual = opt_rets_actual.mean() * trading_days
        opt_std_actual = opt_rets_actual.std() * np.sqrt(trading_days)
        opt_sharpe_actual = (opt_er_actual - rf_annual) / (opt_std_actual + 1e-12)
        
        eq_er_actual = eq_rets_actual.mean() * trading_days
        eq_std_actual = eq_rets_actual.std() * np.sqrt(trading_days)
        eq_sharpe_actual = (eq_er_actual - rf_annual) / (eq_std_actual + 1e-12)
        
        # Display glassmorphic cards
        col_m1, col_m2, col_m3 = st.columns(3)
        
        with col_m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Lợi nhuận kỳ vọng năm</div>
                <div class="metric-value">{opt_er_actual:.2%}</div>
                <div class="metric-sub">EW Benchmark: {eq_er_actual:.2%}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col_m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Độ lệch chuẩn năm (Rủi ro)</div>
                <div class="metric-value" style="color: #FF5252;">{opt_std_actual:.2%}</div>
                <div class="metric-sub" style="color: #78909C;">EW Benchmark: {eq_std_actual:.2%}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col_m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Sharpe Ratio Năm</div>
                <div class="metric-value" style="color: #40C4FF;">{opt_sharpe_actual:.2f}</div>
                <div class="metric-sub" style="color: #78909C;">EW Benchmark: {eq_sharpe_actual:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Display comparison table
        perf_data = {
            "Chỉ số (Annualized)": [
                "Lợi Nhuận Kỳ Vọng (Expected Return)",
                "Rủi Ro (Standard Deviation)",
                "Tỷ Suất Sharpe (Sharpe Ratio)"
            ],
            "LSTM-GRU Dynamic Portfolio": [
                f"{opt_er_actual:.2%}",
                f"{opt_std_actual:.2%}",
                f"{opt_sharpe_actual:.2f}"
            ],
            "Equal-Weighted Portfolio (EW)": [
                f"{eq_er_actual:.2%}",
                f"{eq_std_actual:.2%}",
                f"{eq_sharpe_actual:.2f}"
            ]
        }
        st.markdown("**Bảng so sánh hiệu suất hoạt động thực tế:**")
        st.table(pd.DataFrame(perf_data))
        
        # Cumulative return chart
        cum_opt = (1 + opt_rets_actual).cumprod() - 1
        cum_eq = (1 + eq_rets_actual).cumprod() - 1
        
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(x=dates, y=cum_opt, mode='lines', name='LSTM-GRU Dynamic Portfolio', line=dict(color='#00e676', width=2.5)))
        fig_cum.add_trace(go.Scatter(x=dates, y=cum_eq, mode='lines', name='Equal-Weighted Portfolio', line=dict(color='#B0BEC5', width=1.5, dash='dash')))
        
        fig_cum.update_layout(
            title="Đồ thị Tăng trưởng Lợi nhuận tích lũy (Cumulative Returns) giai đoạn Kiểm thử",
            xaxis_title="Thời gian",
            yaxis_title="Lợi nhuận tích lũy (%)",
            yaxis=dict(tickformat=".0%"),
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_cum, use_container_width=True)
