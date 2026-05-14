"""
Real-Time Fraud Detection Dashboard with Streamlit
Features:
- Live transaction simulation
- Fraud probability trends
- Risk monitoring
- Model performance metrics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
from collections import deque
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .fraud-alert {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 15px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .safe-alert {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 15px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained fraud detection model."""
    model_path = "models"
    if not Path(f"{model_path}/fraud_model.pkl").exists():
        st.error("Model not found! Run train_model.py first.")
        st.stop()
    
    model = joblib.load(f"{model_path}/fraud_model.pkl")
    scaler = joblib.load(f"{model_path}/scaler.pkl")
    feature_names = joblib.load(f"{model_path}/feature_names.pkl")
    return model, scaler, feature_names


@st.cache_data
def load_sample_data():
    """Load sample transactions for simulation."""
    df = pd.read_csv("data/creditcard.csv")
    return df


def generate_transaction(df, fraud_prob=0.02):
    """Generate a simulated transaction."""
    # Decide if fraud or legitimate
    is_fraud = np.random.random() < fraud_prob
    
    # Sample from real data
    if is_fraud:
        sample = df[df['Class'] == 1].sample(1).iloc[0]
    else:
        sample = df[df['Class'] == 0].sample(1).iloc[0]
    
    # Add some noise for realism
    transaction = {}
    for col in df.columns:
        if col in ['Class', 'Time']:
            continue
        transaction[col] = sample[col] + np.random.normal(0, 0.1)
    
    transaction['actual_fraud'] = bool(is_fraud)
    transaction['timestamp'] = datetime.now()
    
    return transaction


def predict_fraud(transaction, model, scaler, feature_names):
    """Predict fraud probability for a transaction."""
    df = pd.DataFrame([{k: v for k, v in transaction.items() 
                        if k not in ['actual_fraud', 'timestamp']}])
    df = df[feature_names]
    df['Amount'] = scaler.transform(df[['Amount']])
    
    prob = model.predict_proba(df)[0, 1]
    return prob


def main():
    st.title("🛡️ Credit Card Fraud Detection Dashboard")
    st.markdown("Real-time monitoring and fraud detection system")
    
    # Load resources
    model, scaler, feature_names = load_model()
    df = load_sample_data()
    
    # Sidebar controls
    st.sidebar.header("⚙️ Simulation Controls")
    
    simulation_speed = st.sidebar.slider(
        "Transaction Speed (per second)", 
        min_value=0.5, max_value=5.0, value=1.0, step=0.5
    )
    
    fraud_rate = st.sidebar.slider(
        "Simulated Fraud Rate (%)", 
        min_value=0.1, max_value=10.0, value=2.0, step=0.1
    ) / 100
    
    alert_threshold = st.sidebar.slider(
        "Alert Threshold", 
        min_value=0.3, max_value=0.9, value=0.5, step=0.05
    )
    
    # Initialize session state
    if 'transaction_history' not in st.session_state:
        st.session_state.transaction_history = deque(maxlen=100)
        st.session_state.fraud_alerts = deque(maxlen=20)
        st.session_state.total_transactions = 0
        st.session_state.total_fraud_detected = 0
        st.session_state.total_amount = 0
        st.session_state.blocked_amount = 0
    
    # Control buttons
    col1, col2, col3 = st.sidebar.columns(3)
    start_sim = col1.button("▶️ Start")
    stop_sim = col2.button("⏹️ Stop")
    reset_sim = col3.button("🔄 Reset")
    
    if reset_sim:
        st.session_state.transaction_history.clear()
        st.session_state.fraud_alerts.clear()
        st.session_state.total_transactions = 0
        st.session_state.total_fraud_detected = 0
        st.session_state.total_amount = 0
        st.session_state.blocked_amount = 0
        st.rerun()
    
    if 'running' not in st.session_state:
        st.session_state.running = False
    
    if start_sim:
        st.session_state.running = True
    if stop_sim:
        st.session_state.running = False
    
    # Main dashboard layout
    # Top metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Total Transactions",
            f"{st.session_state.total_transactions:,}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Fraud Detected",
            f"{st.session_state.total_fraud_detected}",
            delta=None
        )
    
    with col3:
        detection_rate = (st.session_state.total_fraud_detected / 
                         max(1, st.session_state.total_transactions) * 100)
        st.metric(
            "Detection Rate",
            f"{detection_rate:.2f}%"
        )
    
    with col4:
        st.metric(
            "Total Volume",
            f"${st.session_state.total_amount:,.2f}"
        )
    
    with col5:
        st.metric(
            "Blocked (Fraud)",
            f"${st.session_state.blocked_amount:,.2f}"
        )
    
    st.divider()
    
    # Main content area
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        # Fraud probability trend chart
        st.subheader("📈 Fraud Probability Trend")
        trend_placeholder = st.empty()
        
        # Transaction table
        st.subheader("📋 Recent Transactions")
        table_placeholder = st.empty()
    
    with col_right:
        # Fraud alerts
        st.subheader("🚨 Fraud Alerts")
        alerts_placeholder = st.empty()
        
        # Risk distribution
        st.subheader("📊 Risk Distribution")
        risk_placeholder = st.empty()
    
    # Simulation loop
    if st.session_state.running:
        while st.session_state.running:
            # Generate transaction
            transaction = generate_transaction(df, fraud_rate)
            
            # Predict
            prob = predict_fraud(transaction, model, scaler, feature_names)
            
            # Update stats
            st.session_state.total_transactions += 1
            amount = abs(transaction['Amount'])
            st.session_state.total_amount += amount
            
            is_alert = prob >= alert_threshold
            if is_alert:
                st.session_state.total_fraud_detected += 1
                st.session_state.blocked_amount += amount
            
            # Store transaction
            record = {
                'timestamp': transaction['timestamp'],
                'amount': amount,
                'probability': prob,
                'is_fraud': is_alert,
                'actual_fraud': transaction['actual_fraud']
            }
            st.session_state.transaction_history.append(record)
            
            if is_alert:
                st.session_state.fraud_alerts.append(record)
            
            # Update visualizations
            history_df = pd.DataFrame(list(st.session_state.transaction_history))
            
            if len(history_df) > 0:
                # Trend chart
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(
                    x=list(range(len(history_df))),
                    y=history_df['probability'],
                    mode='lines+markers',
                    name='Fraud Probability',
                    line=dict(color='#667eea', width=2),
                    marker=dict(
                        color=history_df['is_fraud'].map({True: '#f5576c', False: '#4facfe'}),
                        size=8
                    )
                ))
                fig_trend.add_hline(y=alert_threshold, line_dash="dash", 
                                   line_color="red", annotation_text="Alert Threshold")
                fig_trend.update_layout(
                    height=300,
                    margin=dict(l=20, r=20, t=20, b=20),
                    xaxis_title="Transaction #",
                    yaxis_title="Fraud Probability",
                    yaxis=dict(range=[0, 1])
                )
                trend_placeholder.plotly_chart(fig_trend, use_container_width=True)
                
                # Transaction table
                display_df = history_df.tail(10)[['timestamp', 'amount', 'probability', 'is_fraud']].copy()
                display_df.columns = ['Time', 'Amount ($)', 'Fraud Prob', 'Flagged']
                display_df['Time'] = display_df['Time'].dt.strftime('%H:%M:%S')
                display_df['Amount ($)'] = display_df['Amount ($)'].apply(lambda x: f"${x:.2f}")
                display_df['Fraud Prob'] = display_df['Fraud Prob'].apply(lambda x: f"{x:.2%}")
                table_placeholder.dataframe(display_df, use_container_width=True, hide_index=True)
                
                # Alerts
                if len(st.session_state.fraud_alerts) > 0:
                    alerts_html = ""
                    for alert in list(st.session_state.fraud_alerts)[-5:]:
                        alerts_html += f"""
                        <div class="fraud-alert">
                            <strong>⚠️ FRAUD ALERT</strong><br>
                            Amount: ${alert['amount']:.2f}<br>
                            Probability: {alert['probability']:.2%}<br>
                            Time: {alert['timestamp'].strftime('%H:%M:%S')}
                        </div>
                        """
                    alerts_placeholder.markdown(alerts_html, unsafe_allow_html=True)
                else:
                    alerts_placeholder.info("No fraud alerts yet")
                
                # Risk distribution
                risk_counts = pd.cut(
                    history_df['probability'],
                    bins=[0, 0.3, 0.7, 1.0],
                    labels=['Low', 'Medium', 'High']
                ).value_counts()
                
                fig_risk = go.Figure(data=[go.Pie(
                    labels=risk_counts.index,
                    values=risk_counts.values,
                    hole=0.4,
                    marker_colors=['#4facfe', '#ffd93d', '#f5576c']
                )])
                fig_risk.update_layout(
                    height=250,
                    margin=dict(l=20, r=20, t=20, b=20),
                    showlegend=True
                )
                risk_placeholder.plotly_chart(fig_risk, use_container_width=True)
            
            # Update metrics
            col1.metric("Total Transactions", f"{st.session_state.total_transactions:,}")
            col2.metric("Fraud Detected", f"{st.session_state.total_fraud_detected}")
            detection_rate = (st.session_state.total_fraud_detected / 
                             max(1, st.session_state.total_transactions) * 100)
            col3.metric("Detection Rate", f"{detection_rate:.2f}%")
            col4.metric("Total Volume", f"${st.session_state.total_amount:,.2f}")
            col5.metric("Blocked (Fraud)", f"${st.session_state.blocked_amount:,.2f}")
            
            # Control loop speed
            time.sleep(1 / simulation_speed)
            
            # Check if still running
            if not st.session_state.running:
                break
    
    else:
        st.info("👆 Click 'Start' in the sidebar to begin real-time simulation")
        
        # Show static preview
        if len(st.session_state.transaction_history) > 0:
            history_df = pd.DataFrame(list(st.session_state.transaction_history))
            
            fig_trend = px.line(
                history_df, y='probability',
                title='Historical Fraud Probability',
                markers=True
            )
            fig_trend.add_hline(y=alert_threshold, line_dash="dash", 
                               line_color="red", annotation_text="Alert Threshold")
            trend_placeholder.plotly_chart(fig_trend, use_container_width=True)
    
    # Manual prediction section
    st.divider()
    st.subheader("🔍 Manual Transaction Analysis")
    
    with st.expander("Enter Transaction Details", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
            v1 = st.number_input("V1 (PCA Feature)", value=0.0)
            v2 = st.number_input("V2 (PCA Feature)", value=0.0)
            v3 = st.number_input("V3 (PCA Feature)", value=0.0)
        
        with col2:
            v4 = st.number_input("V4 (PCA Feature)", value=0.0)
            v14 = st.number_input("V14 (PCA Feature)", value=0.0)
            v17 = st.number_input("V17 (PCA Feature)", value=0.0)
        
        if st.button("🔎 Analyze Transaction"):
            # Create transaction with default values for other features
            manual_trans = {f'V{i}': 0.0 for i in range(1, 29)}
            manual_trans.update({
                'Amount': amount,
                'V1': v1, 'V2': v2, 'V3': v3, 'V4': v4,
                'V14': v14, 'V17': v17
            })
            
            prob = predict_fraud(manual_trans, model, scaler, feature_names)
            
            if prob >= alert_threshold:
                st.error(f"""
                    🚨 **HIGH FRAUD RISK DETECTED**
                    
                    Fraud Probability: **{prob:.2%}**
                    
                    Recommendation: **BLOCK TRANSACTION**
                """)
            elif prob >= 0.3:
                st.warning(f"""
                    ⚠️ **MEDIUM RISK**
                    
                    Fraud Probability: **{prob:.2%}**
                    
                    Recommendation: **ADDITIONAL VERIFICATION REQUIRED**
                """)
            else:
                st.success(f"""
                    ✅ **LOW RISK**
                    
                    Fraud Probability: **{prob:.2%}**
                    
                    Recommendation: **APPROVE TRANSACTION**
                """)


if __name__ == "__main__":
    main()
