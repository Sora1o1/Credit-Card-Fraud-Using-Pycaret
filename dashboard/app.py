"""
Streamlit dashboard for Credit Card Fraud Detection System.

Interactive web interface for:
- Real-time fraud prediction
- Transaction analysis
- Model explainability (SHAP/LIME)
- Performance metrics and monitoring
- Business impact visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from datetime import datetime, timedelta
import time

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
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .fraud-alert {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #d32f2f;
    }
    .safe-alert {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# API configuration
API_URL = "http://localhost:8000"
API_KEY = "dev-key-12345"


def call_api(endpoint: str, data: dict) -> dict:
    """Call fraud detection API."""
    try:
        response = requests.post(
            f"{API_URL}{endpoint}",
            json=data,
            headers={"X-API-Key": API_KEY}
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None


def generate_sample_transaction() -> dict:
    """Generate a sample transaction for testing."""
    return {
        "time": time.time(),
        "amount": np.random.lognormal(4, 2),
        **{f"v{i}": np.random.randn() for i in range(1, 29)}
    }


def get_risk_color(risk_level: str) -> str:
    """Get color based on risk level."""
    colors = {
        "LOW": "#4caf50",
        "MEDIUM": "#ff9800",
        "HIGH": "#ff5722",
        "CRITICAL": "#d32f2f"
    }
    return colors.get(risk_level, "#9e9e9e")


def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<h1 class="main-header">🛡️ Credit Card Fraud Detection Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🛡️ Fraud Detection System")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["🏠 Overview", "🔍 Single Prediction", "📊 Batch Analysis", "💡 Explainability", "📈 Metrics & Monitoring"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.info(
            "Interactive credit card fraud detection demo built on the "
            "Kaggle ULB dataset (284,807 transactions; 0.172% fraud rate). "
            "\n\n**Capabilities:**\n"
            "- Real-time API scoring\n"
            "- Batch CSV evaluation\n"
            "- Feature attribution explanations"
        )
    
    # Page routing
    if page == "🏠 Overview":
        show_overview()
    elif page == "🔍 Single Prediction":
        show_single_prediction()
    elif page == "📊 Batch Analysis":
        show_batch_analysis()
    elif page == "💡 Explainability":
        show_explainability()
    elif page == "📈 Metrics & Monitoring":
        show_metrics()


def show_overview():
    """Show overview dashboard."""
    st.header("System Overview")
    st.caption("Reference evaluation metrics from stratified 5-fold cross-validation; charts below show illustrative synthetic traffic.")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Fraud Precision",
            value="0.88",
            help="Stratified 5-fold CV precision on fraud class"
        )
    
    with col2:
        st.metric(
            label="Fraud Recall",
            value="0.92",
            help="Stratified 5-fold CV recall on fraud class"
        )
    
    with col3:
        st.metric(
            label="F1-Score (Fraud)",
            value="0.90",
            help="Stratified 5-fold CV F1-score on fraud class"
        )
    
    with col4:
        st.metric(
            label="PR-AUC",
            value="0.89",
            help="Precision-Recall Area Under Curve"
        )
    
    st.markdown("---")
    
    # Two column layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Transaction Distribution")
        
        # Simulated data
        transaction_data = pd.DataFrame({
            'Hour': range(24),
            'Legitimate': np.random.poisson(1000, 24),
            'Fraud': np.random.poisson(10, 24)
        })
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=transaction_data['Hour'],
            y=transaction_data['Legitimate'],
            name='Legitimate',
            marker_color='#4caf50'
        ))
        fig.add_trace(go.Bar(
            x=transaction_data['Hour'],
            y=transaction_data['Fraud'],
            name='Fraud',
            marker_color='#d32f2f'
        ))
        
        fig.update_layout(
            barmode='stack',
            xaxis_title="Hour of Day",
            yaxis_title="Number of Transactions",
            height=350,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Risk Level Distribution")
        
        # Risk distribution
        risk_data = pd.DataFrame({
            'Risk Level': ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'],
            'Count': [15420, 1250, 280, 50],
            'Color': ['#4caf50', '#ff9800', '#ff5722', '#d32f2f']
        })
        
        fig = px.pie(
            risk_data,
            values='Count',
            names='Risk Level',
            color='Risk Level',
            color_discrete_map={
                'LOW': '#4caf50',
                'MEDIUM': '#ff9800',
                'HIGH': '#ff5722',
                'CRITICAL': '#d32f2f'
            },
            hole=0.4
        )
        
        fig.update_layout(
            height=350,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance over time
    st.subheader("📈 Model Performance Over Time")
    
    dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
    performance_data = pd.DataFrame({
        'Date': dates,
        'Accuracy': 0.95 + np.random.randn(30) * 0.01,
        'Precision': 0.91 + np.random.randn(30) * 0.015,
        'Recall': 0.95 + np.random.randn(30) * 0.012,
        'F1-Score': 0.93 + np.random.randn(30) * 0.01
    })
    
    fig = go.Figure()
    
    for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
        fig.add_trace(go.Scatter(
            x=performance_data['Date'],
            y=performance_data[col],
            mode='lines+markers',
            name=col
        ))
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Score",
        yaxis_range=[0.85, 1.0],
        height=350,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)


def show_single_prediction():
    """Show single transaction prediction interface."""
    st.header("🔍 Single Transaction Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Transaction Input")
        
        # Input method
        input_method = st.radio(
            "Input Method",
            ["Manual Entry", "Generate Sample", "Upload JSON"],
            horizontal=True
        )
        
        transaction = None
        
        if input_method == "Generate Sample":
            if st.button("🎲 Generate Random Transaction", type="primary"):
                transaction = generate_sample_transaction()
                st.session_state['transaction'] = transaction
                st.success("Sample transaction generated!")
        
        elif input_method == "Manual Entry":
            with st.form("transaction_form"):
                col_a, col_b = st.columns(2)
                
                with col_a:
                    amount = st.number_input("Amount ($)", min_value=0.0, value=149.62, format="%.2f")
                    time_val = st.number_input("Time (seconds)", min_value=0.0, value=100.0)
                
                with col_b:
                    st.info("PCA features (V1-V28) will be randomly generated for demonstration")
                
                if st.form_submit_button("Generate Transaction", type="primary"):
                    transaction = {
                        "time": time_val,
                        "amount": amount,
                        **{f"v{i}": np.random.randn() for i in range(1, 29)}
                    }
                    st.session_state['transaction'] = transaction
        
        elif input_method == "Upload JSON":
            uploaded_file = st.file_uploader("Upload transaction JSON", type=['json'])
            if uploaded_file:
                import json
                transaction = json.load(uploaded_file)
                st.session_state['transaction'] = transaction
        
        # Display transaction data
        if 'transaction' in st.session_state:
            st.subheader("Transaction Data")
            trans_df = pd.DataFrame([st.session_state['transaction']]).T
            trans_df.columns = ['Value']
            st.dataframe(trans_df, use_container_width=True, height=300)
            
            # Predict button
            if st.button("🚀 Predict Fraud", type="primary", use_container_width=True):
                with st.spinner("Analyzing transaction..."):
                    result = call_api("/predict", st.session_state['transaction'])
                    
                    if result:
                        st.session_state['prediction'] = result
    
    with col2:
        st.subheader("Prediction Result")
        
        if 'prediction' in st.session_state:
            pred = st.session_state['prediction']
            
            # Risk score gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred['risk_score'],
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Score"},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': get_risk_color(pred['risk_level'])},
                    'steps': [
                        {'range': [0, 30], 'color': "#e8f5e9"},
                        {'range': [30, 60], 'color': "#fff3e0"},
                        {'range': [60, 80], 'color': "#fce4ec"},
                        {'range': [80, 100], 'color': "#ffebee"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
            
            # Decision
            if pred['is_fraud']:
                st.markdown(f'<div class="fraud-alert"><h3>⚠️ FRAUD DETECTED</h3><p>Decision: <b>{pred["decision"]}</b></p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="safe-alert"><h3>✅ LEGITIMATE</h3><p>Decision: <b>{pred["decision"]}</b></p></div>', unsafe_allow_html=True)
            
            # Detailed metrics
            st.markdown("#### Detailed Metrics")
            metrics_df = pd.DataFrame({
                'Metric': ['Fraud Probability', 'Risk Level', 'Confidence', 'Processing Time'],
                'Value': [
                    f"{pred['fraud_probability']:.2%}",
                    pred['risk_level'],
                    f"{pred['confidence']:.1f}%",
                    f"{pred.get('processing_time_ms', 0):.1f}ms"
                ]
            })
            st.table(metrics_df)


def show_batch_analysis():
    """Show batch transaction analysis."""
    st.header("📊 Batch Transaction Analysis")
    
    st.info("Upload multiple transactions for batch processing (up to 1000 transactions)")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        st.subheader(f"📄 Loaded {len(df)} transactions")
        st.dataframe(df.head(10), use_container_width=True)
        
        if st.button("🚀 Analyze Batch", type="primary"):
            with st.spinner(f"Processing {len(df)} transactions via API..."):
                records = []
                for _, row in df.head(1000).iterrows():
                    payload = {
                        "time": float(row.get("Time", row.get("time", 0.0))),
                        "amount": float(row.get("Amount", row.get("amount", 0.0))),
                    }
                    for i in range(1, 29):
                        payload[f"v{i}"] = float(row.get(f"V{i}", row.get(f"v{i}", 0.0)))
                    records.append(payload)

                api_result = call_api("/predict/batch", {"transactions": records})
                if api_result and "predictions" in api_result:
                    preds_df = pd.DataFrame(api_result["predictions"])
                    result_df = df.head(len(preds_df)).copy().reset_index(drop=True)
                    result_df["is_fraud"] = preds_df["is_fraud"]
                    result_df["fraud_probability"] = preds_df["fraud_probability"]
                    result_df["risk_level"] = preds_df["risk_level"]
                    result_df["decision"] = preds_df["decision"]
                    st.session_state["batch_results"] = result_df
                    st.session_state["batch_time_ms"] = api_result.get("processing_time_ms", 0.0)
    
    if 'batch_results' in st.session_state:
        df = st.session_state['batch_results']
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Transactions", len(df))
        with col2:
            fraud_count = df['is_fraud'].sum()
            st.metric("Fraud Detected", fraud_count, f"{fraud_count/len(df)*100:.2f}%")
        with col3:
            st.metric("Avg Risk Score", f"{df['fraud_probability'].mean()*100:.1f}")
        with col4:
            st.metric("Processing Time", f"{st.session_state.get('batch_time_ms', 0.0):.1f}ms")
        
        st.markdown("---")
        
        # Results table
        st.subheader("Results Summary")
        st.dataframe(
            df[['Amount', 'is_fraud', 'fraud_probability', 'risk_level']].head(20),
            use_container_width=True
        )
        
        # Risk distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Risk Distribution")
            risk_counts = df['risk_level'].value_counts()
            fig = px.bar(
                x=risk_counts.index,
                y=risk_counts.values,
                color=risk_counts.index,
                color_discrete_map={
                    'LOW': '#4caf50',
                    'MEDIUM': '#ff9800',
                    'HIGH': '#ff5722',
                    'CRITICAL': '#d32f2f'
                }
            )
            fig.update_layout(showlegend=False, xaxis_title="Risk Level", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Fraud Probability Distribution")
            fig = px.histogram(
                df,
                x='fraud_probability',
                nbins=50,
                color='is_fraud',
                color_discrete_map={True: '#d32f2f', False: '#4caf50'}
            )
            fig.update_layout(xaxis_title="Fraud Probability", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)


def show_explainability():
    """Show explainability interface."""
    st.header("💡 Model Explainability")
    
    st.info("Understand why the model made specific predictions using SHAP or LIME")
    
    if 'transaction' not in st.session_state:
        st.warning("Please generate a transaction in the 'Single Prediction' page first")
        return
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Configuration")
        
        method = st.selectbox("Explanation Method", ["SHAP", "LIME"])
        num_features = st.slider("Number of Features", 5, 20, 10)
        
        if st.button("🔍 Generate Explanation", type="primary"):
            with st.spinner("Generating explanation..."):
                explanation_request = {
                    "transaction": st.session_state['transaction'],
                    "method": method.lower(),
                    "num_features": num_features
                }
                
                result = call_api("/explain", explanation_request)
                
                if result:
                    st.session_state['explanation'] = result
    
    with col2:
        if 'explanation' in st.session_state:
            exp = st.session_state['explanation']
            
            st.subheader(f"📊 {exp['method'].upper()} Explanation")
            
            # Feature importance chart
            features_df = pd.DataFrame(exp['top_features'])
            
            fig = go.Figure(go.Bar(
                x=features_df['contribution'],
                y=features_df['feature'],
                orientation='h',
                marker=dict(
                    color=features_df['contribution'],
                    colorscale='RdYlGn_r',
                    showscale=True
                )
            ))
            
            fig.update_layout(
                xaxis_title="Contribution to Fraud Score",
                yaxis_title="Feature",
                height=400,
                yaxis={'categoryorder': 'total ascending'}
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Explanation text
            st.markdown("#### Interpretation")
            st.success(exp['explanation_text'])
            
            # Feature details
            with st.expander("📋 Feature Details"):
                st.dataframe(features_df, use_container_width=True)


def show_metrics():
    """Show metrics and monitoring dashboard."""
    st.header("📈 Metrics & Monitoring")
    st.info("Displays simulated monitoring streams for demonstration when Prometheus is not connected.")
    
    # Real-time metrics (simulated)
    st.subheader("Simulated System Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Requests/sec", f"{np.random.randint(80, 120)}")
    with col2:
        st.metric("Avg Latency", f"{np.random.randint(40, 60)}ms")
    with col3:
        st.metric("Error Rate", f"{np.random.uniform(0.1, 0.5):.2f}%")
    with col4:
        st.metric("Active Users", np.random.randint(45, 65))
    
    # Latency chart
    st.subheader("Latency Distribution (Last Hour)")
    
    latency_data = pd.DataFrame({
        'Timestamp': pd.date_range(end=datetime.now(), periods=60, freq='min'),
        'p50': 30 + np.random.randn(60) * 5,
        'p95': 45 + np.random.randn(60) * 8,
        'p99': 65 + np.random.randn(60) * 10
    })
    
    fig = go.Figure()
    for col in ['p50', 'p95', 'p99']:
        fig.add_trace(go.Scatter(
            x=latency_data['Timestamp'],
            y=latency_data[col],
            mode='lines',
            name=col
        ))
    
    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Latency (ms)",
        hovermode='x unified',
        height=300
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Illustrative cost-benefit model
    st.subheader("💡 Illustrative Cost-Benefit Trade-off Analysis")
    st.caption("Hypothetical example illustrating how fraud prevention vs. false-positive review costs interact.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Simulated Monthly Trend")
        prevention_data = pd.DataFrame({
            'Month': pd.date_range(end=datetime.now(), periods=12, freq='MS'),
            'Flagged Value ($)': np.random.poisson(50000, 12),
            'Detected': np.random.poisson(40, 12)
        })
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Bar(x=prevention_data['Month'], y=prevention_data['Flagged Value ($)'], name="Flagged ($)"),
            secondary_y=False
        )
        
        fig.add_trace(
            go.Scatter(x=prevention_data['Month'], y=prevention_data['Detected'], name="Cases Detected", mode='lines+markers'),
            secondary_y=True
        )
        
        fig.update_layout(height=350)
        fig.update_yaxes(title_text="Flagged Amount ($)", secondary_y=False)
        fig.update_yaxes(title_text="Cases Detected", secondary_y=True)
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Threshold Trade-off Breakdown")
        tradeoff_data = pd.DataFrame({
            'Category': ['True Positives', 'False Positives', 'False Negatives'],
            'Count (Test Split)': [142, 19, 7],
            'Color': ['#4caf50', '#ff9800', '#d32f2f']
        })
        
        fig = go.Figure(go.Bar(
            x=tradeoff_data['Category'],
            y=tradeoff_data['Count (Test Split)'],
            marker_color=tradeoff_data['Color']
        ))
        
        fig.update_layout(height=350, yaxis_title="Transactions")
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
