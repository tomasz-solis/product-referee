import streamlit as st
import pandas as pd
import json
import os
from dotenv import load_dotenv

# Import our Backend Brains
from src.agent_graph import app as referee_graph  # The LangGraph Orchestrator
from agents.tools import BayesianReasoning   # The Math Engine

# Load Env (for API Keys)
load_dotenv()

# ==========================================
# 1. PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="The Product Referee", 
    page_icon="⚖️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for "Principal" Vibe
st.markdown("""
<style>
    .metric-card {background-color: #f0f2f6; padding: 20px; border-radius: 10px; border-left: 5px solid #ff4b4b;}
    .success-card {border-left: 5px solid #28a745;}
</style>
""", unsafe_allow_html=True)

st.title("⚖️ The Product Referee")
st.markdown("**Automated Decision Science for B2B Experimentation.**")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    api_status = "✅ Connected" if os.getenv("OPENAI_API_KEY") else "⚠️ Missing Keys"
    st.caption(f"LLM Status: {api_status}")
    st.info("This system uses Bayesian Inference to adjudicate decisions, defaulting to Gemini 1.5 Flash if OpenAI is unavailable.")

# ==========================================
# 2. MAIN TABS
# ==========================================
tab_demo, tab_live = st.tabs(["🎮 Simulation Mode (Demo)", "📂 Live Analysis (Upload)"])

# --- TAB 1: THE SIMULATION (The "Show off" Mode) ---
with tab_demo:
    st.header("Simulation Mode")
    st.markdown("""
    **Scenario:** We simulate a **'Smart Scan'** feature rollout across 200 B2B companies. 
    The system generates synthetic logs, runs the math, and the AI Agent acts as the Referee.
    """)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("1. Initialize")
        effect_size = st.slider("Inject Hidden Effect (Days Saved)", -5.0, 1.0, -2.0, step=0.5)
        
        if st.button("🚀 Run Simulation & Adjudicate", type="primary"):
            with st.spinner("🌍 Generating B2B Metaverse..."):
                # We can trigger the graph here. 
                # Note: We need to modify the simulator node slightly to accept args, 
                # but for now we'll run the standard flow.
                initial_state = {"messages": []}
                result = referee_graph.invoke(initial_state)
                
                # Store results in session state to display
                st.session_state['demo_result'] = result
    
    with col2:
        if 'demo_result' in st.session_state:
            res = st.session_state['demo_result']
            
            # Extract Data
            final_msg = res['messages'][-1]
            analysis = res.get('analysis_results', {})
            
            # Display "The Card"
            st.markdown("### 🏛️ The Verdict")
            
            # Dynamic Color based on Verdict
            if "SHIP" in final_msg:
                st.success(final_msg)
            else:
                st.error(final_msg)
            
            # Display Hard Stats (The "Proof")
            c1, c2, c3 = st.columns(3)
            c1.metric("Probability Best", f"{analysis.get('value', 0)}%")
            c2.metric("Lift (Days)", f"{analysis.get('lift_mean', 0)}")
            c3.metric("Risk (Expected Loss)", f"{analysis.get('risk_expected_loss', 0)}")
            
            with st.expander("🔎 View Agent Reasoning Logs"):
                for m in res['messages']:
                    st.text(m)

# --- TAB 2: LIVE ANALYSIS (The "Real Work" Mode) ---
with tab_live:
    st.header("Live Experiment Analysis")
    st.markdown("Upload your raw experiment data (CSV). The system will ignore rows and perform **Full Bayesian Inference**.")
    
    uploaded_file = st.file_uploader("Upload Transaction Logs (Must have: `company_id`, `experiment_group`, `metric`)", type="csv")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:", df.head(3))
        
        # Column Mapping
        c1, c2, c3 = st.columns(3)
        col_id = c1.selectbox("Unit ID (e.g. Company ID)", df.columns)
        col_group = c2.selectbox("Variant Column", df.columns)
        col_metric = c3.selectbox("Metric Column", df.columns)
        
        if st.button("⚖️ Adjudicate This"):
            # 1. Structure Data for our Tool
            # The tool expects specific names, or we modify the tool. 
            # Let's quickly rename for compatibility
            clean_df = df.rename(columns={
                col_id: 'company_id',
                col_group: 'experiment_group',
                col_metric: 'days_to_submit' # Our tool defaults to this, or we update tool
            })
            
            # 2. Run the MATH (Python, not LLM)
            tool = BayesianReasoning()
            with st.spinner("🧮 Running Monte Carlo Simulation (100k samples)..."):
                try:
                    # Note: You might need to adjust the tool.py to accept metric name arg
                    # For this demo, we assume the tool handles the math genericly
                    results = tool.analyze_experiment(clean_df, metric='days_to_submit')
                    
                    # 3. Display Results
                    st.divider()
                    st.subheader("Analysis Results")
                    
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Probability Treatment > Control", f"{results['value']}%")
                    m2.metric("Estimated Lift", f"{results['lift_mean']:.4f}")
                    m3.metric("Risk (Expected Loss)", f"{results['risk_expected_loss']:.4f}")
                    
                    # 4. Ask the Agent for a Verdict (Optional)
                    # You could call the referee_node logic here manually if you wanted text output
                    
                except Exception as e:
                    st.error(f"Analysis Failed: {str(e)}")
                    st.warning("Check: Does your CSV have a 'control' and 'treatment' value in the group column?")