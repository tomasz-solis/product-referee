import streamlit as st
import pandas as pd
import os
import logging
from dotenv import load_dotenv

from src.agent_graph import app as referee_graph
from agents.tools import BayesianReasoning
import config

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def validate_csv(df):
    if df.empty:
        raise ValueError("empty file")

    if len(df) > config.MAX_CSV_ROWS:
        raise ValueError(f"file too large")

    for col in df.columns:
        if df[col].dtype == 'object':
            for val in df[col].head(100):
                if isinstance(val, str) and len(val) > config.MAX_STRING_LENGTH:
                    raise ValueError(f"invalid data in {col}")

    return df

st.set_page_config(
    page_title="The Product Referee",

    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {background-color: #f0f2f6; padding: 20px; border-radius: 10px; border-left: 5px solid #ff4b4b;}
    .success-card {border-left: 5px solid #28a745;}
</style>
""", unsafe_allow_html=True)

st.title("The Product Referee")
st.markdown("Bayesian decision support for B2B experiments.")

st.markdown("""
Ship or don't ship, for B2B product experiments. It reports the probability that the change helps and the expected loss if you ship the wrong variant.

Use it to decide whether to roll out a feature after an A/B test, check whether a change really improves a metric, or size the downside before shipping.

Why Bayesian: a p-value says whether a difference is detectable, not how big the upside and downside are. Probabilities and expected loss are what a PM needs to decide.
""")

with st.sidebar:
    st.header(" Configuration")
    api_status = "OK Connected" if os.getenv("OPENAI_API_KEY") else "Warning: Missing Keys"
    st.caption(f"LLM Status: {api_status}")

    with st.expander("How it works"):
        st.markdown("""
        1. Loads your experiment data.
        2. Aggregates to company level (needed for B2B).
        3. Runs a Monte Carlo simulation (100k samples).
        4. Calculates the probability of improvement.
        5. Measures the expected loss if wrong.
        6. Applies the shipping rule.

        Decision rule:
        - P > 95%: SHIP
        - P 85-95% AND Risk < 0.1: SHIP (low risk)
        - Otherwise: ROLLBACK
        """)

    st.info("Falls back to Gemini 1.5 Flash if OpenAI is unavailable.")

tab_demo, tab_live = st.tabs(["Simulation Mode (Demo)", "Live Analysis (Upload)"])
with tab_demo:
    st.header("Simulation Mode")
    st.markdown("""
    Scenario: a 'Smart Scan' feature rolled out across 200 B2B companies.
    It generates synthetic logs, runs the maths and applies the decision rule.
    """)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("1. Initialize")
        effect_size = st.slider("Inject Hidden Effect (Days Saved)", -5.0, 5.0, -2.0, step=0.5)
        st.caption("Negative = treatment is faster (good), Positive = treatment is slower (bad)")

        if st.button("Run Simulation & Adjudicate", type="primary"):
            with st.spinner("Generating B2B simulation..."):
                try:
                    initial_state = {"messages": [], "effect_size": effect_size}
                    result = referee_graph.invoke(initial_state)
                    st.session_state['demo_result'] = result
                    logger.info("sim done")
                except Exception as e:
                    logger.error("sim failed: {}".format(str(e)))
                    st.error("Failed: " + str(e))
                    st.warning("Check your API keys.")
    
    with col2:
        if 'demo_result' in st.session_state:
            res = st.session_state['demo_result']

            final_msg = res['messages'][-1]
            analysis = res.get('analysis_results', {})

            st.markdown("### Verdict")

            if "SHIP" in final_msg:
                st.success(final_msg)
            else:
                st.error(final_msg)

            c1, c2, c3 = st.columns(3)
            c1.metric("Probability Best", f"{analysis.get('value', 0)}%")
            c2.metric("Lift (Days)", f"{analysis.get('lift_mean', 0)}")
            c3.metric("Risk (Expected Loss)", f"{analysis.get('risk_expected_loss', 0)}")

            st.caption("Probability = chance treatment beats control | Lift = expected improvement | Risk = average loss if wrong")

            with st.expander(" View Agent Reasoning Logs"):
                for m in res['messages']:
                    st.text(m)
with tab_live:
    st.header("Live Experiment Analysis")
    st.markdown("""
    Upload your experiment results to get a ship or don't-ship recommendation.

    You need a CSV of raw transaction-level data from your A/B test, with three columns (unit ID, experiment group, metric) and about 20 or more companies in each group.

    It aggregates to company level (the right unit for B2B), runs a Bayesian Monte Carlo simulation, and reports the expected improvement, the risk if you're wrong, and a recommendation.
    """)

    with st.expander("Results: Example CSV format"):
        st.code("""
company_id,experiment_group,days_to_submit
acme_corp,control,15.2
acme_corp,control,14.8
globex_inc,treatment,12.1
globex_inc,treatment,11.9
initech,control,16.5
...
        """, language="csv")
        st.caption("Your column names can differ. You'll map them in the next step.")

    with st.expander("Tips for good results"):
        st.markdown("""
        - Companies must be randomly assigned to control and treatment.
        - Use about 20 or more companies per group. More is better.
        - Use the same time period for both groups.
        - One row per transaction. Don't pre-aggregate; the tool does it.
        - Works best with "lower is better" metrics such as days, costs or errors.
        """)

    uploaded_file = st.file_uploader("Upload your experiment data (CSV)", type="csv")
    
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            df = validate_csv(df)
            st.write("Preview:", df.head(3))

            c1, c2, c3 = st.columns(3)
            col_id = c1.selectbox("Unit ID (e.g. Company ID)", df.columns)
            col_group = c2.selectbox("Variant Column", df.columns)
            col_metric = c3.selectbox("Metric Column", df.columns)
        except Exception as e:
            logger.error("csv error: " + str(e))
            st.error(f"Invalid CSV: {str(e)}")
            st.stop()

        if st.button("Adjudicate This"):
            try:
                clean_df = df.rename(columns={
                    col_id: 'company_id',
                    col_group: 'experiment_group',
                    col_metric: 'days_to_submit'
                })

                if not pd.api.types.is_numeric_dtype(clean_df['days_to_submit']):
                    st.error("The metric must be numeric.")
                    st.stop()

                grps = clean_df['experiment_group'].unique()
                if 'control' not in grps or 'treatment' not in grps:
                    st.error("The data needs both control and treatment groups.")
                    st.stop()

                tool = BayesianReasoning()
                with st.spinner(" Running Monte Carlo Simulation (100k samples)..."):
                    results = tool.analyze_experiment(clean_df, metric='days_to_submit')

                    st.divider()
                    st.subheader("Analysis Results")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Probability Treatment > Control", "{}%".format(results['value']))
                    m2.metric("Estimated Lift", "{:.4f}".format(results['lift_mean']))
                    m3.metric("Risk (Expected Loss)", "{:.4f}".format(results['risk_expected_loss']))

                    st.caption("Probability = chance treatment beats control | Lift = expected improvement | Risk = average loss if wrong")

                    prob_val = results['value']
                    if prob_val > 95:
                        st.success("Strong signal: very high confidence to ship")
                    elif prob_val > 85:
                        if results['risk_expected_loss'] < 0.1:
                            st.success("Medium confidence, low risk: safe to ship")
                        else:
                            st.warning("Medium confidence, high risk: consider more data")
                    else:
                        st.error("Low confidence: not recommended to ship")

            except Exception as e:
                logger.error("analysis error: " + str(e))
                st.error(f"Failed: {str(e)}")
                st.warning("Check your data.")
