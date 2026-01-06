import os
from dotenv import load_dotenv
import operator
from typing import Annotated, TypedDict, Union
from langgraph.graph import StateGraph, END
import warnings

# LLM Imports
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.exceptions import OutputParserException

# Our Modules
from src.data_generator import B2BSpendSimulator
from agents.tools import BayesianReasoning

load_dotenv()

warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")

# --- 1. Define State ---
class AgentState(TypedDict):
    messages: list
    data_path: str
    analysis_results: dict
    verdict: str

# --- 2. The Resilient LLM Caller ---
def call_referee_brain(system_prompt: str, user_prompt: str):
    """
    Tries OpenAI first (GPT-4o). 
    If it fails (API down, Rate Limit, etc.), falls back to Gemini 1.5 Flash.
    """
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    # PRIMARY MODEL: OpenAI (GPT-4o)
    try:
        print("🤖 Attempting decision with OpenAI (GPT-4o)...")
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
        response = llm.invoke(messages)
        return f"{response.content}\n*(Generated via OpenAI)*"
    
    except Exception as e:
        # FALLBACK MODEL: Gemini (1.5 Flash)
        print(f"⚠️ OpenAI Failed: {e}")
        print("⚡ Switching to Fallback: Gemini 1.5 Flash...")
        
        try:
            llm_fallback = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
            response = llm_fallback.invoke(messages)
            return f"{response.content}\n*(Generated via Gemini Fallback)*"
        except Exception as e2:
            return f"CRITICAL FAILURE: Both models failed. Error: {e2}"

# --- 3. Define Nodes ---

def simulator_node(state: AgentState):
    print("--- 🌍 REFREE: GENERATING SIMULATION ---")
    sim = B2BSpendSimulator()
    df_logs, df_meta = sim.generate_transactions(effect_size_days=-2.0)
    
    df_logs.to_csv("transaction_logs.csv", index=False)
    df_meta.to_csv("company_metadata.csv", index=False)
    
    return {"messages": ["Simulation complete."]}

def analyst_node(state: AgentState):
    print("--- 🧑‍💻 ANALYST: RUNNING BAYESIAN MODEL ---")
    import pandas as pd
    
    df_trans = pd.read_csv("transaction_logs.csv")
    df_meta = pd.read_csv("company_metadata.csv")
    full_df = df_trans.merge(df_meta, on='company_id')
    
    tool = BayesianReasoning()
    results = tool.analyze_experiment(full_df, metric='days_to_submit')
    
    return {
        "analysis_results": results,
        "messages": [f"Bayesian Analysis Done. Prob better: {results['value']}%"]
    }

def referee_node(state: AgentState):
    print("--- ⚖️ REFEREE: ADJUDICATING ---")
    results = state['analysis_results']
    
    # The Prompt
    system_prompt = """You are 'The Product Referee', a Principal Data Scientist.
    Adjudicate the experiment results based on Risk vs Reward.
    
    Rules:
    1. PROB > 95%: SHIP.
    2. PROB 85-95% AND RISK (Expected Loss) < 0.1: SHIP (Low Risk).
    3. OTHERWISE: ROLLBACK.
    
    Format:
    **DECISION:** [SHIP / ROLLBACK]
    **REASONING:** [1 sentence explanation]
    """
    
    user_prompt = f"""
    Results:
    - Probability to Beat Control: {results['value']}%
    - Lift: {results['lift_mean']} days
    - Risk (Expected Loss): {results['risk_expected_loss']}
    """
    
    # Call the Resilient Brain
    verdict_text = call_referee_brain(system_prompt, user_prompt)
    
    return {
        "verdict": verdict_text,
        "messages": [verdict_text]
    }

# --- 4. Build Graph ---

workflow = StateGraph(AgentState)
workflow.add_node("simulator", simulator_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("referee", referee_node)

workflow.set_entry_point("simulator")
workflow.add_edge("simulator", "analyst")
workflow.add_edge("analyst", "referee")
workflow.add_edge("referee", END)

app = workflow.compile()

# --- 5. Run ---
if __name__ == "__main__":
    result = app.invoke({"messages": []})
    print("\n" + "="*40)
    print(result['messages'][-1])
    print("="*40)