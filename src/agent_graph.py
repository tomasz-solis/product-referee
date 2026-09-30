import logging
from dotenv import load_dotenv
from typing import TypedDict
import warnings

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.data_generator import B2BSpendSimulator
from agents.tools import BayesianReasoning
import config

load_dotenv()
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    messages: list
    effect_size: float
    transaction_df: dict
    metadata_df: dict
    analysis_results: dict
    verdict: str

def _clip(text):
    return str(text)[:500]

def call_referee_brain(system_prompt: str, user_prompt: str):
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    try:
        logger.info("calling openai")
        llm = ChatOpenAI(model=config.OPENAI_MODEL, temperature=config.TEMPERATURE)
        response = llm.invoke(messages)
        return f"{response.content}\n*(Generated via OpenAI)*"

    except Exception as e:
        logger.warning(f"openai error: {str(e)[:100]}")

        try:
            llm_fallback = ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=config.TEMPERATURE)
            response = llm_fallback.invoke(messages)
            return f"{response.content}\n*(Generated via Gemini Fallback)*"
        except Exception as e2:
            logger.error(f"both models failed: {str(e2)[:100]}")
            return f"ERROR: Both models failed. {str(e2)[:200]}"

def simulator_node(state: AgentState):
    effect = state.get('effect_size', -2.0)
    logger.info("generating data with effect={}".format(effect))
    sim = B2BSpendSimulator()
    df_logs, df_meta = sim.generate_transactions(effect_size_days=effect)
    # print(f"generated {len(df_logs)} transactions")  # debug

    return {
        "messages": ["Simulation complete."],
        "transaction_df": df_logs.to_dict(),
        "metadata_df": df_meta.to_dict()
    }

def analyst_node(state: AgentState):
    import pandas as pd
    logger.info("running analysis")

    df_trans = pd.DataFrame.from_dict(state['transaction_df'])
    df_meta = pd.DataFrame.from_dict(state['metadata_df'])
    df = df_trans.merge(df_meta, on='company_id')

    # TODO: make metric configurable via state
    tool = BayesianReasoning()
    results = tool.analyze_experiment(df, metric='days_to_submit')

    return {
        "analysis_results": results,
        "messages": ["Analysis done. P={}%".format(results['value'])]
    }

def referee_node(state: AgentState):
    logger.info("deciding")
    results = state['analysis_results']

    system_prompt = f"""You are 'The Product Referee', a Principal Data Scientist.
    Adjudicate the experiment results based on Risk vs Reward.

    Rules:
    1. PROB > {config.DECISION_THRESHOLDS['high_confidence']}%: SHIP.
    2. PROB {config.DECISION_THRESHOLDS['medium_confidence']}-{config.DECISION_THRESHOLDS['high_confidence']}% AND RISK (Expected Loss) < {config.DECISION_THRESHOLDS['max_risk_medium']}: SHIP (Low Risk).
    3. OTHERWISE: ROLLBACK.

    Format:
    **DECISION:** [SHIP / ROLLBACK]
    **REASONING:** [1 plain sentence, no jargon, no em dashes]
    """

    user_prompt = f"""
    Results:
    - Probability to Beat Control: {_clip(results['value'])}%
    - Lift: {_clip(results['lift_mean'])} days
    - Risk (Expected Loss): {_clip(results['risk_expected_loss'])}
    """

    verdict_text = call_referee_brain(system_prompt, user_prompt)

    return {
        "verdict": verdict_text,
        "messages": [verdict_text]
    }

workflow = StateGraph(AgentState)
workflow.add_node("simulator", simulator_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("referee", referee_node)

workflow.set_entry_point("simulator")
workflow.add_edge("simulator", "analyst")
workflow.add_edge("analyst", "referee")
workflow.add_edge("referee", END)

app = workflow.compile()

if __name__ == "__main__":
    result = app.invoke({"messages": []})
    print()
    print(result['messages'][-1])
    print()