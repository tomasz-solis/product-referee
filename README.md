# ⚖️ The Product Referee

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B)
![OpenAI](https://img.shields.io/badge/AI-GPT--4o-green)
![Gemini](https://img.shields.io/badge/AI-Gemini--1.5-yellow)
![SciPy](https://img.shields.io/badge/Stats-SciPy-orange)

**An Agentic Workflow for Adjudicating B2B Product Experiments.**

> *"What if you could clone a Data Scientist and have them review every A/B test 24/7?"*

## 🚀 The Concept
Most AI Agents just summarize text. **The Product Referee** performs **Quantitative Reasoning**. 

It simulates a B2B SaaS environment, generates synthetic transaction logs with hidden causal effects, runs Bayesian inference, and uses an LLM (GPT-4o/Gemini) to make a business decision based on **Risk (Expected Loss)** rather than just p-values.

## 🏗️ Architecture

The system is built on **LangGraph** (Stateful Multi-Agent Orchestration).

```mermaid
graph TD
    A[Start] --> B(Simulator Node)
    B -->|Raw Logs + Metadata| C(Analyst Node)
    C -->|Bayesian Probabilities| D(Referee Node)
    D -->|Reasoning + Verdict| E[End]
```

1. B2B Metaverse (Simulator):

    - Generates realistic Fintech transaction data (Transactions, Wallets, Users)
    - Implements Cluster Randomization (randomizing by Company, not User) to mimic real B2B constraints.
    - Injects hidden causal effects (e.g., "Treatment reduces submission time by 2.0 days").

2. Analyst (Bayesian Engine):

    - Aggregates data by Company (solving the "Unit of Analysis" problem).
    - Runs Monte Carlo simulations to estimate the posterior probability of lift
    - Calculates Expected Loss to quantify decision risk.

3. Referee (Decision Agent):

    - **Logic:** Uses a "Resilient Router" pattern. Tries GPT-4o first; auto-falls back to Gemini 1.5 Flash if OpenAI is down or API key is not provided.
    - **Rubric:** * If Prob > 95% → **SHIP**.
        - If Prob > 85% AND Risk < 0.1 → **SHIP (Low Risk)**.
        - Otherwise → **ROLLBACK**.

## 🛠️ Tech Stack
- Orchestration: LangGraph
- Reasoning: OpenAI GPT-4o / Google Gemini 1.5 Flash (Fallback)
- Inference: `scipy` (Bayesian approximation via T-distribution)
- Data: `pandas`, `numpy` (Vectorized generation)

## ⚡ Quick Start
1. Clone the repo
```bash
git clone https://github.com/tomasz-solis/product-referee.git
cd product-referee
```
2. Install dependencies
```bash
pip install -r requirements.txt
```
3. Set up keys 
Create a .env file:
```toml
OPENAI_API_KEY="sk-..."
GOOGLE_API_KEY="AIza..."
```
4. Run the Referee
```bash
streamlit run app.py
```

## Recent Updates

- added error handling and input validation
- refactored state management (removed file I/O)
- added logging throughout
- created config.py for constants
- added basic test suite

## License

MIT

## Contact

Tomasz Solis
- [LinkedIn](linkedin.com/in/tomaszsolis)
- [GitHub](github.com/tomasz-solis)