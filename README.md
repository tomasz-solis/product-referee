# Product Referee

A synthetic pipeline for experiment decisions in B2B product tests. It simulates an experiment, estimates the treatment effect with Bayesian inference, and applies a fixed ship-or-rollback rule based on posterior probability and expected loss.

It is about the decision. A p-value says whether a result is surprising under a null. Product teams usually need something else: given the likely lift and the cost of being wrong, should we ship?

## Flow

LangGraph runs three stages:

```mermaid
graph TD
    A[Start] --> B(Simulator)
    B -->|Raw logs + metadata| C(Analyst)
    C -->|Posterior lift + expected loss| D(Referee)
    D -->|Verdict + rationale| E[End]
```

| Stage | What it does |
|---|---|
| Simulator | Generates synthetic fintech transaction data, randomised at company level (not user level), with a known injected effect so the pipeline can be checked against the truth. |
| Analyst | Aggregates to company level before inference, then estimates the posterior probability of a positive lift and the expected loss from shipping if the true effect is zero or negative. |
| Referee | Applies a fixed decision rule and explains it in plain language. In the simulation demo, the LLM is given the rule, applies it and writes the explanation. In the upload path, the rule runs in code. |

Decision rule:

| Condition | Verdict |
|---|---|
| Probability of positive lift above 95% | Ship |
| Probability above 85% and expected loss below 0.1 | Ship as low risk |
| Anything else | Roll back |

## Scope

A method demo on synthetic data with a known injected effect. It isn't calibrated on real transactions, and the thresholds are chosen, not learned. Read it as a worked example of risk-aware experiment decisions, not a production policy.

## Stack

- Orchestration: LangGraph.
- Explanations: GPT-4o, with Gemini 1.5 Flash as fallback.
- Inference: SciPy.
- Data: pandas, NumPy.

## Quick start

```bash
git clone https://github.com/tomasz-solis/product-referee.git
cd product-referee
pip install -r requirements.txt
```

Add a `.env` file with your keys:

```text
OPENAI_API_KEY="sk-..."
GOOGLE_API_KEY="AIza..."
```

Run it:

```bash
streamlit run app.py
```

## License

MIT
