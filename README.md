# Product Referee

Product Referee is a synthetic experiment-decision pipeline for B2B product
tests. It simulates an experiment, estimates the treatment effect with Bayesian
inference, and applies a deterministic ship-or-rollback rule based on posterior
probability and expected loss.

The project is about the decision layer. A p-value answers whether the observed
result is surprising under a null. Product teams usually need a different answer:
given the likely lift and the cost of being wrong, should we ship?

## Flow

Three stages are orchestrated with LangGraph:

```mermaid
graph TD
    A[Start] --> B(Simulator)
    B -->|Raw logs + metadata| C(Analyst)
    C -->|Posterior lift + expected loss| D(Referee)
    D -->|Verdict + rationale| E[End]
```

Simulator:

- generates synthetic fintech transaction data
- randomizes at company level, not user level
- injects a known causal effect so the pipeline can be checked against ground
  truth

Analyst:

- aggregates to the company level before inference
- estimates posterior probability of positive lift
- estimates expected loss from shipping when the true effect is null or negative

Referee:

- applies a fixed decision rule
- uses an LLM only to write the rationale in plain language
- keeps the decision deterministic across providers

Decision rule:

- probability of positive lift above 95%: ship
- probability above 85% and expected loss below 0.1: ship as low risk
- otherwise: roll back

## Scope

This is a method demonstration on synthetic data with a known injected effect. It
is not calibrated on real transaction data, and the thresholds are chosen rather
than learned. Treat it as a worked example of risk-aware experiment decisions,
not as a production policy.

## Tech Stack

- Orchestration: LangGraph
- Rationale generation: GPT-4o, with Gemini 1.5 Flash as fallback
- Inference: SciPy
- Data: pandas, NumPy

## Quick Start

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
