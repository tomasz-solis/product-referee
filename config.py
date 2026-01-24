from dotenv import load_dotenv

load_dotenv()

OPENAI_MODEL = "gpt-4o"
GEMINI_MODEL = "gemini-1.5-flash"
TEMPERATURE = 0

MONTE_CARLO_SAMPLES = 100_000

DECISION_THRESHOLDS = {
    'high_confidence': 95.0,
    'medium_confidence': 85.0,
    'max_risk_medium': 0.1
}

MAX_CSV_ROWS = 1_000_000
MAX_STRING_LENGTH = 1000
