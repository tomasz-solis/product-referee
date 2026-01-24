import pytest
import pandas as pd
import numpy as np

from agents.tools import BayesianReasoning

def test_basic():
    data = {
        'company_id': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        'experiment_group': ['control'] * 6 + ['treatment'] * 6,
        'days_to_submit': [10, 11, 10, 9, 10, 11, 7, 8, 7, 6, 7, 8]
    }
    df = pd.DataFrame(data)
    tool = BayesianReasoning()
    result = tool.analyze_experiment(df, metric='days_to_submit')
    assert 'value' in result
    assert 'lift_mean' in result
    assert 0 <= result['value'] <= 100

def test_empty():
    df = pd.DataFrame()
    tool = BayesianReasoning()
    with pytest.raises(ValueError):
        tool.analyze_experiment(df)

def test_missing_cols():
    df = pd.DataFrame({
        'company_id': [1, 2, 3],
        'wrong_column': ['a', 'b', 'c']
    })
    tool = BayesianReasoning()
    with pytest.raises(ValueError):
        tool.analyze_experiment(df)

def test_not_enough_data():
    df = pd.DataFrame({
        'company_id': [1, 2],
        'experiment_group': ['control', 'treatment'],
        'days_to_submit': [10, 8]
    })
    tool = BayesianReasoning()
    with pytest.raises(ValueError):
        tool.analyze_experiment(df)

def test_winner():
    np.random.seed(42)
    data = {
        'company_id': list(range(1, 51)) + list(range(51, 101)),
        'experiment_group': ['control'] * 50 + ['treatment'] * 50,
        'days_to_submit': [10] * 50 + [5] * 50
    }
    df = pd.DataFrame(data)
    tool = BayesianReasoning()
    result = tool.analyze_experiment(df, metric='days_to_submit')
    assert result['value'] > 99
    assert result['lift_mean'] > 4
