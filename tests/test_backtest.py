from tests.test_core import sample
from fais.backtest import run_backtest

def test_backtest_metrics_are_bounded():
    result=run_backtest(sample())
    m=result["metrics"]
    assert m["trades"] >= 0
    assert 0 <= m["win_rate"] <= 1
    assert 0 <= m["max_drawdown"] <= 1
    assert result["assumptions"]["intrabar_tie_break"] == "stop first"
