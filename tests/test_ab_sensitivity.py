import numpy as np
import pandas as pd
import pytest

from ab.sensitivity import exclude_above_quantile


def test_quantile_sensitivity_keeps_raw_and_reports_exact_exclusions():
    original = pd.DataFrame({
        "version": ["gate_30", "gate_40"] * 10,
        "sum_gamerounds": np.arange(20),
    })
    original_copy = original.copy(deep=True)
    filtered, summary = exclude_above_quantile(original, quantile=0.9)
    assert original.equals(original_copy)
    assert summary["rows_before"] == 20
    assert summary["rows_excluded"] == 2
    assert summary["rows_after"] == 18
    assert filtered["sum_gamerounds"].max() <= summary["cutoff"]
    assert summary["excluded_by_group"] == {"gate_30": 1, "gate_40": 1}


@pytest.mark.parametrize("quantile", [0, 1, -0.1, 1.1])
def test_invalid_quantiles_are_rejected(quantile):
    frame = pd.DataFrame({"sum_gamerounds": [1, 2, 3]})
    with pytest.raises(ValueError):
        exclude_above_quantile(frame, quantile=quantile)
