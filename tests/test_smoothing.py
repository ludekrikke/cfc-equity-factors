import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.signal_smoothing import choose_lambdas, smooth_predictions


def _frame(values, ticker="A", start="2016-11-30"):
    dates = pd.date_range(start, periods=len(values), freq="ME")
    return pd.DataFrame({"date": dates, "ticker": ticker, "prediction": values,
                         "target": 0.0, "test_year": dates.year})


def test_blend_uses_raw_previous_month_and_the_years_lambda():
    out = smooth_predictions(_frame([1.0, 2.0, 4.0]), {2016: 0.5, 2017: 0.25})
    np.testing.assert_allclose(out["prediction"], [1.0, 1.5, 0.25 * 4 + 0.75 * 2])


def test_lambda_ignores_data_from_the_test_year_on():
    rng   = np.random.default_rng(0)
    dates = pd.date_range("2015-01-31", "2017-12-31", freq="ME")
    index = pd.MultiIndex.from_product([dates, [f"T{i}" for i in range(40)]],
                                       names=["Date", "Ticker"])
    factors = pd.DataFrame({"fwd_return_raw": rng.normal(size=len(index))}, index=index)
    val = index.to_frame(index=False).set_axis(["date", "ticker"], axis=1)
    val["prediction"] = rng.normal(size=len(val))
    val["test_year"]  = val["date"].dt.year + 1

    changed = factors.copy()
    late = changed.index.get_level_values("Date") >= "2016-12-31"
    changed.loc[late, "fwd_return_raw"] = rng.normal(size=late.sum()) * 5

    # December 2016 belongs to the validation year of 2017, so only 2016's
    # choice must be untouched by the change.
    assert choose_lambdas({0: val}, factors)[2016] == choose_lambdas({0: val}, changed)[2016]
