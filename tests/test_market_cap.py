"""Run with:  python -m pytest tests"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))

from market_cap import compute_market_cap, is_share_split, shares_in_current_units


def _monthly(values, start="2016-01-31"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="ME"),
                     dtype=float)


def _splits(**by_date):
    index = pd.DatetimeIndex([d[1:].replace("_", "-") for d in by_date])
    return pd.Series(list(by_date.values()), index=index, dtype=float)


def test_split_does_not_move_market_cap():
    shares = _monthly([100] * 12 + [400] * 12)
    close  = _monthly([10] * 24)                      # already restated for the 4:1
    cap    = compute_market_cap(close, shares, _splits(_2017_01_15=4))
    assert cap.to_numpy() == pytest.approx(4000)


def test_split_after_the_sample_is_applied():
    shares = _monthly([100] * 24)
    cap = compute_market_cap(_monthly([1] * 24), shares, _splits(_2025_11_17=10))
    assert cap.to_numpy() == pytest.approx(1000)


@pytest.mark.parametrize("switch", [7, 12, 17])
def test_share_count_switching_on_the_wrong_date(switch):
    shares = _monthly([100] * switch + [200] * (30 - switch))
    out = shares_in_current_units(shares, _splits(_2017_01_15=2))
    assert out.to_numpy() == pytest.approx(200)


def test_reverse_split():
    shares = _monthly([800] * 12 + [100] * 12)
    out = shares_in_current_units(shares, _splits(_2017_01_15=1 / 8))
    assert out.to_numpy() == pytest.approx(100)


def test_two_splits():
    shares = _monthly([1] * 12 + [4] * 24 + [40] * 12)
    out = shares_in_current_units(shares, _splits(_2017_01_15=4, _2019_01_15=10))
    assert out.to_numpy() == pytest.approx(40)


def test_spin_off_restates_price_not_shares():
    # The reported count never changes, and old counts are carried past the
    # spin-off date without picking up the ratio.
    assert not is_share_split(1.281)
    shares = _monthly([100])
    close  = _monthly([10] * 24)
    cap    = compute_market_cap(close, shares, _splits(_2017_01_15=1.281))
    assert cap.to_numpy() == pytest.approx([1281] * 12 + [1000] * 12)


def test_count_restated_twice():
    shares = _monthly([100] * 12 + [2500] * 2 + [500] * 10)
    out = shares_in_current_units(shares, _splits(_2017_01_15=5))
    assert out.to_numpy() == pytest.approx(500)


def test_counts_of_a_previous_ticker_owner_are_dropped():
    shares = _monthly([24, 24, 139], start="2023-05-31").rename("COHR")
    cap = compute_market_cap(_monthly([1] * 3, start="2023-05-31"), shares, _splits())
    assert cap.to_numpy() == pytest.approx(139)


def test_share_split_ratios():
    assert all(is_share_split(r) for r in (2, 1.5, 1.25, 50, 1 / 8, 1 / 3))
