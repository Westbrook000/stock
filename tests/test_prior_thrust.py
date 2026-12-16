from itertools import accumulate

import pytest

from caisen.pattern_engine.pole_patterns import find_best_prior_thrust


@pytest.mark.parametrize("min_bars,max_bars", [(4, 25), (10, 60)], ids=["flag", "triangle"])
def test_prior_thrust_ends_at_highest_wick_in_its_own_window(min_bars, max_bars):
    closes = [30.0 + i for i in range(27)]
    highs = [close + 0.5 for close in closes]
    highs[13], highs[15], highs[26] = 66.15, 62.02, 62.02
    lows = [close - 0.5 for close in closes]

    def thrust_at(index):
        return find_best_prior_thrust(
            index, closes, highs, lows, [1.0] * len(closes), list(map(str, range(len(closes)))),
            list(range(len(closes))), list(accumulate(lows, min)), list(accumulate(highs, max)),
            min_bars=min_bars, max_bars=max_bars,
        )

    assert thrust_at(13).hi0_price == 66.15
    assert thrust_at(15) is None

    later_thrust = thrust_at(26)
    assert later_thrust.lo0_idx == 14
    assert later_thrust.hi0_price == 62.02
