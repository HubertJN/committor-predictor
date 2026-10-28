"""Tests for committor.conditions."""

import pytest

from committor import conditions


def test_table_has_21_sorted_conditions():
    cs = conditions.load_conditions()
    assert len(cs) == 21
    assert cs == sorted(cs, key=lambda c: (c.beta, c.h))


def test_tag_and_lookup():
    c = conditions.get_condition(0.55, 0.07)
    assert c.tag == "0.550_0.070"
    assert c.lgcs_qB == 400
    with pytest.raises(KeyError):
        conditions.get_condition(0.55, 0.071)
