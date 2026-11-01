from datetime import date

import pytest

from akrasia.validate_zm import mucd_from_delta, parse_date_list, parse_number_list


def test_parse_date_list_without_eval():
    s = "[datetime.date(2021, 1, 28), datetime.date(2021, 2, 9)]"
    assert parse_date_list(s) == [date(2021, 1, 28), date(2021, 2, 9)]


def test_parse_number_list_rejects_code():
    assert parse_number_list("[0, 1.0, 0.5]") == [0.0, 1.0, 0.5]
    with pytest.raises(ValueError):
        parse_number_list("__import__('os')")


def test_mucd_trims_excess_credit_on_last_session():
    # 7.5 h total: last non-zero day (index 3) is reduced by 0.5
    mucd, d = mucd_from_delta([0, 3.0, 0, 4.5], total_credits=7.5)
    assert d == [0, 3.0, 0, 4.0]
    assert mucd == pytest.approx((1 * 3.0 + 3 * 4.0) / 7)
