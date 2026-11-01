from akrasia.dashboard import example_inputs, rush_report


def test_rush_report_example():
    act, ass = example_inputs()
    rep = rush_report(act, ass, schedule_days_35=[12, 24])
    assert rep.height == 2
    assert (rep["rush_ratio"] > 1).all()           # the synthetic half of students rushes
    assert rep["suggested_interim_deadlines_days"][0] == "12 24"
