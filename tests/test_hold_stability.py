from scripts.verify_hold_stability import run_experiment


def test_hold_stability():

    results = run_experiment(
        use_commanded_state=True
    )

    assert len(results) == 10

    for result in results:

        assert result["displacement_mm"] < 0.1


def test_hold_drift_reduction():

    measured = run_experiment(
        use_commanded_state=False
    )

    commanded = run_experiment(
        use_commanded_state=True
    )

    measured_drift = measured[-1][
        "displacement_mm"
    ]

    commanded_drift = commanded[-1][
        "displacement_mm"
    ]

    assert measured_drift > 1.0

    assert commanded_drift < 0.1

    assert commanded_drift < measured_drift * 0.01