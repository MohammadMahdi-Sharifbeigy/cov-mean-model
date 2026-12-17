import matplotlib

matplotlib.use("Agg")

import pytest


@pytest.fixture
def fake_session():
    """Factory for a session dict with the schema of paper_data.load_session (completed in Task 2)."""

    def make(monkey="Tony", n_units=20, n_trials=40, seed=0):
        return {}

    return make
