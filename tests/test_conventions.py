"""Tests for multiline.conventions (intercept coordinate conventions)."""

import numpy as np
import pytest

from multiline.conventions import LOG_P_REF, intercept_at, predict


def test_reference_period():
    assert np.isclose(LOG_P_REF, np.log10(30.0))


def test_claude_md_example():
    # CLAUDE.md: beta = [16.758, -4.197]; y(P=30 d) = 10.56 mag.
    assert intercept_at(16.758, -4.197, LOG_P_REF) == pytest.approx(10.559, abs=1e-3)
    assert predict(16.758, -4.197, 1.0) == pytest.approx(12.561)


def test_round_trip():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    a30 = intercept_at(a, b, LOG_P_REF)
    np.testing.assert_allclose(intercept_at(a30, b, 0.0, x_origin=LOG_P_REF), a)


def test_prediction_agrees_at_reference():
    a, b = np.array([16.0, 17.5]), np.array([-4.0, -3.2])
    np.testing.assert_allclose(predict(a, b, LOG_P_REF), intercept_at(a, b, LOG_P_REF))


def test_broadcasts_over_draws():
    a = np.zeros((2, 5, 3))
    b = np.ones(3)
    out = intercept_at(a, b, 2.0)
    assert out.shape == (2, 5, 3)
    np.testing.assert_allclose(out, 2.0)
