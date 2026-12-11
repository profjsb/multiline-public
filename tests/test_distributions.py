"""Test suite for distributions module."""

import numpy as np
import pytest

from multiline import distributions


class TestInverseChiSquared:
    """Test inverse chi-squared distribution functions."""

    def test_rinvchisq_basic(self):
        """Test basic sampling from inverse chi-squared distribution."""
        nu = 5.0
        scale = 2.0
        size = 1000

        samples = distributions.rinvchisq(nu, scale, size=size)

        assert samples.shape == (size,)
        assert np.all(samples > 0), "All samples should be positive"
        assert np.isfinite(samples).all(), "All samples should be finite"

    def test_rinvchisq_scalar(self):
        """Test scalar sampling from inverse chi-squared distribution."""
        nu = 3.0
        scale = 1.0

        sample = distributions.rinvchisq(nu, scale, size=[1])

        assert sample.shape == (1,)
        assert sample > 0

    def test_rinvchisq_vectorized(self):
        """Test vectorized sampling."""
        nu = 4.0
        scale = 1.5
        size = [10, 5]

        samples = distributions.rinvchisq(nu, scale, size=size)

        assert samples.shape == (10, 5)
        assert np.all(samples > 0)

    def test_dinvchisq_noconst_log_scale(self):
        """Test log density of inverse chi-squared (without constant)."""
        x = 2.0
        nu = 5.0
        scale = 1.0

        log_dens = distributions.dinvchisq_noconst(x, nu, scale, log_scale=True)

        assert np.isfinite(log_dens)
        assert isinstance(log_dens, (int, float, np.number))

    def test_dinvchisq_noconst_regular_scale(self):
        """Test regular density of inverse chi-squared (without constant)."""
        x = 2.0
        nu = 5.0
        scale = 1.0

        dens = distributions.dinvchisq_noconst(x, nu, scale, log_scale=False)

        assert dens > 0
        assert np.isfinite(dens)

    def test_dinvchisq_consistency(self):
        """Test consistency between log and regular density."""
        x = 2.0
        nu = 5.0
        scale = 1.0

        log_dens = distributions.dinvchisq_noconst(x, nu, scale, log_scale=True)
        dens = distributions.dinvchisq_noconst(x, nu, scale, log_scale=False)

        assert np.allclose(log_dens, np.log(dens))

    def test_dinvchisq_vectorized(self):
        """Test vectorized density computation."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        nu = 5.0
        scale = 1.0

        log_dens = distributions.dinvchisq_noconst(x, nu, scale, log_scale=True)

        assert log_dens.shape == x.shape
        assert np.all(np.isfinite(log_dens))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
