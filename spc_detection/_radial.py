"""Scalar log moment-generating function for a chi-distributed radius."""

from math import exp, hypot, isfinite, log, log1p, sqrt

from scipy.integrate import quad
from scipy.special import erfcx, gammaln, log_ndtr


def _log1p_minus_value(value: float) -> float:
    if abs(value) >= 1e-4:
        return log1p(value) - value
    return value * value * (-0.5 + value * (1/3 + value * (-0.25 + value / 5)))


def log_chi_mgf(dimension: int, t: float) -> float:
    """Compute log E[exp(tR)] for R ~ chi(dimension), in log scale."""
    if t == 0.0:
        return 0.0
    if dimension == 1:
        # The chi-one radius is a half normal. Complete the square, using a
        # scaled tail on the negative side rather than subtracting large logs.
        if t < 0.0:
            return log(float(erfcx(-t / sqrt(2.0))))
        return log(2.0) + 0.5*t*t + float(log_ndtr(t))

    power = dimension - 1
    discriminant = hypot(t, 2.0 * sqrt(power))
    mode = (t + discriminant) / 2 if t > 0.0 else 2.0*power / (discriminant - t)
    width = mode / hypot(mode, sqrt(power))

    def scaled_integrand(coordinate: float) -> float:
        delta = width * coordinate
        relative = delta / mode
        if relative <= -1.0:
            return 0.0
        # Subtract the peak analytically so the integrand stays in [0,1].
        return exp(power * _log1p_minus_value(relative) - 0.5*delta*delta)

    # To the left of the mode, the second derivative in these coordinates
    # is no greater than -1, so the omitted Gaussian tail is negligible.
    left = max(-mode / width, -40.0)
    abs_tol = rel_tol = 2e-12
    negative, negative_error = quad(scaled_integrand, left, 0.0, epsabs=abs_tol, epsrel=rel_tol)
    positive, positive_error = quad(scaled_integrand, 0.0, float("inf"), epsabs=abs_tol, epsrel=rel_tol)
    integral = negative + positive
    if (not isfinite(integral) or integral <= 0.0
            or negative_error + positive_error > 1e-9 * integral):
        raise ValueError("chi-radius integral did not converge")
    peak = power * log(mode) - 0.5*mode*mode + t*mode
    log_normalizer = (dimension/2 - 1) * log(2.0) + gammaln(dimension/2)
    return peak + log(width) + log(integral) - log_normalizer
