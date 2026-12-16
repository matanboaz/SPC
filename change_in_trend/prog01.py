"""Historical entry point for positive-truncated mean prior; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection.research import detect_mean_prior


def prog01(x, mu, sigma, gamma, tau, cutoff):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    result = detect_mean_prior(
        observation_row(x), mean=mu, sd=sigma, gamma=gamma, tau=tau,
        threshold=cutoff, prior="positive-truncated", symmetric=False,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()
