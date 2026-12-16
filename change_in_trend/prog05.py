"""Historical entry point for mean change with unknown baseline mean; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection.research import detect_mean_unknown_baseline


def prog05(x, sigma, theta, A):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    result = detect_mean_unknown_baseline(
        observation_row(x), sd=sigma, shift_sd=theta, threshold=A, symmetric=False,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()
