"""Adapters for numbered scripts; the research API takes plain iterables."""


def observation_row(values):
    """Accept a sequence or one pandas/NumPy row, with no pandas dependency."""
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()
    if getattr(values, "ndim", 1) == 2 and values.shape[0] == 1:
        return values[0]
    if getattr(values, "ndim", 1) != 1:
        raise ValueError("observations must be a one-dimensional sequence or a single row")
    return values


def historical_tuple(result):
    """Keep the old two-item shape; the second value was always zero."""
    return result.alarm, 0


def entry_point():
    raise SystemExit("Use the named functions in spc_detection.research. See docs/legacy.md.")


def fixed_precision_prior(eta):
    """Convert an SD ratio to one precision point, rejecting extreme ratios."""
    from math import exp, log

    from .detectors import _positive

    _positive(eta, "sd ratio")
    if eta == 1.0:
        raise ValueError("sd ratio must differ from 1")
    try:
        precision = exp(-2 * log(eta))
    except OverflowError as exc:
        raise ValueError("precision ratio is out of floating-point range") from exc
    _positive(precision, "precision ratio")
    return ((precision, 0.0),)


def variance_pair_prior(increase, decrease):
    if not 0.0 < decrease < 1.0 < increase:
        raise ValueError("ratios must satisfy 0 < decrease < 1 < increase")
    return (*fixed_precision_prior(increase), *fixed_precision_prior(decrease))


def directional_grid(shape, rate, low, high, step, *, increase):
    from .research import gamma_precision_grid

    if increase and high > 1.0:
        raise ValueError("increase grid must be below precision ratio 1")
    if not increase and low <= 1.0:
        raise ValueError("decrease grid must be above precision ratio 1")
    return gamma_precision_grid(shape=shape, rate=rate, low=low, high=high, step=step)


def equal_grid_mixture(first, second):
    from math import log

    return tuple((point, log_weight - log(2.0)) for point, log_weight in (*first, *second))
