"""Gaussian SR research models from the original numbered scripts.

Install ``requirements-research.txt`` before using this module. A mixture draws its
alternative once per possible change position, not separately at each sample.
"""

from collections.abc import Callable, Iterable
from decimal import ROUND_CEILING, Decimal, localcontext
from math import fsum, hypot, isfinite, log, log1p, sqrt
from sys import float_info
from typing import Literal

from scipy.special import betaln, erfcx, gammainc, gammaincc, gammaln, log_ndtr, logsumexp

from ._radial import log_chi_mgf
from .detectors import DetectionResult, _finite, _positive, detect_variance_shift


def _values(observations: Iterable[float], *, center: float | None, sd: float):
    _positive(sd, "sd")
    if center is not None:
        _finite(center, "mean")
    values = []
    original_by_value = {} if center is None else None
    for position, x in enumerate(observations, 1):
        x = float(x)
        _finite(x, f"observation {position}")
        if center is None:
            center = x  # Translation-invariant models do not need a known mean.
        z = (x - center) / sd
        _finite(z, f"standardized observation {position}")
        if original_by_value is not None and original_by_value.setdefault(z, x) != x:
            raise ValueError(f"centering or scaling erased a nonzero contrast at observation {position}")
        values.append(z)
    return values


def _result(log_scores: Iterable[float], threshold: float) -> DetectionResult:
    _positive(threshold, "threshold")
    log_threshold = log(threshold)
    scores = []
    alarm = None
    for position, score in enumerate(log_scores, 1):
        score = float(score)
        _finite(score, f"log score at observation {position}")
        scores.append(score)
        if alarm is None and score >= log_threshold:
            alarm = position
    return DetectionResult(alarm, tuple(scores))


def _mix(*scores: float) -> float:
    if len(scores) == 1:
        return scores[0]
    return float(logsumexp(scores)) - log(len(scores))


def _segments(values: list[float], term: Callable[[float, float], float], *, unknown_mean: bool):
    """Enumerate candidate start positions using sufficient statistics."""
    for end in range(1, len(values) + 1):
        total = fsum(values[:end]) if unknown_mean else 0.0
        suffix = 0.0
        terms = []
        for start in range(end - 1, -1, -1):
            length = end - start
            suffix += values[start]
            if unknown_mean:
                # Inner product and squared norm of the centered step vector.
                linear = 0.0 if start == 0 else suffix - (length / end) * total
                information = length * (start / end)
            else:
                linear, information = suffix, length
            contribution = term(linear, information)
            _finite(contribution, f"segment log likelihood at observation {end}")
            terms.append(contribution)
        yield logsumexp(terms)


def _log_mills(z: float) -> float:
    """Evaluate z²/2 + log Φ(z) for z <= 0 without cancellation."""
    return log(float(erfcx(-z / sqrt(2.0)))) - log(2.0)


def _mills_tail_correction(z: float) -> float:
    """Log correction after removing -log(-z)-log(sqrt(2*pi)), for z <= -100."""
    inverse_square = (1 / z) ** 2
    return log1p(inverse_square * (-1.0 + inverse_square * (
        3.0 + inverse_square * (-15.0 + inverse_square * (105.0 - 945.0 * inverse_square))
    )))


def detect_mean_prior(
    observations: Iterable[float],
    *,
    mean: float | None,
    sd: float,
    gamma: float,
    tau: float,
    threshold: float,
    prior: Literal["normal", "positive-truncated", "folded"] = "normal",
    symmetric: bool = False,
) -> DetectionResult:
    """Mean change with a normal-family prior on the shift in baseline SD units.

    Use ``mean=None`` for the location-invariant model with known SD.
    A symmetric prior mixes the chosen prior with its reflection equally.
    """
    _finite(gamma, "gamma")
    _positive(tau, "tau")
    if prior not in ("normal", "positive-truncated", "folded"):
        raise ValueError("prior must be normal, positive-truncated or folded")
    values = _values(observations, center=mean, sd=sd)

    def component(linear: float, information: float, location: float, *, mode: str):
        root = hypot(1.0, sqrt(information) * tau)
        scaled_linear = linear / root
        scaled_location = location / root
        spread_term = scaled_linear * tau
        log_root = log(root)

        if mode != "normal":
            prior_z = location / tau
            # Sum the numerator before dividing, particularly if the prior
            # location and likelihood term cancel near the positive boundary.
            try:
                posterior_z = fsum((linear * tau, prior_z)) / root
            except (OverflowError, ValueError) as exc:
                raise ValueError("normal prior tail is out of floating-point range") from exc
            _finite(prior_z, "standardized prior location")
            _finite(posterior_z, "standardized posterior location")

            if posterior_z <= 0.0:
                if mode == "truncated" and prior_z <= 0.0:
                    if max(prior_z, posterior_z) <= -100.0:
                        relative = (linear * tau) / prior_z
                        if relative > -1.0:
                            return fsum((
                                -log1p(relative),
                                _mills_tail_correction(posterior_z),
                                -_mills_tail_correction(prior_z),
                            ))
                    return _log_mills(posterior_z) - _log_mills(prior_z) - log_root
                score = _log_mills(posterior_z) - 0.5 * prior_z * prior_z - log_root
                return score - float(log_ndtr(prior_z)) if mode == "truncated" else score

            if mode == "truncated" and prior_z <= 0.0:
                return (0.5 * posterior_z * posterior_z + float(log_ndtr(posterior_z))
                        - _log_mills(prior_z) - log_root)

        midpoint_residual = (linear - (0.5 * information) * location) / root
        normal_score = (0.5 * spread_term * spread_term
                        + scaled_location * midpoint_residual - log_root)
        if mode == "normal":
            return normal_score
        score = normal_score + float(log_ndtr(posterior_z))
        return score - float(log_ndtr(prior_z)) if mode == "truncated" else score

    def one_direction(linear: float, information: float):
        if information == 0.0:
            return 0.0
        if prior != "folded":
            mode = "normal" if prior == "normal" else "truncated"
            return component(linear, information, gamma, mode=mode)
        # Integrate unnormalized positive parts of N(gamma,tau²) and
        # N(-gamma,tau²) separately; their masses already sum to one.
        return float(logsumexp([
            component(linear, information, location, mode="positive-part")
            for location in (gamma, -gamma)
        ]))

    def term(linear: float, information: float):
        positive = one_direction(linear, information)
        return _mix(positive, one_direction(-linear, information)) if symmetric else positive

    return _result(_segments(values, term, unknown_mean=mean is None), threshold)


def detect_mean_unknown_baseline(
    observations: Iterable[float], *, sd: float, shift_sd: float,
    threshold: float, symmetric: bool = False,
) -> DetectionResult:
    """Location-invariant mean change for a specified shift in baseline SD units."""
    _finite(shift_sd, "shift_sd")
    if shift_sd == 0.0:
        raise ValueError("shift_sd must be nonzero")
    values = _values(observations, center=None, sd=sd)

    def term(linear: float, information: float):
        slope = shift_sd * linear
        cost = 0.5 * (shift_sd * information) * shift_sd
        return _mix(slope - cost, -slope - cost) if symmetric else slope - cost

    return _result(_segments(values, term, unknown_mean=True), threshold)


def detect_variance_pair(
    observations: Iterable[float], *, mean: float, sd: float,
    increase_sd_ratio: float, decrease_sd_ratio: float, threshold: float,
) -> DetectionResult:
    """Equal mixture of an increase and decrease in standard deviation."""
    if not 0.0 < decrease_sd_ratio < 1.0 < increase_sd_ratio:
        raise ValueError("ratios must satisfy 0 < decrease_sd_ratio < 1 < increase_sd_ratio")
    values = tuple(observations)
    traces = [detect_variance_shift(values, mean=mean, sd=sd, sd_ratio=ratio, threshold=threshold)
              for ratio in (increase_sd_ratio, decrease_sd_ratio)]
    return _result((_mix(*pair) for pair in zip(*(trace.log_scores for trace in traces))), threshold)


def detect_variance_gamma(
    observations: Iterable[float], *, mean: float, sd: float, threshold: float,
    increase: tuple[float, float] | None = None,
    decrease: tuple[float, float] | None = None,
) -> DetectionResult:
    """Gamma prior on inverse variance ratio, with (shape, rate) pairs.

    Specify at least one direction. With both, mix the two conditioned priors
    equally. The increase prior has precision ratio below 1, decrease above 1.
    """
    if mean is None:
        raise ValueError("mean must be known for a Gamma variance prior")
    priors = []
    for parameters, tail in ((increase, gammainc), (decrease, gammaincc)):
        if parameters is None:
            continue
        shape, rate = parameters
        _positive(shape, "shape")
        _positive(rate, "rate")
        mass = float(tail(shape, rate))
        if mass <= 0.0:
            raise ValueError("Gamma prior mass is out of floating-point range")
        priors.append((shape, rate, tail, log(mass)))
    if not priors:
        raise ValueError("specify at least one of increase or decrease")
    values = _values(observations, center=mean, sd=sd)

    def term(sum_squares: float, length: int):
        contributions = []
        energy = sum_squares / 2
        for shape, rate, tail, log_prior_mass in priors:
            increment = length / 2
            post_shape, post_rate = shape + increment, rate + energy
            _finite(post_rate, "Gamma posterior rate")
            if post_shape == shape:
                raise ValueError("Gamma shape is too large to resolve the posterior increment")
            mass = float(tail(post_shape, post_rate))
            if mass <= 0.0:
                raise ValueError("Gamma posterior mass is out of floating-point range")
            # log Gamma(shape + increment) - log Gamma(shape), expressed
            # through log Beta to avoid subtracting almost equal large terms.
            log_gamma_ratio = gammaln(increment) - betaln(shape, increment)
            rate_fraction = energy / rate
            log_rate_ratio = (log1p(rate_fraction) if isfinite(rate_fraction)
                              else log(post_rate) - log(rate))
            contribution = (energy - shape * log_rate_ratio - increment * log(post_rate)
                            + log_gamma_ratio + log(mass) - log_prior_mass)
            _finite(contribution, "Gamma segment log likelihood")
            contributions.append(contribution)
        return _mix(*contributions)

    def scores():
        for end in range(1, len(values) + 1):
            sum_squares = 0.0
            contributions = []
            for start in range(end - 1, -1, -1):
                sum_squares += values[start] * values[start]
                contributions.append(term(sum_squares, end - start))
            yield logsumexp(contributions)

    return _result(scores(), threshold)


def gamma_precision_grid(
    *, shape: float, rate: float, low: float, high: float, step: float,
) -> tuple[tuple[float, float], ...]:
    """Discretize Gamma(shape, rate) on a regular precision grid [low, high).

    Return (precision ratio, log probability) pairs. Grid bounds are modeling
    choices, not claims that the discrete prior equals the continuous one.
    """
    for name, value in zip(("shape", "rate", "low", "high", "step"), (shape, rate, low, high, step)):
        _positive(value, name)
    if not 1e-12 <= shape <= 1e18 or not 1e-12 <= rate <= 1e18:
        raise ValueError("Gamma grid shape and rate must be in [1e-12, 1e18]")
    if not 1e-12 <= low < high <= 1e12:
        raise ValueError("Gamma grid bounds must satisfy 1e-12 <= low < high <= 1e12")
    lower, upper, increment = map(lambda value: Decimal(str(value)), (low, high, step))
    count = int(((upper - lower) / increment).to_integral_value(rounding=ROUND_CEILING))
    if count > 10_000:
        raise ValueError("grid cannot exceed 10,000 points")
    points = [float(lower + i * increment) for i in range(count)]
    if any(a >= b for a, b in zip(points, points[1:])) or any(point >= high for point in points):
        raise ValueError("grid step is too small for distinct floating-point points")
    # Gamma kernels can be almost equal even when their two log terms are
    # enormous. Subtract a common reference and the maximum before converting
    # to float; converting absolute log kernels first would lose their weights.
    with localcontext() as context:
        context.prec = 60
        kernel_shape = Decimal.from_float(float(shape)) - 1
        kernel_rate = Decimal.from_float(float(rate))
        reference = Decimal.from_float(points[0])
        relative_logs = []
        for point in points:
            value = Decimal.from_float(point)
            relative_logs.append(kernel_shape * (value / reference).ln()
                                 - kernel_rate * (value - reference))
        pivot = max(relative_logs)
        weights = [float(weight - pivot) for weight in relative_logs]
    normalizer = float(logsumexp(weights))
    return tuple((point, weight - normalizer) for point, weight in zip(points, weights))


_MIN_CONTRAST = sqrt(float_info.min)


def _squared_contrast(value: float) -> float:
    """Do not treat a nonzero contrast as zero or as a subnormal energy."""
    if 0.0 < abs(value) < _MIN_CONTRAST:
        raise ValueError("nonzero contrast is too small to square reliably")
    energy = value * value
    _finite(energy, "squared contrast")
    return energy


def _scaled_value(value: float, divisor: float) -> float:
    scaled = value / divisor
    if value and abs(scaled) < _MIN_CONTRAST:
        raise ValueError("nonzero scaled observation is too small to square reliably")
    return scaled


def _add_moment(mean: float, ss: float, count: int, value: float) -> tuple[float, float]:
    if count == 1:
        return value, 0.0
    residual = value - mean
    updated_mean = mean + residual / count
    # This identity avoids losing the increment when updated_mean rounds to
    # value, as can happen when the two observations are adjacent floats.
    updated_ss = ss + ((count - 1) / count) * _squared_contrast(residual)
    _finite(updated_ss, "contrast energy")
    return updated_mean, updated_ss


def _prefix_moments(values: list[float]) -> list[tuple[float, float]]:
    moments = [(0.0, 0.0)]
    for count, value in enumerate(values, 1):
        moments.append(_add_moment(*moments[-1], count, value))
    return moments


def _scaled_prefixes(values: list[float]):
    """Represent a location-scale prefix without using any future samples."""
    if len(values) > 1 and values[0] == values[1]:
        raise ValueError("the first two observations must differ for location-scale direction")
    divisor = 0.0
    for end, newest in enumerate(values, 1):
        divisor = max(divisor, abs(newest))
        if end >= 2:
            original_by_scaled = {}
            prefix = []
            for sample in values[:end]:
                scaled = _scaled_value(sample, divisor)
                if original_by_scaled.setdefault(scaled, sample) != sample:
                    raise ValueError(f"scaling erased a nonzero contrast at observation {end}")
                prefix.append(scaled)
            yield prefix


def detect_mean_location_scale(
    observations: Iterable[float], *, gamma: float, threshold: float,
    tau: float | None = None, symmetric: bool = False,
) -> DetectionResult:
    """Mean change when both baseline mean and baseline SD are unknown.

    ``gamma`` is the fixed standardized shift when ``tau`` is omitted. Set
    positive ``tau`` for a normal prior with location ``gamma``. ``symmetric``
    mixes the alternative and its reflection. This is a small-sample scan.
    """
    _finite(gamma, "gamma")
    if abs(gamma) > 32:
        raise ValueError("location-scale mean model requires |gamma| <= 32")
    if tau is not None:
        _positive(tau, "tau")
        if tau > 32:
            raise ValueError("location-scale mean model requires tau <= 32")
    elif gamma == 0.0:
        raise ValueError("fixed standardized shift must be nonzero")
    values = _values(observations, center=None, sd=1.0)

    def one_direction(a: float, b: float, dimension: int) -> float:
        if dimension == 1:
            # Only the contrast sign is observed. Under the normal prior
            # the contrast has mean gamma * h and variance 1 + tau² * b.
            divisor = hypot(1.0, tau * sqrt(b)) if tau is not None else 1.0
            return log(2.0) + float(log_ndtr(gamma * a / divisor))
        if tau is None:
            return log_chi_mgf(dimension, gamma*a) - 0.5*gamma*gamma*b
        root_e = hypot(1.0, tau*sqrt(b))
        root_f = hypot(1.0, tau*sqrt(max(0.0, b-a*a)))
        z = (gamma*a/root_e)/root_f
        return (-log(root_e) - 0.5*(gamma/root_e)**2*b
                - dimension*(log(root_f) - log(root_e)) + log_chi_mgf(dimension, z))

    def scores():
        if values:
            yield 0.0
        for scaled in _scaled_prefixes(values):
            end = len(scaled)
            earlier = _prefix_moments(scaled)
            norm = sqrt(earlier[-1][1])
            if norm == 0.0:
                raise ValueError("contrast norm is out of floating-point range")
            later_mean = later_ss = 0.0
            contributions = [0.0]  # A whole-prefix shift disappears under centering.
            for start in range(end - 1, 0, -1):
                count = end - start
                later_mean, later_ss = _add_moment(later_mean, later_ss, count, scaled[start])
                b = start * (count / end)
                a = (b / norm) * (later_mean - earlier[start][0])
                # The norm bound is exact; correct small roundoff from moments.
                bound = sqrt(b)
                if abs(a) > bound * (1.0 + 1e-12):
                    raise ValueError("contrast projection is out of floating-point range")
                a = min(bound, max(-bound, a))
                if end == 2:
                    a = bound if a > 0 else -bound
                score = one_direction(a, b, end-1)
                if symmetric:
                    score = _mix(score, one_direction(-a, b, end-1))
                _finite(score, f"segment log likelihood at observation {end}")
                contributions.append(score)
            yield logsumexp(contributions)

    return _result(scores(), threshold)


def detect_variance_invariant(
    observations: Iterable[float], *, mean: float | None, sd: float | None,
    precision_prior: Iterable[tuple[float, float]], threshold: float,
) -> DetectionResult:
    """Variance change with an unknown mean, SD, or both.

    Use location contrasts for an unknown mean, and retain only the direction
    of the resulting vector for an unknown scale. Supply (inverse variance
    ratio, log weight) pairs; their weights are normalized.
    """
    if mean is not None and sd is not None:
        raise ValueError("mean or sd must be unknown; use a known-baseline method instead")
    prior = tuple(precision_prior)
    if not prior:
        raise ValueError("precision_prior must contain at least one alternative")
    for precision, weight in prior:
        _positive(precision, "precision ratio")
        if not 1e-12 <= precision <= 1e12:
            raise ValueError("invariant variance requires precision ratios in [1e-12, 1e12]")
        _finite(weight, "log weight")
    weights = [weight for _, weight in prior]
    pivot = max(weights)
    relative = [weight - pivot for weight in weights]
    log_normalizer = float(logsumexp(relative))
    prior = tuple((precision, relative[i] - log_normalizer)
                  for i, (precision, _) in enumerate(prior) if isfinite(relative[i]))
    values = _values(observations, center=mean, sd=sd if sd is not None else 1.0)

    def known_scale_scores():
        # Running means and centered sums of squares avoid subtracting the
        # squared raw sum from the sum of squares for either group.
        prefix = _prefix_moments(values)
        if values:
            yield 0.0  # One observation has no location contrast.
        for end in range(2, len(values) + 1):
            later_mean = later_ss = 0.0
            contributions = []
            for start in range(end - 1, -1, -1):
                count = end - start
                later_mean, later_ss = _add_moment(later_mean, later_ss, count, values[start])
                gap = prefix[start][0] - later_mean if start else 0.0
                for precision, weight in prior:
                    log_precision = log(precision)
                    if not start:
                        log_det = (end - 1) * log_precision
                        delta_ss = (1 - precision) * later_ss
                    else:
                        total_weight = start + count * precision
                        # Difference of pooled-group between sums of squares.
                        between = ((start / end) * (start / total_weight)) * count * (1 - precision)
                        delta_ss = (1 - precision) * later_ss + (between * gap) * gap
                        log_det = count * log_precision + log(end) - log(total_weight)
                    contribution = (log_det + delta_ss) / 2
                    _finite(contribution, f"segment log likelihood at observation {end}")
                    contributions.append(weight + contribution)
            yield logsumexp(contributions)

    def unknown_scale_scores():
        prefix_energy = [0.0]
        # Normalize each prefix by its own max magnitude so future data never
        # changes the numeric scaling of an earlier score.
        prefix_max = [0.0]
        for x in values:
            divisor = max(prefix_max[-1], abs(x))
            if divisor == 0.0:
                raise ValueError("initial observation equals the known mean; direction is undefined")
            relative_max = _scaled_value(prefix_max[-1], divisor)
            scaled_x = _scaled_value(x, divisor)
            prefix_energy.append(prefix_energy[-1] * relative_max**2 + scaled_x**2)
            prefix_max.append(divisor)
        if values:
            yield 0.0  # Its direction is just its sign and does not depend on scale.
        for end in range(2, len(values) + 1):
            divisor = prefix_max[end]
            later_energy = 0.0
            contributions = []
            for start in range(end - 1, -1, -1):
                later_energy += _scaled_value(values[start], divisor)**2
                earlier_energy = prefix_energy[start] * _scaled_value(prefix_max[start], divisor)**2
                fraction_later = later_energy / (earlier_energy + later_energy)
                for precision, weight in prior:
                    if not start:
                        contribution = 0.0  # A common rescaling leaves direction unchanged.
                    else:
                        if 0.5 < precision < 2.0:
                            log_energy_ratio = log1p((precision - 1) * fraction_later)
                        else:
                            # Keep the earlier fraction independently, avoiding
                            # 1 - fraction_later cancellation for tiny ratios.
                            ratio = (earlier_energy + precision * later_energy) / (earlier_energy + later_energy)
                            _positive(ratio, "weighted energy ratio")
                            log_energy_ratio = log(ratio)
                        contribution = ((end - start) * log(precision) - end * log_energy_ratio) / 2
                    _finite(contribution, f"segment log likelihood at observation {end}")
                    contributions.append(weight + contribution)
            yield logsumexp(contributions)

    def unknown_mean_and_scale_scores():
        if values:
            yield 0.0
        for scaled in _scaled_prefixes(values):
            end = len(scaled)
            if end == 2:
                yield log(2.0)  # One contrast sign: every candidate's LR is 1.
                continue
            earlier = _prefix_moments(scaled)
            _positive(earlier[-1][1], "contrast energy")
            log_total_energy = log(earlier[-1][1])
            later_mean = later_ss = 0.0
            contributions = []
            for start in range(end - 1, -1, -1):
                count = end - start
                later_mean, later_ss = _add_moment(later_mean, later_ss, count, scaled[start])
                if start == 0:
                    # Under a whole-prefix scale change, the direction is identical.
                    contributions.append(0.0)
                    continue
                earlier_mean, earlier_ss = earlier[start]
                gap = earlier_mean - later_mean
                for precision, weight in prior:
                    log_precision = log(precision)
                    log_total_weight = float(logsumexp((log(start), log(count) + log_precision)))
                    energies = []
                    if earlier_ss > 0.0:
                        energies.append(log(earlier_ss))
                    if later_ss > 0.0:
                        energies.append(log(later_ss) + log_precision)
                    if gap != 0.0:
                        energies.append(log(start) + log(count) + log_precision
                                        - log_total_weight + 2 * log(abs(gap)))
                    if not energies:
                        raise ValueError("weighted contrast energy is out of floating-point range")
                    log_weighted_energy = float(logsumexp(energies))
                    contribution = (count * log_precision + log(end) - log_total_weight
                                    + (end - 1) * (log_total_energy - log_weighted_energy)) / 2
                    _finite(contribution, f"segment log likelihood at observation {end}")
                    contributions.append(weight + contribution)
            yield logsumexp(contributions)

    if sd is not None:
        scores = known_scale_scores()
    elif mean is not None:
        scores = unknown_scale_scores()
    else:
        scores = unknown_mean_and_scale_scores()
    return _result(scores, threshold)
