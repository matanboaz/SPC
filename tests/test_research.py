"""Independent density/quadrature checks for original research algorithms."""

import math
import unittest

try:
    import numpy as np
    from scipy.integrate import quad
    from scipy.linalg import helmert
    from scipy.stats import gamma as gamma_dist, norm
except ImportError as exc:
    raise unittest.SkipTest("install requirements-research.txt to test these models") from exc

from spc_detection.research import (
    detect_mean_prior,
    detect_mean_unknown_baseline,
    detect_variance_gamma,
    detect_variance_pair,
)


class ResearchTests(unittest.TestCase):
    data = np.array([0.4, -0.8, 1.7, 1.2, 2.4])
    mean = 0.3
    sd = 0.9

    def assert_scores(self, result, candidate_lr, threshold):
        expected = [sum(candidate_lr(start, end) for start in range(end))
                    for end in range(1, self.data.size + 1)]
        np.testing.assert_allclose(np.exp(result.log_scores), expected, rtol=1e-9)
        self.assertEqual(result.alarm, next((i for i, s in enumerate(expected, 1)
                                             if s >= threshold), None))

    def test_mean_prior_with_density_quadrature(self):
        gamma, tau, threshold = 0.6, 0.8, 3.7
        for mean in (self.mean, None):
            for kind in ("normal", "positive-truncated", "folded"):
                for symmetric in (False, True):
                    with self.subTest(mean=mean, kind=kind, symmetric=symmetric):
                        result = detect_mean_prior(self.data, mean=mean, sd=self.sd,
                            gamma=gamma, tau=tau, prior=kind, symmetric=symmetric,
                            threshold=threshold)

                        def candidate_lr(start, end):
                            z = self.data[:end] / self.sd
                            step = np.arange(end) >= start
                            if mean is None:
                                contrasts = helmert(end)
                                z, step = contrasts @ z, contrasts @ step
                            else:
                                z = z - self.mean / self.sd
                            baseline = norm.logpdf(z).sum()

                            def integrand(delta, sign):
                                fixed_lr = math.exp(norm.logpdf(z - sign*delta*step).sum() - baseline)
                                density = norm.pdf(delta, gamma, tau)
                                if kind == "positive-truncated":
                                    density /= norm.sf(0.0, gamma, tau)
                                elif kind == "folded":
                                    density += norm.pdf(-delta, gamma, tau)
                                return fixed_lr * density

                            lower = -np.inf if kind == "normal" else 0.0
                            positive = quad(integrand, lower, np.inf, args=(1,), epsabs=1e-11)[0]
                            negative = quad(integrand, lower, np.inf, args=(-1,), epsabs=1e-11)[0]
                            return (positive + negative) / 2 if symmetric else positive

                        self.assert_scores(result, candidate_lr, threshold)

    def test_unknown_mean_fixed_shift_uses_normal_contrasts(self):
        delta, threshold = 1.1, 4.8
        for symmetric in (False, True):
            result = detect_mean_unknown_baseline(self.data + 29.0, sd=self.sd, shift_sd=delta,
                threshold=threshold, symmetric=symmetric)

            def candidate_lr(start, end):
                contrasts = helmert(end)
                values = contrasts @ self.data[:end] / self.sd
                shift = delta * (contrasts @ (np.arange(end) >= start))
                base = norm.logpdf(values).sum()
                plus = math.exp(norm.logpdf(values - shift).sum() - base)
                minus = math.exp(norm.logpdf(values + shift).sum() - base)
                return (plus + minus) / 2 if symmetric else plus

            self.assert_scores(result, candidate_lr, threshold)

    def test_gamma_priors_against_density_quadrature(self):
        parameters = [(2.3, 1.4), (3.1, 2.2)]
        threshold = 4.8
        for inc, dec in ((parameters[0], None), (None, parameters[1]), tuple(parameters)):
            with self.subTest(increase=inc, decrease=dec):
                result = detect_variance_gamma(self.data, mean=self.mean, sd=self.sd,
                    threshold=threshold, increase=inc, decrease=dec)

                def candidate_lr(start, end):
                    values = self.data[start:end]
                    baseline = norm.logpdf(values, self.mean, self.sd).sum()
                    components = []
                    for args, lo, hi in ((inc, 0, 1), (dec, 1, np.inf)):
                        if args is None:
                            continue
                        shape, rate = args
                        prior = gamma_dist(shape, scale=1/rate)
                        mass = prior.cdf(1.0) if lo == 0 else prior.sf(1.0)

                        def integrand(precision):
                            log_lr = norm.logpdf(values, self.mean, self.sd / math.sqrt(precision)).sum() - baseline
                            return math.exp(log_lr) * prior.pdf(precision) / mass

                        components.append(quad(integrand, lo, hi, epsabs=1e-11)[0])
                    return sum(components) / len(components)

                self.assert_scores(result, candidate_lr, threshold)

    def test_fixed_variance_pair_against_density_products(self):
        threshold = 4.8
        ratios = 1.7, 0.6
        result = detect_variance_pair(self.data, mean=self.mean, sd=self.sd,
            increase_sd_ratio=ratios[0], decrease_sd_ratio=ratios[1], threshold=threshold)

        def candidate_lr(start, end):
            values = self.data[start:end]
            baseline = norm.pdf(values, self.mean, self.sd)
            return sum(np.prod(norm.pdf(values, self.mean, r*self.sd)/baseline) for r in ratios)/2

        self.assert_scores(result, candidate_lr, threshold)

    def test_empty_final_alarm_and_no_alarm_are_distinct(self):
        params = dict(mean=None, sd=1.0, gamma=0.0, tau=0.5)
        self.assertIsNone(detect_mean_prior([], threshold=1.0, **params).alarm)
        self.assertEqual(detect_mean_prior([0.0], threshold=1.0, **params).alarm, 1)
        self.assertIsNone(detect_mean_prior([0.0], threshold=1.01, **params).alarm)
        self.assertEqual(detect_mean_prior([0.0, 0.0], threshold=1.5, **params).alarm, 2)

    def test_rejects_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "observation 2"):
            detect_mean_prior([1.0, math.nan], mean=0.0, sd=1.0, gamma=0.0,
                tau=1.0, threshold=10.0)
        with self.assertRaisesRegex(ValueError, "Gamma prior mass"):
            detect_variance_gamma([0.0], mean=0.0, sd=1.0, threshold=10.0,
                decrease=(1.0, 1000.0))

    def test_invariant_variance_against_contrast_density_and_radial_integral(self):
        from scipy.stats import multivariate_normal
        from spc_detection.research import detect_variance_invariant

        precision_prior = ((0.4, math.log(0.3)), (1.8, math.log(0.7)))
        for mean, sd in ((None, self.sd), (self.mean, None), (None, None)):
            with self.subTest(mean=mean, sd=sd):
                threshold = 4.8
                result = detect_variance_invariant(self.data, mean=mean, sd=sd,
                    precision_prior=precision_prior, threshold=threshold)

                def candidate_lr(start, end):
                    if end == 1:
                        return 1.0
                    if sd is not None:
                        contrasts = helmert(end)
                        z = contrasts @ self.data[:end] / sd
                        unit = multivariate_normal.logpdf(z, cov=np.eye(end-1))
                    else:
                        projection = helmert(end) if mean is None else np.eye(end)
                        raw = self.data[:end] if mean is None else self.data[:end] - mean
                        z = projection @ raw
                        z /= np.linalg.norm(z)

                        def radial_mass(vars_):
                            density = multivariate_normal(cov=(projection * vars_) @ projection.T)
                            return quad(lambda r: r**(z.size-1) * density.pdf(r*z), 0, np.inf)[0]

                        unit = radial_mass(np.ones(end))
                    ratio = 0.0
                    for precision, weight in precision_prior:
                        variances = np.where(np.arange(end) >= start, 1 / precision, 1.0)
                        if sd is not None:
                            cov = (contrasts * variances) @ contrasts.T
                            lr = math.exp(multivariate_normal.logpdf(z, cov=cov) - unit)
                        else:
                            lr = radial_mass(variances) / unit
                        ratio += math.exp(weight)*lr
                    return ratio

                self.assert_scores(result, candidate_lr, threshold)

    def test_gamma_precision_grid_is_normalized_and_high_is_exclusive(self):
        from spc_detection.research import gamma_precision_grid
        pairs = gamma_precision_grid(shape=2.0, rate=3.0, low=0.1, high=0.4, step=0.1)
        points, log_weights = zip(*pairs)
        self.assertEqual(points, (0.1, 0.2, 0.3))
        expected = gamma_dist.pdf(points, 2.0, scale=1/3.0)
        np.testing.assert_allclose(np.exp(log_weights), expected / sum(expected))
        with self.assertRaisesRegex(ValueError, "10,000"):
            gamma_precision_grid(shape=1.0, rate=1.0, low=0.1, high=1.0, step=0.000001)

    def test_new_numbered_wrappers_accept_lists_and_keep_alarm_contract(self):
        from importlib import import_module

        trend = [(0, 1, 0.4, 0.7)]*4 + [(1, 0.5)]*2 + [(1, 0.4, 0.7)]*4
        variance = [(0, 1, 2), (0, 1, 2, 0.5), (0, 1, 2, 2), (0, 1, 2, 2),
                    (0, 1, 2, 2, 3, 3), (1, 2), (1, 2, 0.5), (1, 2, 2),
                    (1, 2, 2), (1, 2, 2, 3, 3), (0, 2), (0, 2, 0.5),
                    (0, 2, 2), (0, 2, 2), (0, 2, 2, 3, 3)]
        for folder, options in (("change_in_trend", trend), ("change_in_var", variance)):
            for number, args in enumerate(options, 1):
                name = f"prog{number:02}"
                with self.subTest(folder=folder, name=name):
                    run = getattr(import_module(f"{folder}.{name}"), name)
                    self.assertEqual(run(self.data.tolist(), *args, 1e30), (None, 0))
                    self.assertEqual(run(self.data[np.newaxis, :], *args, 1e-30), (1, 0))
        for number in range(11, 15):
            name = f"prog{number:02}"
            run = getattr(import_module(f"change_in_trend.{name}"), name)
            args = (1.0,) if number < 13 else (1.0, 0.6)
            self.assertEqual(run(self.data.tolist(), 1e30, *args), (None, 0))
            self.assertEqual(run(self.data[np.newaxis, :], 1e-30, *args), (1, 0))

    def test_truncated_normal_extreme_prior_does_not_create_false_alarms(self):
        params = dict(mean=0.0, sd=1.0, tau=1.0, prior="positive-truncated")
        result = detect_mean_prior([0.0], gamma=-1e8, threshold=1.1, **params)
        # At the baseline mean, each likelihood exp(-delta²/2) is at most 1.
        self.assertLessEqual(result.log_scores[0], 0.0)
        self.assertIsNone(result.alarm)
        # At x = -gamma the posterior is centered exactly at the truncation
        # boundary. The normal tail asymptotic has O(1/gamma²) relative error.
        result = detect_mean_prior([1e12], gamma=-1e12, threshold=math.exp(30), **params)
        expected = math.log(1e12) + 0.5 * math.log(math.pi) - math.log(2)
        self.assertAlmostEqual(result.log_scores[0], expected, places=12)
        self.assertIsNone(result.alarm)

    def test_concentrated_gamma_prior_does_not_create_false_alarm(self):
        result = detect_variance_gamma([0.0], mean=0.0, sd=1.0, threshold=0.8,
            increase=(1e15, 2e15))
        # At x=0 each LR is sqrt(precision). This prior is concentrated at 0.5,
        # and conditioning below 1 can only decrease its expectation.
        self.assertAlmostEqual(result.log_scores[0], math.log(0.5)/2, places=12)
        self.assertIsNone(result.alarm)
        with self.assertRaisesRegex(ValueError, "posterior increment"):
            detect_variance_gamma([0.0], mean=0.0, sd=1.0, threshold=0.8,
                increase=(1e20, 2e20))

    def test_location_scale_mean_against_direct_radial_gaussian_density(self):
        from scipy.stats import multivariate_normal
        from spc_detection.research import detect_mean_location_scale

        gamma, threshold = 1.3, 5.0
        for tau in (None, 0.7):
            for symmetric in (False, True):
                with self.subTest(tau=tau, symmetric=symmetric):
                    result = detect_mean_location_scale(3.0*self.data + 11.0, gamma=gamma,
                        tau=tau, threshold=threshold, symmetric=symmetric)

                    def candidate_lr(start, end):
                        if end == 1:
                            return 1.0
                        contrast = helmert(end)
                        u = contrast @ self.data[:end]
                        u /= np.linalg.norm(u)
                        step = contrast @ (np.arange(end) >= start)
                        covariance = np.eye(end-1)
                        if tau is not None:
                            covariance = covariance + tau*tau*np.outer(step, step)

                        def mass(location, cov):
                            density = multivariate_normal(mean=location, cov=cov)
                            return quad(lambda r: r**(end-2)*density.pdf(r*u), 0, np.inf)[0]

                        baseline = mass(np.zeros(end-1), np.eye(end-1))
                        plus = mass(gamma*step, covariance)/baseline
                        if not symmetric:
                            return plus
                        return (plus + mass(-gamma*step, covariance)/baseline)/2

                    self.assert_scores(result, candidate_lr, threshold)

    def test_location_scale_startup_cases(self):
        from spc_detection.research import detect_mean_location_scale, detect_variance_invariant

        params = dict(mean=None, sd=None, precision_prior=((0.4, 0.0),), threshold=2.0)
        self.assertEqual(detect_variance_invariant([3.0, 4.0], **params).alarm, 2)
        for detect in (lambda: detect_variance_invariant([3.0, 3.0], **params),
                       lambda: detect_mean_location_scale([3.0, 3.0], gamma=1.0, threshold=2.0)):
            with self.assertRaisesRegex(ValueError, "first two observations must differ"):
                detect()
        with self.assertRaisesRegex(ValueError, r"\|gamma\| <= 32"):
            detect_mean_location_scale([1.0, 2.0], gamma=100.0, threshold=2.0)

    def test_known_mean_gamma_variance_rejects_none(self):
        with self.assertRaisesRegex(ValueError, "mean must be known"):
            detect_variance_gamma([10.0, 10.0], mean=None, sd=1.0, threshold=1.1,
                increase=(2.0, 2.0))

    def test_invariant_variance_rejects_unresolved_extreme_energy(self):
        from spc_detection.research import detect_variance_invariant

        data = [0.0, 1e-162, 1.0]
        with self.assertRaisesRegex(ValueError, "precision ratios"):
            detect_variance_invariant(data, mean=None, sd=None,
                precision_prior=[(5e-324, 0.0)], threshold=math.exp(372))
        with self.assertRaisesRegex(ValueError, "too small to square"):
            detect_variance_invariant(data, mean=None, sd=None,
                precision_prior=[(0.5, 0.0)], threshold=math.exp(372))
        with self.assertRaisesRegex(ValueError, "too small to square"):
            detect_variance_invariant([1e-162, 1.0], mean=0.0, sd=None,
                precision_prior=[(0.5, 0.0)], threshold=2.0)

    def test_invariant_variance_rejects_precision_and_centering_loss_independently(self):
        from spc_detection.research import detect_variance_invariant

        data = [1e20, 0.0, 1.0]
        with self.assertRaisesRegex(ValueError, "precision ratios"):
            detect_variance_invariant(data, mean=None, sd=None,
                precision_prior=[(1e100, 0.0)], threshold=10.0)
        with self.assertRaisesRegex(ValueError, "erased a nonzero contrast"):
            detect_variance_invariant(data, mean=None, sd=None,
                precision_prior=[(2.0, 0.0)], threshold=10.0)

    def test_variance18_legacy_keyword_names(self):
        from change_in_var.prog18 import prog18

        result = prog18(self.data, alpha1=2.0, beta1=2.0, cutoff=20.0)
        self.assertEqual(result, prog18(self.data, 2.0, 2.0, 20.0))

    def test_concentrated_discrete_gamma_weights_and_legacy_mixture(self):
        from decimal import Decimal, localcontext
        from change_in_var.prog10 import prog10
        from spc_detection._legacy_inputs import equal_grid_mixture
        from spc_detection.research import gamma_precision_grid

        up = gamma_precision_grid(shape=1.0, rate=1.0, low=0.5, high=0.55, step=0.1)
        for shape in (1e14, 1e15, 1e16, 1e17, 1e18):
            rate = shape/2
            with self.subTest(shape=shape):
                down = gamma_precision_grid(shape=shape, rate=rate,
                    low=2.0, high=2.000000003, step=1e-9)
                with localcontext() as context:
                    context.prec = 90
                    logs = [(Decimal(shape) - 1)*Decimal(p).ln() - Decimal(rate)*Decimal(p)
                            for p, _ in down]
                    scaled = [(log_weight-max(logs)).exp() for log_weight in logs]
                    expected = [float(w/sum(scaled)) for w in scaled]
                np.testing.assert_allclose([math.exp(w) for _, w in down], expected, rtol=1e-14)
                mixed = equal_grid_mixture(up, down)
                self.assertAlmostEqual(sum(math.exp(w) for p, w in mixed if p > 1.0), 0.5)
                self.assertAlmostEqual(sum(math.exp(w) for p, w in mixed if p < 1.0), 0.5)
        # On an all-zero constant prefix, the direct contrast-normal density
        # depends only on its determinant. It is monotone in precision here,
        # so even the largest eligible point cannot push the mixture over 5.
        def score(n, precision):
            return sum(precision**((n-start)/2)*math.sqrt(n/(start+(n-start)*precision))
                       for start in range(n))
        upper_bound = max((score(n, 0.5)+score(n, 2.000000003))/2 for n in range(1, 5))
        self.assertLess(upper_bound, 5.0)
        alarms = prog10([0.0]*4, 1.0, 1.0, 1.0, 1e16, 5e15, 5.0, 0.5, 0.55, 0.1,
            decrease_low=2.0, decrease_high=2.000000003, decrease_step=1e-9)
        self.assertEqual(alarms, (None, 0))
        with self.assertRaisesRegex(ValueError, "shape and rate"):
            gamma_precision_grid(shape=1e19, rate=1e18, low=2.0, high=3.0, step=0.1)
