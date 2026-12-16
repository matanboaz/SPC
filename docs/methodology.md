# How the SPC methods relate to Yakir (1998)

**Verified for the stated models:** the likelihood formulas below agree with the cited paper where it specifies the model, and with direct density calculations for the repository's extensions. The full procedure here is not a reproduction of the paper's learning-sample design or results.

**Reference:** Benjamin Yakir, [*On the Average Run Length to False Alarm in Surveillance Problems Which Possess an Invariance Structure*](https://projecteuclid.org/journalArticle/Download?isResultClick=False&urlId=10.1214%2Faos%2F1024691095), *Annals of Statistics* 26(3), 1198–1214, 1998. Page numbers below are the printed journal pages.

## The rule common to every method

Section 2, p. 1201, defines the Shiryaev-Roberts score as the sum of the likelihood ratios for every eligible candidate change position, with an alarm at the first score **at or above** the threshold. The code computes that rule in log space, starting with a zero score before observation one. For a mixture, it draws one alternative per candidate change position, not a new alternative at each observation; it integrates the likelihood for the whole changed segment before summing candidate scores.

## Traceability by model family

| Original entries | Connection to Yakir | Check independent of the implementation |
| --- | --- | --- |
| Mean `01–04` | Example 1, pp. 1210–1211, gives the fixed-shift likelihood for a known baseline. The original repo's normal and positive-truncated priors and equal reflection mixtures are extensions. | Direct Gaussian density ratios integrated over the prior. |
| Mean `05–06` | Section 3, p. 1207, refers to Pollak and Siegmund (1991) for unknown mean with known SD. The implementation projects onto location contrasts; `06` mixes the two directions. | Direct Gaussian density in contrast coordinates. |
| Mean `07–10` | Prior-mixture extensions of the location-contrast model, not variants derived in Yakir. | Direct contrast-density ratios integrated over each prior. |
| Mean `11–12` | Example 1 and Appendix, pp. 1210–1213, including equation (5) and its integrated form. The centered chi-radius likelihood for a fixed standardized increase matches that formula. A decrease uses the reflected direction; `12` mixes both directions. | Direct integration of the multivariate Gaussian density along the observed contrast direction. |
| Mean `13–14` | Normal-prior extension of Example 1. Integrating out the standardized shift gives a rank-one covariance update in contrast coordinates. `14` mixes the two reflected prior components. | Direct Gaussian directional density with that covariance and the appropriate mean. |
| Variance `01–02` | Example 2, p. 1208, gives the fixed increase likelihood for a known baseline. The same Gaussian density ratio handles a decrease. `02` mixes two fixed alternatives. | Direct products of Gaussian density ratios. |
| Variance `03–05` | Extensions of the known-baseline variance model with Gamma priors on inverse variance ratio, conditioned below or above one. They are not derived in Yakir. | Quadrature of the Gaussian ratio over the conditioned Gamma density. |
| Variance `06–10` | Section 3, p. 1207, refers to Gordon and Pollak (1997) for unknown mean with known SD. The repository uses Gaussian location contrasts; its mixtures and discrete Gamma grids are extensions. | Direct multivariate Gaussian contrast densities and explicit weighted sums. |
| Variance `11–15` | Direction of the centered observations for a known mean and unknown SD. This particular scale-only family and its discrete priors are not worked out in Yakir. | Direct integration of Gaussian densities along the observation direction. |
| Variance `16–20` | Example 2, p. 1208, gives the raw-data weighted contrast-energy likelihood for a fixed variance increase with both baseline parameters unknown. Decreases use the same density algebra and are tested separately; `17–20` add mixtures or discrete priors. | Direct Gaussian angular densities with covariance projected into location contrasts. |

For spot checks, let `n` be the number of observations used by a candidate test and `s` the length of its changed suffix. For the location-scale mean model, write `h` for the change step projected onto centered contrasts and `u` for the observed unit contrast direction. With `a = u·h`, `b = h·h` and standardized shift `d`, the candidate likelihood is `exp(-d²*b/2) * E[exp(d*a*R)]` where `R` has a chi distribution with `n-1` degrees of freedom. For the location-scale variance model, set `p` to the inverse variance ratio, weight the changed suffix by `p` and the earlier observations by `1`, and write `W` for total weight. If `Qw` and `Q1` are the weighted and unweighted residual sums of squares around their respective weighted and unweighted means, the candidate log likelihood is `(s*log(p) + log(n/W) + (n-1)*log(Q1/Qw))/2`. In the paper, `n` in these descriptions includes both the learning sample and the observations monitored so far.

## Where the procedures differ

- **Learning sample and candidate set.** Yakir §2 equations (1)–(2) and §3 assume at least two separately identified, known pre-change learning observations. They contribute to the normalization but are never eligible change positions. The repository has one observation stream, no separate learning input, and considers all start positions in each prefix. As a result, even equal per-candidate likelihood formulas need not give the same sequence of scores or the same first alarm.
- **Startup.** For both-unknown models the first observation gives neutral likelihood. At observation two there is only a contrast sign: variance likelihoods remain neutral, but the later mean-shift candidate can favor one sign. An initial tie has no direction and raises an error. A whole-prefix change is unidentifiable in these location-scale models and contributes likelihood one.
- **Numerical domain.** The core and research scans use floating-point scores. The research scans reject out-of-range inputs instead of inferring scores from lost contrasts; see [the method guide](legacy.md#mathematical-checks-and-limits) for the precision, contrast and integral limits. The reference checks test formulas, not arbitrary-precision behavior.
- **Performance.** This comparison does not reproduce the paper's asymptotic average run length, calibrate any alarm threshold, or establish detection power or suitability for production. The repository [benchmark](benchmark.md) reports a finite-horizon experiment on synthetic data for the two fixed core detectors only.
