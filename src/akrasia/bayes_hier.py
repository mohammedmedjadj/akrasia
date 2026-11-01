"""Parametric hierarchical Bayesian model (NumPyro) on the grid likelihoods (CLAUDE.md §10).

For one module and one model, each student's parameters θ_i lie on the parameter grid. The module
population is a multivariate normal on the transformed parameter axes (discount on its sampling
scale, log f, δ for β-δ agents, log λ), discretised on the grid:

    w_j(μ, Σ) ∝ N(z_j | μ, Σ),        log p(data_i | μ, Σ) = log Σ_j w_j exp(LL_ij),

with weakly informative hyper-priors (μ ~ N(0, 1.5²) and scales ~ HalfNormal(1) on standardised
axes, LKJ(2) correlations). The cached full-data log-likelihood matrices LL (from the v2 fit) make
each density evaluation a log-sum-exp over the grid; NUTS samples (μ, Σ). Students are subsampled
(``n_units``) and the grid is restricted to points that come within ``tol`` nats of some student's
best fit, to keep CPU time reasonable (DECISIONS.md D-042).
"""
from __future__ import annotations

import numpy as np

from akrasia.policy_tables import PARAMS, grid, param_name
from akrasia.recovery import transform


def design(model: str, cfg: dict) -> tuple[np.ndarray, list[str], dict]:
    """Transformed, standardised coordinates Z [K, d] of the grid (free axes only)."""
    gr = grid(model, cfg)
    cols, names = [], []
    for key in PARAMS:
        ax = gr[key]
        if np.ptp(ax) == 0:
            continue
        if key == "f":
            z = np.log(ax + 1e-3)
        elif key == "lam":
            z = np.log(ax)
        else:
            z = transform(ax, cfg["grid"][param_name(model, key)]["kind"])
        cols.append(z)
        names.append(param_name(model, key))
    Z = np.column_stack(cols)
    mu, sd = Z.mean(0), Z.std(0)
    return (Z - mu) / sd, names, {"center": mu, "scale": sd, "grid": gr}


def restrict(ll: np.ndarray, tol: float = 15.0) -> np.ndarray:
    """Grid points that come within ``tol`` nats of at least one student's best fit."""
    gap = ll - ll.max(1, keepdims=True)
    return np.flatnonzero((gap > -tol).any(0))


def run_nuts(ll: np.ndarray, Z: np.ndarray, n_warmup: int = 400, n_samples: int = 400, seed: int = 0):
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from jax.scipy.special import logsumexp
    from numpyro.infer import MCMC, NUTS

    d = Z.shape[1]
    LL = jnp.asarray(ll, dtype=jnp.float32)
    ZZ = jnp.asarray(Z, dtype=jnp.float32)

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.5).expand([d]).to_event(1))
        sigma = numpyro.sample("sigma", dist.HalfNormal(1.0).expand([d]).to_event(1))
        lc = numpyro.sample("L_corr", dist.LKJCholesky(d, 2.0))
        logw = dist.MultivariateNormal(mu, scale_tril=sigma[:, None] * lc).log_prob(ZZ)
        logw = logw - logsumexp(logw)
        numpyro.factor("loglik", logsumexp(LL + logw[None, :], axis=1).sum())

    mcmc = MCMC(NUTS(model, target_accept_prob=0.85), num_warmup=n_warmup, num_samples=n_samples,
                num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed))
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    extra = mcmc.get_extra_fields()
    div = int(np.asarray(extra["diverging"]).sum()) if "diverging" in extra else None
    return samples, div


def grid_weights(samples: dict, Z: np.ndarray) -> np.ndarray:
    """Posterior draws of the population weights on the (restricted) grid: [S, K]."""
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    out = []
    for mu, sg, lc in zip(samples["mu"], samples["sigma"], samples["L_corr"]):
        L = sg[:, None] * lc
        lw = multivariate_normal(mean=mu, cov=L @ L.T, allow_singular=True).logpdf(Z)
        out.append(np.exp(lw - logsumexp(lw)))
    return np.array(out)


def ess(x: np.ndarray) -> float:
    """Effective sample size of one chain (initial positive sequence of autocorrelations)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] if ac[0] > 0 else 1.0
    s = 0.0
    for k in range(1, n - 1, 2):
        pair = ac[k] + ac[k + 1]
        if pair < 0:
            break
        s += pair
    return float(n / (1 + 2 * s))
