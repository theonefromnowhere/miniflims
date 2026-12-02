"""Non-local bias terms (miniflims.nonlocal_bias): the scale-dependent PNG bias."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from miniflims.config import load_config, update
from miniflims.data import make_mock
from miniflims.model import FieldModel

jax.config.update("jax_enable_x64", True)


def cfg_for(terms=("png",), template="local", bias="stdp", **over):
    base = {
        "grid": {"n_grid": 8, "box_size": 500.0},
        "galaxies": {"nbar": {"init": 5.0}, "bias": {"model": bias, "non_local": {"terms": list(terms)}}},
        "png": {"enabled": True, "template": template, "n_t": 16, "local_exact": template == "local"},
        "output": {"log_every": 0},
    }
    return update(update(load_config(), base), over) if over else update(load_config(), base)


def build(cfg):
    data = make_mock(cfg)
    return FieldModel(cfg, data.response, data.counts), data


def white(n=8, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((n,) * 3))


def test_layout_and_local_potential_is_phi_g():
    model, _ = build(cfg_for())
    assert model.param_names == ["nbar", "gamma_t", "gamma_s", "alpha", "beta", "beta_0", "b_phi"]
    nl = model.nonlocal_bias
    assert nl.alpha == 0.0  # local template: Delta b ∝ 1/M(k), no extra k^alpha
    x = white()
    phi = jnp.fft.irfftn(jnp.fft.rfftn(x) * model.amplitude * model.png.inv_M, s=x.shape)
    np.testing.assert_allclose(model.bias_potential(x), phi, atol=1e-12 * float(jnp.abs(phi).max()))


def test_only_the_product_b_phi_f_nl_enters_the_bias():
    model, _ = build(cfg_for())
    x = white(seed=1)
    rho = model.final_density(x, jnp.asarray([80.0]))
    psi = model.bias_potential(x)
    theta = np.asarray(model.default_nuisance())[0]
    i = model.param_names.index("b_phi")

    def lam(b_phi, f_nl):
        t = theta.copy()
        t[i] = b_phi
        ops = model.bias_operators(rho, psi, jnp.asarray([f_nl]))
        return np.asarray(model.expected_counts(jnp.asarray(t), rho, model.response[0], ops))

    np.testing.assert_allclose(lam(2.0, 80.0), lam(4.0, 40.0), rtol=1e-12)
    np.testing.assert_allclose(lam(37.0, 0.0), lam(0.0, 80.0), rtol=1e-12)  # no f_NL -> no effect
    assert not np.allclose(lam(2.0, 80.0), lam(0.0, 80.0))
    # form exp: lambda ∝ B(rho) exp(b_phi f_NL psi) before the ergodic normalisation
    r = lam(2.0, 80.0) / lam(0.0, 80.0)
    e = np.exp(2.0 * 80.0 * np.asarray(psi))
    np.testing.assert_allclose(r / r.mean(), e / e.mean(), rtol=1e-6)


def test_scale_dependent_bias_follows_inverse_poisson_kernel():
    # to first order delta_g picks up b_phi f_NL Phi_G = b_phi f_NL delta_G / M(k): the
    # extra galaxy power relative to the local-only model grows ~ 1/M(k) ∝ 1/k^2 on large scales
    model, _ = build(cfg_for(grid={"n_grid": 16, "box_size": 4000.0}))
    m = np.asarray(model.png.inv_M)
    k = np.asarray(model.grid.kmag())
    lo, hi = (k > 0) & (k < 0.004), (k > 0.008) & (k < 0.012)
    assert m[lo].mean() / m[hi].mean() == pytest.approx((k[hi].mean() / k[lo].mean()) ** 2, rel=0.35)


def test_posterior_gradients_with_the_png_term():
    model, data = build(cfg_for())
    x = jnp.asarray(data.truth["white_noise"])
    theta = jnp.asarray(data.truth["nuisance"]).at[:, model.param_names.index("b_phi")].set(3.0)
    png = jnp.asarray([150.0])
    hyper = {"likelihood_temperature": 1.0, "lambda_ps": 50.0}
    f = lambda v: model.log_posterior(v, theta, hyper, png)  # noqa: E731
    assert np.isfinite(float(f(x)))
    v = jnp.asarray(np.random.default_rng(3).standard_normal(x.shape))
    eps = 1e-5
    fd = (f(x + eps * v) - f(x - eps * v)) / (2 * eps)
    assert float(jnp.sum(jax.grad(f)(x) * v)) == pytest.approx(float(fd), rel=1e-5)
    g = lambda t: model.log_posterior(x, t, hyper, png)  # noqa: E731
    u = jnp.asarray(np.random.default_rng(4).standard_normal(theta.shape)) * 0.01
    fd = (g(theta + eps * u) - g(theta - eps * u)) / (2 * eps)
    assert float(jnp.sum(jax.grad(g)(theta) * u)) == pytest.approx(float(fd), rel=1e-4)


def test_png_term_needs_png_enabled():
    with pytest.raises(ValueError, match="png.enabled"):
        FieldModel(update(cfg_for(), {"png": {"enabled": False}}), np.ones((1, 8, 8, 8)))
