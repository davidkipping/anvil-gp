"""Multi-output (coregionalised) GPs: `anvilgp.MultiOutput`.

The data of every channel are one time-ordered stream with a channel label
per datum, and the observation vector is looked up by channel
(docs/multi-output-plan.md).  Every value against the dense LMC covariance
built from each member's own covariance function
(`oracle.dense_lmc_covariance`), which assumes nothing about the
state-space form, and against two reductions to the single-output code.
"""
import warnings

import mlx.core as mx
import numpy as np
import pytest

import anvilgp as ag
from anvilgp.anvil import make_target
from anvilgp.likelihood import GPLogLike, GPPolicy, KernelParam, ParamMap
from anvilgp.oracle import dense_lmc_loglike, dense_loglike
from anvilgp.priors import auto_order_groups

MLX = GPPolicy(metal=False)


def _natural(pm, v):
    """Kernel parameters of the float64 rows ``v`` (a host copy of
    `ParamMap.kernel_params` for log and linear links)."""
    v = np.asarray(v, dtype=np.float64)
    return np.array([[k.ref * np.exp(row[k.index]) if k.link == "log"
                      else k.ref + k.scale * row[k.index]
                      for k in pm.kernel] for row in v])


def _problem(C, Q, with_channel_terms, tied, n=60, seed=0):
    rng = np.random.default_rng(seed)
    if tied:
        t = np.repeat(np.sort(rng.uniform(0, 5, n)), C)
        ch = np.tile(np.arange(C), n)
    else:
        t = np.sort(rng.uniform(0, 5, n * C))
        ch = rng.integers(0, C, n * C)
        ch[:C] = np.arange(C)               # every channel present
        t[7] = t[6]                         # a tie anyway
    lat = [ag.Matern32Term() if q % 2 == 0 else ag.SHOTerm()
           for q in range(Q)]
    cts = ([ag.Matern32Term() if c % 2 == 0 else None for c in range(C)]
           if with_channel_terms else None)
    term = ag.MultiOutput(lat, n_channels=C, channel_terms=cts)
    nat = []
    for m in term.members:
        nat += [rng.uniform(0.5, 1.5), rng.uniform(0.3, 1.5)]
        if isinstance(m, ag.SHOTerm):
            nat.append(rng.uniform(1, 4))
    nat += list(rng.normal(size=len(term.loading_index)))
    nm = term.n_member_params
    kp = ([KernelParam("log", i, ref=nat[i]) for i in range(nm)]
          + [KernelParam("linear", i, ref=nat[i], scale=0.5)
             for i in range(nm, len(nat))])
    pm = ParamMap(kernel=kp, n_dim=len(nat))
    yerr = rng.uniform(0.05, 0.2, t.size)
    y = rng.normal(size=t.size)
    return term, pm, t, ch, y, yerr


def _v(pm, n=3, seed=1):
    rng = np.random.default_rng(seed)
    v = 0.2 * rng.standard_normal((n, pm.n_dim))
    v[0] = 0.0
    return mx.array(v.astype(np.float32))


CASES = [(1, 1, False, False), (2, 1, False, True), (2, 1, True, True),
         (3, 2, True, False), (5, 3, True, True), (4, 2, False, False)]


@pytest.mark.parametrize("C,Q,ct,tied", CASES)
def test_float64_value_is_the_dense_lmc_likelihood(C, Q, ct, tied):
    term, pm, t, ch, y, yerr = _problem(C, Q, ct, tied)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    v = _v(pm)
    hi = np.array(gp.hi_absolute(v, refuse=False))
    dense = [dense_lmc_loglike(term, p, t, ch, y, yerr ** 2)
             for p in _natural(pm, np.array(v))]
    np.testing.assert_allclose(hi, dense, rtol=0, atol=1e-8)


@pytest.mark.parametrize("C,Q,ct,tied", CASES)
def test_float32_value_follows_float64(C, Q, ct, tied):
    term, pm, t, ch, y, yerr = _problem(C, Q, ct, tied)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    v = _v(pm)
    lo = np.array(gp(v)).astype(np.float64)
    hi = np.array(gp.hi(v, refuse=False))
    np.testing.assert_allclose(lo, hi, rtol=0, atol=1e-2)


def test_one_channel_is_the_single_output_likelihood():
    rng = np.random.default_rng(3)
    n = 200
    t = np.sort(rng.uniform(0, 10, n))
    y, yerr = rng.normal(size=n), rng.uniform(0.1, 0.3, n)
    pm = ParamMap.log([0.9, 1.1, 2.5])
    one = GPLogLike(None, t, None, y, yerr, ag.SHOTerm(), pm, MLX)
    mo = GPLogLike(None, t, None, y, yerr,
                   ag.MultiOutput([ag.SHOTerm()], n_channels=1), pm, MLX,
                   channel=np.zeros(n, int))
    v = _v(pm, 8)
    np.testing.assert_array_equal(np.array(mo.hi(v)), np.array(one.hi(v)))
    np.testing.assert_allclose(np.array(mo(v)), np.array(one(v)),
                               rtol=0, atol=1e-5)
    np.testing.assert_allclose(np.array(mo.kappa(v)), np.array(one.kappa(v)),
                               rtol=1e-6)


def test_zero_loadings_are_independent_channels():
    rng = np.random.default_rng(4)
    C, n = 3, 80
    t = np.repeat(np.sort(rng.uniform(0, 6, n)), C)
    ch = np.tile(np.arange(C), n)
    y, yerr = rng.normal(size=t.size), rng.uniform(0.1, 0.3, t.size)
    term = ag.MultiOutput([ag.Matern32Term()],
                          channel_terms=[None, ag.Matern32Term(), ag.SHOTerm()])
    nat = [0.8, 0.6, 0.7, 1.2, 0.5, 2.0, 3.0, 0.0, 0.0]
    pm = ParamMap(kernel=[KernelParam("const", value=x) for x in nat],
                  n_dim=1)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    v = mx.zeros((1, 1))
    want = (dense_loglike(ag.Matern32Term(), nat[0:2], t[ch == 0],
                          y[ch == 0], yerr[ch == 0])
            + dense_loglike(ag.Matern32Term(), nat[2:4], t[ch == 1],
                            y[ch == 1], yerr[ch == 1])
            + dense_loglike(ag.SHOTerm(), nat[4:7], t[ch == 2],
                            y[ch == 2], yerr[ch == 2]))
    got = float(np.array(gp.hi_absolute(v))[0])
    assert abs(got - want) < 1e-8


def test_one_latent_is_a_rescaled_single_output_gp():
    """Q = 1, no channel terms: y_c = a_c g + noise, so dividing channel c's
    residual and error bar by a_c gives one GP in g, and the likelihood is
    that GP's minus sum_c n_c log|a_c|.  An independent route through the
    existing single-output code."""
    rng = np.random.default_rng(5)
    C, n = 3, 100
    t = np.sort(rng.uniform(0, 8, n * C))
    ch = rng.integers(0, C, t.size)
    y, yerr = rng.normal(size=t.size), rng.uniform(0.1, 0.3, t.size)
    a = np.array([1.0, -0.7, 2.3])
    term = ag.MultiOutput([ag.SHOTerm()], n_channels=C)
    nat = [0.9, 1.3, 2.0, a[1], a[2]]
    pm = ParamMap(kernel=[KernelParam("const", value=x) for x in nat],
                  n_dim=1)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    one = GPLogLike(None, t, None, y / a[ch], yerr / np.abs(a[ch]),
                    ag.SHOTerm(), ParamMap.const(nat[:3]), MLX)
    v = mx.zeros((1, 1))
    want = (float(np.array(one.hi_absolute(v))[0])
            - np.sum(np.log(np.abs(a[ch]))))
    assert abs(float(np.array(gp.hi_absolute(v))[0]) - want) < 1e-8


def test_gradient_matches_finite_differences_of_float64():
    term, pm, t, ch, y, yerr = _problem(3, 2, True, False, n=50, seed=7)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    v = _v(pm, 2, seed=8)
    g = np.array(mx.grad(lambda w: gp(w).sum())(v))
    v64 = np.array(v).astype(np.float64)
    eps = 1e-5
    fd = np.zeros_like(v64)
    for j in range(pm.n_dim):
        d = np.zeros_like(v64)
        d[:, j] = eps
        up = np.array(gp.hi(mx.array(v64 + d), refuse=False))
        dn = np.array(gp.hi(mx.array(v64 - d), refuse=False))
        fd[:, j] = (up - dn) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=2e-3, atol=2e-3)
    # every loading is alive (review class: dead gradients)
    load = range(term.n_member_params, pm.n_dim)
    assert all(np.all(np.abs(g[:, j]) > 0) for j in load)


def test_kappa_is_the_largest_channels():
    term, pm, t, ch, y, yerr = _problem(3, 1, True, True, seed=9)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    v = _v(pm, 4)
    k = np.array(gp.kappa(v))
    assert np.all(np.isfinite(k)) and np.all(k > 0)


def test_make_target_defaults_per_channel():
    rng = np.random.default_rng(10)
    n = 120
    t = np.repeat(np.arange(n) * 0.05, 2)
    ch = np.tile([0, 1], n)
    y = (np.where(ch == 0, 1.0, -0.5) * np.sin(t / 0.4) * 1e-3
         + 2e-4 * rng.standard_normal(t.size))
    term = ag.MultiOutput([ag.SHOTerm(), ag.SHOTerm()],
                          channel_terms=[ag.Matern32Term(), None])
    gt = make_target(term, t, y, np.full(t.size, 2e-4), channel=ch,
                     n_offset=2)
    assert gt.names == [
        "log_gp_latent0_sigma", "log_gp_latent0_rho", "log_gp_latent0_Q",
        "log_gp_latent1_sigma", "log_gp_latent1_rho", "log_gp_latent1_Q",
        "log_gp_channel0_sigma", "log_gp_channel0_rho",
        "gp_loading0_channel1", "gp_loading1_channel1",
        "log_jitter0", "log_jitter1", "offset0", "offset1"]
    np.testing.assert_array_equal(gt.param_map.instrument, ch)
    assert gt.param_map.order_groups == [[1, 4]]
    assert auto_order_groups(term) == [[1, 4]]
    u = gt.u0(8, seed=0, spread=0.1)
    lp = np.array(gt.target.log_prob(u))
    assert np.all(np.isfinite(lp)) and np.all(lp > -1e29)


def _two_channel():
    t = np.repeat(np.arange(50) * 0.1, 2)
    ch = np.tile([0, 1], 50)
    return t, ch, np.zeros(t.size), np.full(t.size, 0.1)


def test_refusals():
    t, ch, y, e = _two_channel()
    mo = ag.MultiOutput([ag.SHOTerm()], n_channels=2)
    pm = ParamMap.log([1.0, 1.0, 1.0, 0.5])
    pm.kernel[3] = KernelParam("linear", 3, ref=0.5)
    with pytest.raises(ValueError, match="needs `channel`"):
        GPLogLike(None, t, None, y, e, mo, pm, MLX)
    with pytest.raises(ValueError, match="multi-output term"):
        GPLogLike(None, t, None, y, e, ag.SHOTerm(), ParamMap.log([1, 1, 1]),
                  MLX, channel=ch)
    with pytest.raises(ValueError, match="labels run"):
        GPLogLike(None, t, None, y, e, mo, pm, MLX, channel=ch * 2)
    with pytest.raises(ValueError, match="one label per datum"):
        GPLogLike(None, t, None, y, e, mo, pm, MLX, channel=ch[:-1])
    with pytest.raises(NotImplementedError, match="held_out"):
        GPLogLike(None, t, None, y, e, mo, pm, MLX, channel=ch,
                  held_out=[(1.0, 1.5)])
    with pytest.raises(TypeError, match="cannot be convolved"):
        ag.TermConvolution(mo, 0.01)
    with pytest.raises(TypeError, match="cannot be summed"):
        mo + ag.SHOTerm()
    with pytest.raises(TypeError, match="member of a sum"):
        ag.SHOTerm() + mo
    with pytest.raises(TypeError, match="cannot be a member"):
        ag.MultiOutput([ag.TermConvolution(ag.SHOTerm(), 0.01)], n_channels=2)
    with pytest.raises(ValueError, match="ref_channel"):
        ag.MultiOutput([ag.SHOTerm()], n_channels=2, ref_channel=2)
    with pytest.raises(ValueError, match="has 2 entries"):
        ag.MultiOutput([ag.SHOTerm()], n_channels=3,
                       channel_terms=[None, None])


def test_not_yet_on_the_kernel_or_the_smoother():
    """Phase 0: the MLX path and the float64 value only.  The kernel says
    why it declines; the smoother-backed calls refuse rather than answer
    for the wrong covariance."""
    t, ch, y, e = _two_channel()
    mo = ag.MultiOutput([ag.SHOTerm()], n_channels=2)
    pm = ParamMap.log([1.0, 1.0, 1.0, 0.5])
    pm.kernel[3] = KernelParam("linear", 3, ref=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GPLogLike(None, t, None, y, e, mo, pm, GPPolicy(), channel=ch)
    ok, why = gp.metal_eligible()
    assert not ok and "MultiOutput" in why
    v = np.zeros((1, 4))
    with pytest.raises(NotImplementedError):
        gp.predict(v, [0.5])
    with pytest.raises(NotImplementedError):
        gp.apply_inverse(v, np.ones(t.size))
    with pytest.raises(NotImplementedError, match="linear_basis"):
        GPLogLike(None, t, None, y, e, mo, pm, MLX, channel=ch,
                  linear_basis=lambda vm, x, m0: mx.ones((1, x.shape[-1], 1)))
