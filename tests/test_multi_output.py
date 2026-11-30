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


# ---------------------------------------------------------------- phase 1
from anvilgp.oracle import dense_lmc_covariance, dense_lmc_gp, dense_lmc_predict


def _gp_mo(C=3, Q=2, ct=True, tied=False, seed=11, n=50, **kw):
    term, pm, t, ch, y, yerr = _problem(C, Q, ct, tied, n=n, seed=seed)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch, **kw)
    return gp, term, pm, t, ch, y, yerr


@pytest.mark.parametrize("tied", [False, True])
def test_predict_own_and_cross_channel_is_the_dense_conditional(tied):
    gp, term, pm, t, ch, y, yerr = _gp_mo(tied=tied)
    v = np.array(_v(pm, 2), dtype=np.float64)
    rng = np.random.default_rng(12)
    tp = np.concatenate([rng.uniform(-0.5, 5.5, 25), t[:3]])  # incl. data times
    cp = rng.integers(0, term.n_channels, tp.size)
    mean, var = gp.predict(v, tp, channel=cp)
    for i, p in enumerate(_natural(pm, v)):
        mu, va = dense_lmc_predict(term, p, t, ch, y, yerr ** 2, tp, cp)
        np.testing.assert_allclose(mean[i], mu, rtol=0, atol=1e-9)
        np.testing.assert_allclose(var[i], va, rtol=0, atol=1e-9)
    # one label for every point
    m1, _ = gp.predict(v, tp, channel=1)
    mu1, _ = dense_lmc_predict(term, _natural(pm, v)[0], t, ch, y, yerr ** 2,
                               tp, 1)
    np.testing.assert_allclose(m1[0], mu1, rtol=0, atol=1e-9)


def test_predicted_components_are_the_dense_ones_and_sum_to_the_channel():
    gp, term, pm, t, ch, y, yerr = _gp_mo(C=3, Q=2, ct=True)
    v = np.array(_v(pm, 1), dtype=np.float64)
    p = _natural(pm, v)[0]
    tp = np.linspace(0, 5, 31)
    c = 2                                       # has a channel term
    full, _ = gp.predict(v, tp, channel=c)
    parts = [gp.predict(v, tp, channel=c, component=q)
             for q in range(len(term.latent))]
    own, _ = gp.predict(v, tp, channel=c, component="channel")
    np.testing.assert_allclose(sum(m for m, _ in parts) + own, full,
                               rtol=0, atol=1e-10)
    # latent 0's contribution a_c0 g_0, densely: its cross-covariance with
    # the data is a_c0 a_{c(j)0} k_0
    K = dense_lmc_covariance(term, p, t, ch, yerr ** 2)
    with mx.stream(mx.cpu):
        a = np.array(term.loadings(mx.array(p[None], dtype=mx.float64)))[0]
    k0 = term.latent[0].value_np(p[:2], np.abs(tp[:, None] - t[None, :]))
    ks = a[c, 0] * a[ch, 0][None, :] * k0
    mu = ks @ np.linalg.solve(K, y)
    va = (a[c, 0] ** 2 * term.latent[0].value_np(p[:2], np.zeros(1))[0]
          - np.sum(ks * np.linalg.solve(K, ks.T).T, 1))
    np.testing.assert_allclose(parts[0][0][0], mu, rtol=0, atol=1e-9)
    np.testing.assert_allclose(parts[0][1][0], va, rtol=0, atol=1e-9)


def test_apply_inverse_is_the_dense_solve():
    gp, term, pm, t, ch, y, yerr = _gp_mo()
    v = np.array(_v(pm, 2), dtype=np.float64)
    Y = np.random.default_rng(13).normal(size=(t.size, 2))
    got = gp.apply_inverse(v, Y)
    for i, p in enumerate(_natural(pm, v)):
        K = dense_lmc_covariance(term, p, t, ch, yerr ** 2)
        np.testing.assert_allclose(got[i], np.linalg.solve(K, Y),
                                   rtol=1e-9, atol=1e-9)


def test_per_channel_offsets_marginalised():
    """A shared one-hot basis (one offset per channel), integrated out:
    float64 against the dense restricted likelihood, float32 against
    float64, and the linear posterior against dense GLS."""
    gp0, term, pm, t, ch, y, yerr = _gp_mo(C=3, Q=1, ct=True, seed=14)
    lev = np.array([0.3, -1.2, 2.0])
    y = y + lev[ch]
    phi = (ch[:, None] == np.arange(3)[None, :]).astype(np.float64)
    gp = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch,
                   linear_basis=lambda vm, x, m0: mx.array(phi))
    v = _v(pm, 3)
    hi = np.array(gp.hi(v, refuse=False)) + gp.log_norm_const
    lo = np.array(gp(v)).astype(np.float64) + gp.log_norm_const
    b_mean, b_cov = gp.linear_posterior(np.array(v, dtype=np.float64))
    N, p_ = t.size, phi.shape[1]
    for i, p in enumerate(_natural(pm, np.array(v))):
        K = dense_lmc_covariance(term, p, t, ch, yerr ** 2)
        Ki = np.linalg.inv(K)
        C = phi.T @ Ki @ phi
        b = np.linalg.solve(C, phi.T @ Ki @ y)
        r = y - phi @ b
        want = (-0.5 * r @ Ki @ r - 0.5 * np.linalg.slogdet(K)[1]
                - 0.5 * np.linalg.slogdet(C)[1]
                - 0.5 * (N - p_) * np.log(2 * np.pi))
        assert abs(hi[i] - want) < 1e-7
        np.testing.assert_allclose(b_mean[i], b, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(b_cov[i], np.linalg.inv(C), rtol=1e-8,
                                   atol=1e-12)
    np.testing.assert_allclose(lo, hi, rtol=0, atol=2e-2)


def test_gram_is_the_dense_quadratic_form():
    gp, term, pm, t, ch, y, yerr = _gp_mo()
    v = _v(pm, 2)
    Y = np.random.default_rng(15).normal(size=(t.size, 2))
    with mx.stream(mx.cpu):
        g64 = np.array(gp.gram(mx.array(np.array(v), dtype=mx.float64),
                               mx.array(Y, dtype=mx.float64)))
    g32 = np.array(gp.gram(v, mx.array(Y.astype(np.float32))))
    for i, p in enumerate(_natural(pm, np.array(v))):
        K = dense_lmc_covariance(term, p, t, ch, yerr ** 2)
        want = Y.T @ np.linalg.solve(K, Y)
        np.testing.assert_allclose(g64[i], want, rtol=1e-8)
        np.testing.assert_allclose(g32[i], want, rtol=2e-3, atol=2e-2)


def test_predict_refuses_a_bad_channel_or_component():
    gp, term, pm, t, ch, y, yerr = _gp_mo()
    v = np.zeros((1, pm.n_dim))
    with pytest.raises(ValueError, match="needs `channel`"):
        gp.predict(v, [1.0])
    with pytest.raises(ValueError, match="channel labels"):
        gp.predict(v, [1.0], channel=7)
    with pytest.raises(ValueError, match="component"):
        gp.predict(v, [1.0], channel=0, component=5)
    one = GPLogLike(None, t, None, y, yerr, ag.SHOTerm(),
                    ParamMap.log([1, 1, 1]), MLX)
    with pytest.raises(ValueError, match="for a MultiOutput"):
        one.predict(np.zeros((1, 3)), [1.0], channel=0)


# ---------------------------------------------------------------- phase 2
from anvilgp.metal import metal_available

needs_metal = pytest.mark.skipif(not metal_available(),
                                 reason="needs mx.fast.metal_kernel")
KERNEL = GPPolicy(metal=True)


@needs_metal
@pytest.mark.parametrize("C,Q,ct,tied", [(1, 1, False, False),
                                         (2, 1, False, True),
                                         (2, 1, True, True),
                                         (4, 2, False, False),
                                         (3, 1, True, False)])
def test_kernel_value_and_gradient_follow_float64_and_mlx(C, Q, ct, tied):
    """On the kernel each channel's state is rotated so its h is the
    reference channel's (`GPLogLike._channel_frames`); the lag table's rows
    are (lag, previous channel, channel).  Exact, so the kernel's float32
    sits on float64 as the MLX path's does, and the two gradients agree."""
    term, pm, t, ch, y, yerr = _problem(C, Q, ct, tied, n=120)
    k = GPLogLike(None, t, None, y, yerr, term, pm, KERNEL, channel=ch)
    ml = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    assert k._metal_ok, k._metal_why
    v = _v(pm, 4)
    hi = np.array(k.hi(v, refuse=False))
    np.testing.assert_allclose(np.array(k(v)), hi, rtol=0, atol=1e-2)
    ga = np.array(mx.grad(lambda w: k(w).sum())(v))
    gb = np.array(mx.grad(lambda w: ml(w).sum())(v))
    np.testing.assert_allclose(ga, gb, rtol=0, atol=1e-4 * np.abs(gb).max())


def _kernel_data(C=3, n=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(n) * 0.01, C)
    ch = np.tile(np.arange(C), n)
    load = np.array([1.0, -0.6, 0.4, 0.8, -1.3])[:C]
    y = (load[ch] * np.sin(t / 0.3) * 1e-3 + np.linspace(-2e-4, 2e-4, C)[ch]
         + 2e-4 * rng.standard_normal(t.size))
    return t, ch, y, np.full(t.size, 2e-4)


@needs_metal
@pytest.mark.parametrize("cfg", ["jitter+offsets", "noise", "basis",
                                 "checkpoints", "dense boundary"])
def test_kernel_combinations(cfg):
    import anvilgp.noise as noise
    t, ch, y, e = _kernel_data()
    phi = (ch[:, None] == np.arange(3)).astype(float)
    term = ag.MultiOutput([ag.SHOTerm()],
                          channel_terms=[None, ag.Matern32Term(), None])
    kw, pk = {}, {}
    if cfg == "jitter+offsets":
        kw = dict(n_offset=3)
    elif cfg == "noise":
        kw = dict(noise=noise.error_scale())
    elif cfg == "basis":
        kw = dict(linear_basis=lambda vm, x, m0: mx.array(phi))
    elif cfg == "checkpoints":
        pk = dict(forward_checkpoints=True)
    else:
        pk = dict(metal_boundary="dense")
    gk = make_target(term, t, y, e, channel=ch,
                     policy=GPPolicy(metal=True, **pk), **kw)
    gm = make_target(term, t, y, e, channel=ch,
                     policy=GPPolicy(metal=False, **pk), **kw)
    assert gk.loglike._metal_ok
    u = gk.u0(4, seed=1, spread=0.3)
    v = mx.array(np.array(gk.transform.to_model(u)), dtype=mx.float32)
    hi = np.array(gk.loglike.hi(v, refuse=False))
    np.testing.assert_allclose(np.array(gk.loglike(v)), hi, rtol=0,
                               atol=3e-3)
    ga = np.array(mx.grad(lambda w: gk.loglike(w).sum())(v))
    gb = np.array(mx.grad(lambda w: gm.loglike(w).sum())(v))
    np.testing.assert_allclose(ga, gb, rtol=0, atol=1e-3 * np.abs(gb).max())


def test_channel_frames_map_the_reference_h_to_each_channel():
    """``h_ref M_c = h_c / s_c`` with ``M_c`` orthogonal, the identity on
    the reference channel and on a positive multiple of it; a negative
    multiple takes a negative scale, not a half-turn."""
    term = ag.MultiOutput([ag.SHOTerm()],
                          channel_terms=[None, ag.Matern32Term(), None, None])
    t, ch = np.repeat(np.arange(20) * 0.1, 4), np.tile(np.arange(4), 20)
    nat = [0.9, 1.1, 2.0, 0.5, 0.7, 0.3, 2.5, -0.8]
    pm = ParamMap(kernel=[KernelParam("const", value=x) for x in nat], n_dim=1)
    gp = GPLogLike(None, t, None, np.zeros(t.size), np.full(t.size, 0.1),
                   term, pm, MLX, channel=ch)
    with mx.stream(mx.cpu):
        kp = mx.array(np.array([nat]), dtype=mx.float64)
        _, _, htab = term.matrices(kp, mx.zeros((1,), dtype=mx.float64))
        rot, s = gp._channel_frames(htab)
        rot, s, htab = np.array(rot)[0], np.array(s)[0], np.array(htab)[0]
    for c in range(4):
        np.testing.assert_allclose(htab[0] @ rot[c], htab[c] / s[c],
                                   atol=1e-14)
        np.testing.assert_allclose(rot[c] @ rot[c].T, np.eye(4), atol=1e-14)
    np.testing.assert_allclose(rot[0], np.eye(4), atol=0)
    np.testing.assert_allclose(rot[2], np.eye(4), atol=1e-15)    # 2.5 h_ref
    np.testing.assert_allclose(rot[3], np.eye(4), atol=1e-15)    # -0.8 h_ref
    np.testing.assert_allclose(s[[0, 2, 3]], [1.0, 2.5, -0.8], atol=1e-15)


@needs_metal
def test_kernel_with_the_first_datum_off_the_reference_channel():
    """Row 0 is the first datum's stationary covariance in its own frame,
    ``s^2 I``: a negative loading and a channel term on the first channel,
    with the reference channel second."""
    rng = np.random.default_rng(16)
    n = 150
    t = np.repeat(np.arange(n) * 0.04, 3)
    ch = np.tile([2, 0, 1], n)
    term = ag.MultiOutput([ag.SHOTerm()], ref_channel=1,
                          channel_terms=[None, None, ag.Matern32Term()])
    nat = [0.9, 1.1, 2.0, 0.4, 0.5, 1.7, -0.6]
    nm = term.n_member_params
    pm = ParamMap(kernel=[KernelParam("log", i, ref=nat[i]) for i in range(nm)]
                  + [KernelParam("linear", i, ref=nat[i], scale=0.3)
                     for i in range(nm, len(nat))], n_dim=len(nat))
    y, yerr = rng.normal(size=t.size), np.full(t.size, 0.2)
    k = GPLogLike(None, t, None, y, yerr, term, pm, KERNEL, channel=ch)
    ml = GPLogLike(None, t, None, y, yerr, term, pm, MLX, channel=ch)
    v = _v(pm, 4)
    hi = np.array(k.hi_absolute(v, refuse=False))
    dense = [dense_lmc_loglike(term, p, t, ch, y, yerr ** 2)
             for p in _natural(pm, np.array(v))]
    np.testing.assert_allclose(hi, dense, rtol=0, atol=1e-8)
    np.testing.assert_allclose(np.array(k.log_prob_absolute(v)), dense,
                               rtol=0, atol=1e-2)
    ga = np.array(mx.grad(lambda w: k(w).sum())(v))
    gb = np.array(mx.grad(lambda w: ml(w).sum())(v))
    np.testing.assert_allclose(ga, gb, rtol=0, atol=1e-4 * np.abs(gb).max())


def test_a_simultaneous_cadence_adds_one_row_per_channel():
    t, ch, y, e = _kernel_data(C=4)
    term = ag.MultiOutput([ag.SHOTerm()], n_channels=4)
    gt = make_target(term, t, y, e, channel=ch, policy=KERNEL)
    # (cadence, 3 -> 0) and (0, c -> c + 1) for c = 0, 1, 2
    assert gt.loglike._metal_n_rows == 4


# ---------------------------------------------------------------- phase 4
def _tied_bright(se, C=5, n=1000, seed=3):
    """C channels sampled together, SHO latent at sigma/yerr = ``se``."""
    from anvilgp.oracle import sample_ssm
    rng = np.random.default_rng(seed)
    ye, dt = 0.15, 0.02
    g = sample_ssm(ag.SHOTerm(), [se * ye, 250 * dt, 3.0], dt, n, rng)
    load = np.array([1.0, 0.8, -0.5, 1.2, 0.3])[:C]
    t, ch = np.repeat(np.arange(n) * dt, C), np.tile(np.arange(C), n)
    y = load[ch] * np.repeat(g, C) + ye * rng.standard_normal(t.size)
    term = ag.MultiOutput([ag.SHOTerm()], n_channels=C)
    pm = ParamMap(kernel=[KernelParam("const", value=x) for x in
                          [se * ye, 250 * dt, 3.0] + list(load[1:])], n_dim=1)
    return t, ch, y, np.full(t.size, ye), term, pm


@needs_metal
def test_tied_channels_cost_the_kernel_nothing_in_float32():
    """docs/float32.md, section 6: five tied channels at sigma/yerr = 1e3
    (kappa ~2e5) sit on float64 on the kernel as one channel does."""
    t, ch, y, e, term, pm = _tied_bright(1e3)
    gp = GPLogLike(None, t, None, y, e, term, pm,
                   GPPolicy(metal=True, kappa_max=None), channel=ch)
    v = mx.zeros((1, 1))
    err = abs(float(np.array(gp(v))[0])
              - float(np.array(gp.hi(v.astype(mx.float64), refuse=False))[0]))
    assert err < 0.1, err


def test_tied_channels_on_the_mlx_path_are_refused_where_float32_fails():
    """On the MLX path the error follows lag-0 kappa, k(0)/r: a fit with
    tied samples there warns at construction, and chains past
    `_MLX_TIED_KAPPA_MAX` get the failure value -- in float32 and in
    `hi`, which refuses as the float32 target does.  The kernel does not."""
    from anvilgp.likelihood import _MLX_TIED_KAPPA_MAX, _FAILED
    v = mx.zeros((1, 1))
    for se, refused in ((10.0, False), (100.0, True)):
        t, ch, y, e, term, pm = _tied_bright(se, C=2, n=300)
        with pytest.warns(RuntimeWarning, match="simultaneous samples"):
            gp = GPLogLike(None, t, None, y, e, term, pm, MLX, channel=ch)
        kt = float(np.array(gp._tie_kappa(v))[0])
        assert (kt > _MLX_TIED_KAPPA_MAX) == refused
        assert (float(np.array(gp(v))[0]) <= _FAILED) == refused
        assert (float(np.array(gp.hi(v.astype(mx.float64)))[0])
                <= _FAILED) == refused
        if metal_available():
            k = GPLogLike(None, t, None, y, e, term, pm, KERNEL, channel=ch)
            assert not k._tied_mlx
            assert float(np.array(k(v))[0]) > _FAILED
