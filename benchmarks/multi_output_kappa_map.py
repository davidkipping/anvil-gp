"""Float32 accuracy of multi-output fits against float64, as a map over kappa.

`benchmarks/kappa_map.py` (docs/float32.md, section 6) found that one
number, ``kappa = k(0) / (h Q h^T + r)``, predicts the single-output float32
error.  A multi-output fit adds one new pattern: channels sampled at the
same instant.  The second of two tied samples arrives at lag 0, where the
state has not moved, so its one-step variance is the white noise alone.
This measures whether that costs float32 anything beyond what `kappa`
(per channel, at the median *positive* lag; the largest is refused)
already says, on data drawn at each setting -- where a posterior lives.

Error = |float32 - float64 ``.hi``| in log-units, a failed evaluation
counted as infinite, every evaluation with ``kappa_max=None``.  Accuracy,
not timing: a busy GPU does not change the numbers.

    python benchmarks/multi_output_kappa_map.py
"""

import itertools
import warnings

import mlx.core as mx
import numpy as np

import anvilgp as ag
from anvilgp.likelihood import GPLogLike, GPPolicy, KernelParam, ParamMap
from anvilgp.oracle import sample_ssm

warnings.simplefilter("ignore")
YE, DT, N = 0.15, 0.02, 4000

#: name -> (loadings, channel-term amplitude / sigma or None, sampling)
CONFIGS = {
    "single":            ([1.0], None, "tied"),
    "2 tied, equal":     ([1.0, 1.0], None, "tied"),
    "2 tied, 1/-0.6":    ([1.0, -0.6], None, "tied"),
    "5 tied":            ([1.0, 0.8, -0.5, 1.2, 0.3], None, "tied"),
    "2 interleaved":     ([1.0, -0.6], None, "interleaved"),
    "2 tied + ch terms": ([1.0, -0.6], 0.3, "tied"),
}


def build(cfg, sy, rd, q, seed):
    load, cta, how = CONFIGS[cfg]
    C = len(load)
    rng = np.random.default_rng(seed)
    g = sample_ssm(ag.SHOTerm(), [sy * YE, rd * DT, q], DT, N, rng)
    if how == "tied":
        t = np.repeat(np.arange(N) * DT, C)
        ch = np.tile(np.arange(C), N)
        gg = np.repeat(g, C)
    else:                                  # alternate channels, no ties
        t = np.arange(N) * DT
        ch = np.arange(N) % C
        gg = g
    y = np.asarray(load)[ch] * gg + YE * rng.standard_normal(t.size)
    lat = [sy * YE, rd * DT, q]
    if C == 1:
        term, nat, kw = ag.SHOTerm(), lat, {}
    else:
        cts = None
        if cta is not None:
            cts = [ag.Matern32Term()] * C
            for c in range(C):
                h = sample_ssm(ag.Matern32Term(), [cta * sy * YE, rd * DT / 5],
                               DT, N, rng)
                y[ch == c] += h[:(ch == c).sum()]
        term = ag.MultiOutput([ag.SHOTerm()], n_channels=C, channel_terms=cts)
        nat = list(lat)
        if cts is not None:
            nat += [cta * sy * YE, rd * DT / 5] * C
        nat += list(load[1:])
        kw = dict(channel=ch)
    pm = ParamMap(kernel=[KernelParam(link="const", value=x) for x in nat],
                  n_dim=1)
    return t, y, term, pm, kw


def errors(cfg, sy, rd, q, seed):
    t, y, term, pm, kw = build(cfg, sy, rd, q, seed)
    v = mx.zeros((1, 1))
    out = {}
    for name, metal in (("kernel", True), ("MLX", False)):
        gp = GPLogLike(None, t, None, y, np.full(t.size, YE), term, pm,
                       GPPolicy(metal=metal, kappa_max=None), **kw)
        with mx.stream(mx.gpu):
            out[name] = float(np.array(gp(v))[0])
    with mx.stream(mx.cpu):
        hi = float(np.array(gp.hi(v.astype(mx.float64), refuse=False))[0])
    kappa = float(np.array(gp.kappa(v))[0])
    return kappa, {k: (np.inf if x < -1e29 else abs(x - hi))
                   for k, x in out.items()}


def main():
    rows = []
    for (sy, rd, q), cfg in itertools.product(
            itertools.product([10., 1e2, 1e3, 1e4], [50., 250., 1000.],
                              [0.5, 3., 30.]), CONFIGS):
        seed = int(sy + rd + 10 * q)        # the same latent draw per setting
        kappa, err = errors(cfg, sy, rd, q, seed)
        rows.append((cfg, kappa, sy, rd, q, err["kernel"], err["MLX"]))
        print(f"{cfg:18s} kappa {kappa:9.2e}  s/e {sy:6g} rho/dt {rd:5g} "
              f"Q {q:4g}  kernel {err['kernel']:9.3g}  MLX {err['MLX']:9.3g}",
              flush=True)
    edges = [0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, np.inf]
    print("\nmax error per kappa bin (kernel / MLX)")
    print(f"{'kappa':>15} " + " ".join(f"{c:>20}" for c in CONFIGS))
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells = []
        for c in CONFIGS:
            e = [(r[5], r[6]) for r in rows if r[0] == c and lo <= r[1] < hi]
            cells.append(f"{max(x[0] for x in e):9.3g} /{max(x[1] for x in e):9.3g}"
                         if e else f"{'-':>20}")
        print(f"{lo:6.0e}-{hi:7.0e} " + " ".join(cells))


if __name__ == "__main__":
    main()
