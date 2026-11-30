"""``GPLogLike`` -- the anvil engine contract for a GP marginal likelihood.

Drop-in replacement for ``anvil.precision.ChunkedGaussianLogLike``: same
``__call__(v) -> (n_chains,)`` and ``.hi(v)`` surface, same float32
discipline, but the observation covariance is ``K + Sigma`` rather than a
diagonal.  The mean model, the GP hyperparameters, the per-instrument
jitters and the per-instrument offsets all come out of the *same* parameter
vector, which is the point: joint sampling of hyperparameters with the mean
model is the requirement, and any design that needs them frozen or pre-fit
is out of scope.

Where the tiling goes
---------------------
``ChunkedGaussianLogLike.hi`` tiles over the *data* axis, because a white-
noise likelihood is a sum over independent points.  A GP factorisation is
global-sequential over data, so ``.hi`` here tiles over **chains** (<= 16
per fp64 tile) and streams the data axis in recursion order.  Peak working
set is one block of elements: ``n_tile x block x (3m^2 + 2m + 1)`` numbers.
The default 16-chain x 1024-point fp64 tile at m = 4 holds 7.5 MB of
elements and peaks around 60 MB measured, the rest being the intermediates
of the composition; an untiled fp64 pass over 1024 chains x 1e5 points
would transiently ask for ~50 GB.

The gradient split
------------------
``d logL / d(mean model) = alpha = (K + Sigma)^-1 r`` -- the mean model's
gradient is the GP-whitened residual, chain-ruled into whatever VJP the
mean model already has (Elome's is analytic).  So the hard gradient
engineering is confined to the hyperparameters; the transit path is
already solved and rides ordinary autodiff through ``mean_fn``.

Known v1 limitations, stated rather than discovered
---------------------------------------------------
* Exposure-time integration (:class:`~anvilgp.terms.TermConvolution`)
  rests on a formal state-space form (indefinite ``P_inf``, process noise by
  subtraction).  Its lag table is computed in float64 on the host since
  2026-10-25 (`_Float64FrontEnd`), which removed a ~10x float32 floor on
  bright data, and SHO, rotation and Matern members use the kernel's
  square-root block boundary with ``Q``'s negative part clamped while the
  exposure is short against the timescale (``||F delta|| <= 0.5`` at the
  reference point): a TESS 2-min convolved rotation at s/e = 100 went from
  10 posterior sigma and value sd 0.32 to 0.63 and 0.016.  ``RealTerm``
  members, and longer exposures, keep the dense boundary.  The exposure must stay
  below the validated ``||F delta|| <= 8``.  See docs/boundary-plan.md,
  VI.
* No 2D/multiband GPs.
* ``predict`` / conditional mean is deliberately out of the hot path; see
  :func:`anvilgp.oracle.dense_predict` for the offline float64 utility.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from .special import exp_acc
from .elements import (Element, chunked_reduce, chunked_reduce_blocked,
                       combine, first_point,
                       leaf_elements, leaf_parts, tree_reduce,
                       use_blocked_leaves)
from . import terms
from .terms import (RotationTerm, SHOTerm, Term,
                    TermSum, _block_diag)

__all__ = ["GPLogLike", "GPPolicy", "ParamMap", "KernelParam", "a64"]

_LARGE_NEGATIVE = -1e30
#: anything at or below this is a sanitised failure, not a real value.
_FAILED = 0.5 * _LARGE_NEGATIVE
#: Ridge on the linear marginal's unit-diagonal centring fit (`_marginal`):
#: the marginal is exactly invariant to the centre, so this only keeps a
#: singular basis finite.
_RIDGE = (1e-7, 1e-15)                                  # float32, float64
#: ``log|R|`` of the basis's unit-diagonal white-noise normal equations
#: below which it counts as rank-deficient (`_marginal`), float32 and
#: float64; well above the ridge.  For two columns ``|R| = 1 - rho^2``:
#: 1e-5 is a white-noise correlation of 0.999995, where the float32
#: marginal was already off by 1e-2 to 52 log-units (review 2026-10-26, A3).
_COLLINEAR_LOG_R = (math.log(1e-5), math.log(1e-12))
#: |v| beyond which the infeasible-region pull stops growing: keeps v**2
#: (<= 1e30) and so the sentinel (>= -7e31) finite in float32.
_PULL_CLIP = 1e15


def a64(x: np.ndarray) -> mx.array:
    """``mx.array`` that actually keeps float64.

    ``mx.array(np_float64_array)`` silently produces a **float32** array --
    the dtype must be named explicitly.  Every float64 path in this package
    goes through here, because the failure mode is invisible: the graph runs,
    reports float64 dtypes downstream (arithmetic promotes it back), and
    quietly carries data that was rounded to float32 on the way in.
    """
    return mx.array(np.ascontiguousarray(np.asarray(x, dtype=np.float64)),
                    dtype=mx.float64)


@dataclass
class GPPolicy:
    """Blocking and precision policy.

    ``block`` is the number of data points condensed into one element before
    the per-block roots are composed.  It is padded to a power of two so the
    tree depth is a trace-time constant.  It trades memory against graph
    size: peak element memory is ``n_chains * block * (3m^2+2m+1) * bytes``.

    ``eval_blocks`` forces evaluation after each block, bounding peak memory
    at the cost of making the call ineligible for ``mx.compile``.  The float32
    production path leaves it off (the fused Metal kernel of M3 is what makes
    that affordable); the float64 ``.hi`` path turns it on.
    """

    block: int = 1024
    #: observations folded sequentially per chunked-scan sub-block, or None
    #: to pick from the state dimension.  Trades cheap rank-one compositions
    #: against expensive general ones: raising it cuts general compositions by
    #: the same factor, at the cost of more sequential steps over smaller
    #: batches.  The general composition costs ~13 m^3 against the fold's
    #: ~3 m^3, so the speed optimum climbs with m (measured at 1024 chains
    #: x N = 1e4: 16 at m = 2 and 4, 32 at m = 6, 64 at m = 8).  The default
    #: is 32 up to m = 6 and 64 above, for accuracy: 32 is 3.7x more
    #: accurate than 16 at no measurable cost (`_auto_sub_block`).
    #: See :func:`anvilgp.elements.chunked_reduce`; 1 recovers the pure tree.
    sub_block: int | None = None
    #: chains per tile of the float64 ``.hi`` pass.  Bit-identical at any
    #: value; 64 was 3.1-3.3x faster than 16 (SHO N = 2000, SHO+SHO
    #: N = 2e4, Rotation N = 5000 x 256 chains) at a peak of <= 0.06 GiB.
    hi_chain_block: int = 64
    hi_block: int = 1024
    eval_blocks: bool = False
    #: keep leaves in compact block form (None = decide from the term's block
    #: structure).  See :func:`anvilgp.elements.use_blocked_leaves`.
    blocked: bool | None = None
    #: use the fused Metal scan kernel (:mod:`anvilgp.metal`): ``None``
    #: (the default since 2026-10-25) uses it wherever it is eligible and
    #: the MLX path otherwise, saying once per process which it chose;
    #: ``True`` asks for it and warns if it cannot be honoured; ``False``
    #: is the MLX path.  The kernel became the default because it is now
    #: the more accurate path on bright, densely sampled data (value and
    #: gradient), the only one whose gradient runs at N ~ 1e5, and 17-200x
    #: faster (docs/boundary-plan.md, I).  Differentiable since M4: the
    #: kernel carries its own VJP.  Limits: m <= 6 (any number of
    #: per-instrument jitters, and any `noise_fn`, since 2026-10-25).  The
    #: gradient's adjoint buffer is one slot per ``(block, lag)`` pair
    #: that *occurs*, so it is bounded by N rather than by N x blocks,
    #: and an irregular cadence is affordable at m = 2 (3.05 GiB at 1024
    #: chains x N = 1e5).  It is **not** unconditional: the buffer scales
    #: with ``m^2``, so the same cadence at m = 4 needs 12.2 GiB and
    #: :data:`anvilgp.metal.MAX_ADJOINT_BUFFER_BYTES` (8 GiB) refuses it.
    metal: bool | None = None
    #: observations condensed per kernel thread, or None to pick from N.
    #: Larger means fewer, longer sequential walks and less work left for
    #: the MLX tree above, which is launch-bound and is most of the
    #: remaining wall time at small N.  See :func:`_auto_metal_block`.
    metal_block: int | None = None
    #: how the fused kernel forms the state each block starts from and the
    #: adjoint each block's backward is seeded with: ``"sqrt"``, the
    #: square-root information form centred on the replayed filter, or
    #: ``"dense"``, the dense information form it replaced.  ``None`` picks
    #: ``"sqrt"``, except for a convolved term with a `RealTerm` member or
    #: an exposure long against the timescale (``||F delta|| > 0.5``), whose
    #: indefinite ``Q`` the square-root form cannot clamp harmlessly, which
    #: keeps ``"dense"``.  On bright, densely sampled data the dense form's
    #: float32 boundaries left the gradient 4-5 posterior sigma off at the
    #: default blocks and ChEES did not converge; see docs/boundary-plan.md
    #: and docs/float32.md, section 7.  ``"dense"`` stays, as a speed option
    #: for samplers that use the value alone, at m <= 3 only: a 1.6-1.7x
    #: faster forward, its value within sd 0.012 of float64 across the
    #: posterior at every m <= 3 row measured; on bright data 2-4x worse
    #: than the default's at m = 4 and up to 15x at m = 6.  Its gradient is
    #: 1.6-1.8 sigma off even at m = 2 (docs/boundary-plan.md, follow-on
    #: step 4).
    metal_boundary: str | None = None
    #: floor on the leaf innovation variance, in units of the reference
    #: variance.  Positive-definiteness failure is a *defined* outcome:
    #: with thousands of chains, warmup will visit float32-infeasible
    #: corners, and the likelihood must come back finite there.  Since
    #: stage 0 of M4 the non-physical term ``h Q h^T`` is clamped at zero
    #: on its own, so the innovation variance is at least the reference
    #: variance and this floor **cannot bind** for any value below 1.
    #: Values >= 1 are refused: they would change the value, and the
    #: kernel's backward does not differentiate the floor (stage R).
    s_floor_rel: float = 1e-6
    #: refuse a chain whose conditioning number :meth:`GPLogLike.kappa`
    #: exceeds this, returning the failure value instead of a float32
    #: evaluation; ``None`` evaluates everywhere.  Above ~1e6 float32 is
    #: off by about a log-unit or more where a posterior actually lives
    #: (data drawn at those parameters), and above ~3e7 the evaluation
    #: fails outright.  Chains that wander there are what collapse ChEES's
    #: shared step size: the error makes the density rough enough that only
    #: steps below float32's resolution of ``u`` are "accepted".  See
    #: docs/float32.md.
    kappa_max: float | None = 1e6
    #: whether the kernel's forward also writes the checkpoints its
    #: gradient replays from, which saves the gradient a pass: 8-16% of
    #: value + gradient at m <= 3, 3-8% above.  A call no gradient
    #: follows then holds a buffer it does not use -- 0.19 of the
    #: residual's size at m = 2, 2.5 at m = 4, 5.25 at m = 6.  ``None``
    #: writes them when that buffer is small (within 256 MiB, or no
    #: larger than the residual and columns); ``True`` always, for a
    #: gradient sampler on a large m >= 4 problem; ``False`` never, for a
    #: gradient-free one short of memory.  See
    #: `metal.forward_checkpoints`.
    forward_checkpoints: bool | None = None

    def __post_init__(self):
        # Every one of these used to be accepted and fail later, far from
        # here: `hi_chain_block=0` as "range() arg 3 must not be zero" at
        # the first `hi`, `metal=0` as a slot-map error (the code tests
        # `is False`), `metal='yes'` and `block=0` not at all.
        if self.metal is not None and not isinstance(self.metal, bool):
            raise ValueError(
                f"metal = {self.metal!r} must be True, False or None")
        for name, optional in (("block", False), ("hi_block", False),
                               ("hi_chain_block", False),
                               ("sub_block", True), ("metal_block", True)):
            val = getattr(self, name)
            if val is None and optional:
                continue
            if (isinstance(val, bool) or not isinstance(val, (int, np.integer))
                    or val < 1):
                raise ValueError(
                    f"{name} = {val!r} must be a positive integer"
                    + (" or None" if optional else ""))
        if self.kappa_max is not None and not self.kappa_max > 0:
            raise ValueError(
                f"kappa_max = {self.kappa_max!r} must be positive or None")
        if (self.metal_block is not None
                and int(self.metal_block) > max(_MAX_METAL_BLOCK.values())):
            # `_auto_metal_block` caps this per state dimension because the
            # GPU watchdog *kills the command buffer* above the cap at
            # m = 4 -- a hard failure, not a slow path.  An explicit
            # `metal_block` used to bypass that cap entirely.  The exact
            # per-m cap needs the term, which a policy does not have, so
            # refuse only what no m allows and let the instance check the
            # rest.
            raise ValueError(
                f"metal_block = {self.metal_block} exceeds "
                f"{max(_MAX_METAL_BLOCK.values())}, which the GPU watchdog "
                f"cannot survive at any state dimension; see "
                f"_auto_metal_block for the per-m caps")
        if self.metal_boundary not in (None, "sqrt", "dense"):
            raise ValueError(
                f"metal_boundary = {self.metal_boundary!r} must be None, "
                f"'sqrt' or 'dense'")
        if (self.forward_checkpoints is not None
                and not isinstance(self.forward_checkpoints, bool)):
            raise ValueError(
                f"forward_checkpoints = {self.forward_checkpoints!r} must "
                f"be None, True or False")
        if not 0.0 <= self.s_floor_rel < 1.0:
            raise ValueError(
                f"s_floor_rel = {self.s_floor_rel!r} must be in [0, 1): the "
                f"innovation variance is already at least r_ref, so a floor "
                f"below 1 never binds, and one at or above 1 would alter the "
                f"likelihood without the kernel gradient following it")


@dataclass
class KernelParam:
    """How one natural-unit kernel parameter is produced from ``v``.

    ``link``:

    * ``"log"``    -- ``ref * exp(v[index])``.  The default for every scale
      parameter.  Sampling the *offset* from a float64 host reference is
      anvil's rule 2 applied to hyperparameters: it conditions the graph and
      centres the shared diagonal preconditioner, so a well-chosen ``ref``
      puts the posterior near ``v = 0`` where float32 has the most room.
    * ``"logit"``  -- ``sigmoid(v[index])``, for mixture fractions.
    * ``"linear"`` -- ``ref + scale * v[index]``.
    * ``"const"``  -- fixed ``value``; e.g. Q = 1/sqrt(2) for granulation.
    """

    link: str = "log"
    index: int | None = None
    ref: float = 1.0
    scale: float = 1.0
    value: float = 0.0

    def __post_init__(self):
        # Plain Python floats, always.  A np.float64 here propagates into
        # mx.full/mx.concatenate and fails with an unreadable pybind
        # signature error far from the line that caused it.
        self.ref = float(self.ref)
        self.scale = float(self.scale)
        self.value = float(self.value)

    def apply(self, v: mx.array) -> mx.array:
        if self.link != "const" and self.index is None:
            raise ValueError(
                f"KernelParam(link={self.link!r}) needs an `index`: which "
                "column of v it reads. Only link='const' may omit it.")
        # exp_acc, not mx.exp: MLX's float64 exp is only float32-accurate
        # (~7e-7 relative), which puts a float32-sized floor under the
        # ".hi" verification path.  Measured against a dense fp64 Cholesky
        # through a log link: 2.0e-6 log-units at N = 2048 and 4.8e-6 at
        # N = 8192, i.e. growing about as sqrt(N), so ~1e-5 at N = 1e5.
        # With exp_acc the same comparison is 1.7e-10, four orders better.
        # Small in absolute terms, but .hi is the *reference* -- it should
        # not be the thing limiting what it can certify.  In float32
        # exp_acc *is* the native op, so the production path is unchanged.
        n = v.shape[0]
        if self.link == "const":
            return mx.full((n, 1), self.value, dtype=v.dtype)
        col = v[:, self.index:self.index + 1]
        if self.link == "log":
            return self.ref * exp_acc(col)
        if self.link == "logit":
            # sigmoid with no exp that can overflow: z = e^{-|v|} <= 1.  The
            # textbook 1 / (1 + e^{-v}) has a float32 gradient of
            # inf / inf = NaN past v ~ -89 (and loses it past ~ -44), which
            # the guard zeroed -- a healthy value with a dead gradient.  |v|
            # comes from a `where`, not `abs`, so the gradient at v = 0 is
            # right (abs's is 0 there), and both branches stay finite, so
            # the unselected one cannot leak a NaN through `where`'s VJP.
            # exp_acc keeps the float64 path exact; mx.sigmoid is not.
            neg_abs = mx.where(col >= 0, -col, col)
            z = exp_acc(neg_abs)
            return mx.where(col >= 0, 1.0 / (1.0 + z), z / (1.0 + z))
        if self.link == "linear":
            return self.ref + self.scale * col
        raise ValueError(f"unknown link {self.link!r}")


@dataclass
class ParamMap:
    """Which slices of ``v`` play which role.

    ``kernel`` has one :class:`KernelParam` per entry of
    ``term.param_names``, in that order.  ``jitter`` and ``offset`` have one
    per instrument, and ``instrument`` assigns each datum to one of them --
    per-instrument jitters and mean offsets are v1 features, not extras:
    they are the first thing a real dataset needs, and ``yerr`` alone is not
    the observation diagonal once a jitter is being sampled.
    """

    kernel: list[KernelParam]
    n_dim: int
    mean: slice | None = None
    #: the columns `GPLogLike`'s ``noise_fn`` reads, raw model-space values
    #: like the mean block's (their ``0`` is not a reference)
    noise: slice | None = None
    jitter: list[KernelParam] = field(default_factory=list)
    offset: list[KernelParam] = field(default_factory=list)
    instrument: np.ndarray | None = None
    #: groups of kernel-parameter positions constrained to be strictly
    #: increasing.  See :meth:`kernel_params`.
    order_groups: list[list[int]] | None = None

    @classmethod
    def const(cls, values, jitter=None, **kw) -> "ParamMap":
        """A map whose kernel parameters are fixed host constants.

        The parametrisation under test is often not the point -- parity and
        oracle comparisons want a known kernel and an ignored ``v``.  This
        is that, in one line instead of a list comprehension.
        """
        jit = ([] if jitter is None
               else [KernelParam(link="const", value=float(jitter))])
        return cls(kernel=[KernelParam(link="const", value=float(x))
                           for x in values],
                   n_dim=kw.pop("n_dim", 1), jitter=jit, **kw)

    @classmethod
    def log(cls, refs, **kw) -> "ParamMap":
        """A map with one log-link parameter per reference, in order.

        ``v[:, i]`` is then the log-offset of the i-th kernel parameter from
        ``refs[i]``, which is the shipped parametrisation.
        """
        refs = list(refs)
        return cls(kernel=[KernelParam(link="log", index=i, ref=float(r))
                           for i, r in enumerate(refs)],
                   n_dim=kw.pop("n_dim", len(refs)), **kw)

    def kernel_params(self, v: mx.array) -> mx.array:
        kp = mx.concatenate([k.apply(v) for k in self.kernel], axis=-1)
        if not self.order_groups:
            return kp
        # Ordering constraint for sums of same-type terms.  A k-term sum has
        # k! identical posterior modes under permutation of the terms, which
        # makes every convergence diagnostic meaningless and lets chains
        # label-switch forever.  Reinterpreting each subsequent member of a
        # group as a *ratio* -- x_j <- x_i (1 + r_j) with r_j > 0 -- makes
        # the ordering hold by construction, with no rejection and no
        # discontinuity for the sampler to trip over.  (anvil's Transform
        # layer has no ordered-vector transform; this keeps the fix local
        # instead of requiring an engine change.)
        #
        # ``r_j`` must be DIMENSIONLESS.  It used to be ``x_j`` itself, a
        # timescale in the user's time unit, so ``1 + x_j`` added a pure
        # number to a quantity with units and the whole prior moved when the
        # data were expressed in hours instead of days: the ratio at v = 0
        # was 1.4 in days and 3.9e4 in seconds, and the documented
        # ``[2 dt, T/2]`` bound on every ordered member after the first was
        # simply false.  Dividing by the column's own host reference fixes
        # the units: for a log link ``x_j / ref = exp(v_j)``, so the
        # sampled bounds are already ratio bounds and need no rescaling.
        cols = [kp[:, i:i + 1] for i in range(kp.shape[1])]
        for group in self.order_groups:
            for lo, hi in zip(group[:-1], group[1:]):
                k = self.kernel[hi]
                if k.link != "log":
                    # Only the log link gives a dimensionless ratio
                    # (x/ref = exp(v)).  With any other link the `1 +` below
                    # adds a pure number to a quantity carrying the user's
                    # time unit, which silently changes the kernel and makes
                    # the prior depend on whether t is in days or seconds.
                    raise ValueError(
                        f"ordered kernel parameter {hi} has link "
                        f"{k.link!r}; ordering groups require 'log'. "
                        "Drop it from order_groups, or give it a log link.")
                cols[hi] = cols[lo] * (1.0 + cols[hi] / float(k.ref))
        return mx.concatenate(cols, axis=-1)

    @staticmethod
    def _per_datum(v: mx.array, specs, idx: mx.array | None) -> mx.array | None:
        """(n_chains, 1) for a single instrument, (n_chains, K) for several."""
        if not specs:
            return None
        cols = mx.concatenate([s.apply(v) for s in specs], axis=-1)
        if len(specs) == 1:
            return cols
        if idx is None:
            raise ValueError("param_map.instrument is required when more "
                             "than one jitter/offset is declared")
        return mx.take(cols, idx, axis=1)

    def jitter_var(self, v: mx.array, idx: mx.array | None) -> mx.array | None:
        j = self._per_datum(v, self.jitter, idx)
        return None if j is None else j * j

    def jitter_var_per_instrument(self, v: mx.array) -> mx.array | None:
        """``(n_chains, n_jitter)`` variances, **one column per instrument**.

        Not the same thing as :meth:`jitter_var`, which expands to one
        column per *datum* through ``mx.take`` and needs the instrument
        index.  The fused kernel wants the compact form and does its own
        indexing per observation, so it needs this; the MLX path wants the
        expanded form because it multiplies elementwise.
        """
        if not self.jitter:
            return None
        j = mx.concatenate([s.apply(v) for s in self.jitter], axis=-1)
        return j * j

    def offsets(self, v: mx.array, idx: mx.array | None) -> mx.array | None:
        return self._per_datum(v, self.offset, idx)


class GPLogLike:
    """GP marginal log-likelihood over a batch of parameter vectors.

    ``mean_fn(v_mean, x)`` is anvil's batched model contract -- parameters
    ``(n_chains, k)`` and abscissa ``(m,)`` or ``(c, m)`` -> predictions
    ``(n_chains, m)`` -- or ``None`` for a pure-GP fit.

    ``t`` is the physical time vector (float64, host).  ``x_mean`` is the
    mean model's *own* abscissa: for Elome that is the ``(2, m)`` stack
    of epoch-centred residual times and orbit numbers, which is a different
    array from ``t`` and must not be conflated with it -- ``t`` drives the
    GP's lag structure, ``x_mean`` drives the transit.

    Sorted input is required (unsorted raises).  Duplicate timestamps are
    legal: celerite2 accepts them, and ``dt = 0`` gives ``Phi = I``,
    ``Q = 0`` exactly here, with no NaN.

    ``noise_fn(v_noise, d)`` is the general noise model, celerite2's
    ``diag``: the **total** per-datum noise variance ``(n_chains, m)``,
    from the noise columns of ``v`` (``param_map.noise``, raw model-space
    values) and ``d``, an `anvilgp.noise.NoiseData` of per-datum arrays
    sliced alike (``yerr``, the abscissa ``x`` -- ``x_mean`` if given,
    else ``t`` -- and the instrument labels).  It must act pointwise along
    the data axis: the reference path evaluates it per block.  ``None``
    keeps ``yerr^2 + jitter^2`` from ``param_map.jitter``; the two cannot
    be combined (write the jitter into ``noise_fn``).  `anvilgp.noise` has
    the common forms, and says why a hand-written one should use
    `special.exp_acc` rather than ``mx.exp``.  The variance must stay above
    ``s_floor_rel * yerr^2`` (1e-6 by default), where the innovation floor
    starts to bind.

    ``held_out`` holds a fixed subset M of the data out of the GP's
    conditioning (`_resolve_held_out`): a boolean ``(N,)`` mask, or a list
    of ``(t_lo, t_hi)`` windows (inclusive).  The GP is conditioned on the
    rest, S, and applied to M through its two-sided conditional mean
    ``P r_S``; M is scored with its white noise alone::

        log L = log N(r_S; 0, K_SS + W_S) + log N(r_M - P r_S; 0, W_M)

    the joint Gaussian ``Sigma`` that replaces ``K`` throughout (`gram`,
    the linear marginalisation, `predict`).  That keeps a flexible GP from
    absorbing a short feature whose *shape* is the measurement.  Adding
    the predictive variance to the M term would give back the unmasked
    likelihood exactly, which is why M is scored white.  Not modelled:
    correlated noise inside M -- far inside a window longer than the
    kernel's timescale ``P r_S -> 0``, and M is scored white about the bare
    mean, which overstates a feature's significance unless the noise at
    M's timescales is shown to be white independently.  To sample extra
    white noise on M, label it as its own instrument with a jitter.  The
    mask is data, fixed here; it cannot depend on the parameters.  It
    runs on the fused kernel, value and gradient, a marginalised basis
    included (`_evaluate_metal_masked`: S scanned forward and
    time-reversed, `Term.reversal_signs`), and is more accurate in float32
    there than on the MLX path.  A convolved term, which has no time
    reversal, runs on the MLX path.  See docs/masked-gp-plan.md.
    """

    def __init__(self, mean_fn, t, x_mean, y, yerr, kernel_spec: Term,
                 param_map: ParamMap, policy: GPPolicy | None = None,
                 noise_fn=None, linear_basis=None, linear_prior=None,
                 held_out=None, channel=None):
        self.mean_fn = mean_fn
        self.noise_fn = noise_fn
        #: ``linear_basis(v_mean, x, m0) -> Phi (n_chains, m, p)``: linear
        #: mean parameters integrated out of the likelihood rather than
        #: sampled (`_marginal`); ``linear_prior`` None for a flat prior on
        #: them, or ``(mu, cov)`` for a Gaussian one.  A basis shared by
        #: every chain may be returned as ``(m, p)``: it is then a constant
        #: (no gradient flows through it), evaluated once in float64 and
        #: orthonormalised (`_cache_shared_basis`), read once by the kernel
        #: and never expanded per chain.
        self.linear_basis = linear_basis
        self._linear_prior = (None if linear_prior is None else
                              (np.asarray(linear_prior[0], np.float64),
                               np.asarray(linear_prior[1], np.float64)))
        if self._linear_prior is not None:
            mu_, s_ = self._linear_prior
            if (mu_.ndim != 1 or s_.shape != (mu_.size, mu_.size)
                    or not np.allclose(s_, s_.T)):
                raise ValueError(
                    "linear_prior must be (mu (p,), cov (p, p)) with cov "
                    f"symmetric; got {mu_.shape} and {s_.shape}")
            try:
                ch = np.linalg.cholesky(s_)
            except np.linalg.LinAlgError:
                raise ValueError("linear_prior's covariance is not positive "
                                 "definite") from None
            #: ``S^-1`` and ``log|S|``, once in float64 (`_marginal`).
            self._prior_prec = np.linalg.inv(s_)
            self._prior_logdet = float(2.0 * np.sum(np.log(np.diag(ch))))
        if linear_prior is not None and linear_basis is None:
            raise ValueError(
                "`linear_prior` is set but `linear_basis` is None: there "
                "are no linear parameters for it to be a prior on.")
        if self._linear_prior is not None and not (
                np.all(np.isfinite(self._linear_prior[0]))
                and np.all(np.isfinite(self._linear_prior[1]))):
            raise ValueError("linear_prior's mean and covariance must be "
                             "finite")
        if param_map.noise is not None and noise_fn is None:
            raise ValueError(
                "`param_map.noise` is set but `noise_fn` is None: the noise "
                "columns would be sampled but inert.")
        _check_param_map(param_map, kernel_spec)
        if noise_fn is not None and param_map.jitter:
            raise ValueError(
                "`noise_fn` gives the whole noise variance, so it cannot be "
                "combined with `param_map.jitter`; write the jitter into "
                "`noise_fn` (see `anvilgp.noise.scale_and_jitter`).")
        self.term = kernel_spec
        self.param_map = param_map
        #: whether the term is a `~anvilgp.terms.MultiOutput`: its observation
        #: vector is a table, one row per channel, looked up per datum by
        #: ``channel`` (`leaf_inputs`)
        self._multi = isinstance(kernel_spec, terms.MultiOutput)
        #: The columns of ``v`` whose reference point is ``v = 0`` by
        #: construction -- the GP's own kernel, jitter and offset parameters.
        #: The infeasible-region sentinel slopes towards that point; see
        #: `_sanitize`.  Mean-model columns are excluded deliberately: their
        #: model-space ``0`` is not a reference (a transit's ``a/R* = 0`` is
        #: not even inside its bounds), and pulling them there would be wrong.
        cols = sorted({k.index for k in (list(param_map.kernel)
                                         + list(param_map.jitter)
                                         + list(param_map.offset))
                       if k.link != "const" and k.index is not None})
        self._pull_cols = (mx.array(np.array(cols, dtype=np.int32))
                           if cols else None)
        self.policy = policy or GPPolicy()
        self.sub_block = (self.policy.sub_block
                          if self.policy.sub_block is not None
                          else _auto_sub_block(kernel_spec.n_state))
        #: whether to keep leaves in compact block form.  See
        #: :func:`anvilgp.elements.use_blocked_leaves` for the measurement.
        self.blocked = (use_blocked_leaves(kernel_spec.block_sizes)
                        if self.policy.blocked is None else self.policy.blocked)

        # Copies: `np.asarray` of a float64 input is a view, and the float32
        # caches below are taken once -- a caller who later edits `y` in
        # place would move `hi` and `predict` but not the float32 value.
        self._t64 = np.array(t, dtype=np.float64).ravel()
        self._y64 = np.array(y, dtype=np.float64).ravel()
        self._yerr64 = np.array(yerr, dtype=np.float64).ravel()
        self.n_data = self._t64.size
        if self._y64.size != self.n_data or self._yerr64.size != self.n_data:
            raise ValueError("t, y and yerr must have the same length")
        if self.n_data == 0:
            raise ValueError("t, y and yerr must be non-empty")
        # Non-finite inputs pass every comparison below (NaN < 0 is False,
        # NaN <= 0 is False), reach the graph, and come back as a sanitised
        # -1e30 for EVERY chain -- a likelihood that is flat in every
        # direction, which a sampler happily explores forever.  Name the
        # array and the count so the fix is obvious.
        for name, arr in (("t", self._t64), ("y", self._y64),
                          ("yerr", self._yerr64)):
            bad = ~np.isfinite(arr)
            if bad.any():
                raise ValueError(
                    f"{name} contains {int(bad.sum())} non-finite "
                    f"value(s) (first at index {int(np.argmax(bad))}). "
                    "Mask them out before building the likelihood.")
        d = np.diff(self._t64)
        if np.any(d < 0.0):
            raise ValueError(
                "t must be sorted ascending (duplicates allowed). "
                "Sort your data and reorder y/yerr to match.")
        if np.any(self._yerr64 <= 0.0):
            raise ValueError("yerr must be strictly positive")
        # The graph carries yerr^2, not yerr.  Below ~1e-19 that squares to
        # a float32 denormal-or-zero, every innovation variance collapses,
        # and the likelihood comes back -1e30 for every chain -- a flat
        # posterior with no error.  Refuse it and say what to do.
        if float(np.min(self._yerr64)) ** 2 < 1e-36:
            raise ValueError(
                f"yerr as small as {float(np.min(self._yerr64)):.3g} squares "
                "to a float32 zero. Rescale y and yerr (the likelihood is "
                "invariant up to a constant) or work in relative flux.")

        # A mean model needs all three of mean_fn, param_map.mean and
        # x_mean.  With any one missing the GP silently fits y itself: the
        # transit is never subtracted, the parameters that should describe
        # it are sampled but inert, and the result looks like a converged
        # GP-only fit rather than an error.
        has_fn, has_slice = mean_fn is not None, param_map.mean is not None
        if has_fn != has_slice:
            raise ValueError(
                "a mean model needs both `mean_fn` and `param_map.mean`; "
                f"got mean_fn={'set' if has_fn else 'None'} and "
                f"param_map.mean={'set' if has_slice else 'None'}. "
                "Without both, the mean model is silently ignored.")
        if has_fn and x_mean is None:
            raise ValueError(
                "a mean model needs `x_mean` (the covariates it is "
                "evaluated on); got None.")

        # dt is precomputed in float64 on the host and enters the graph as a
        # well-conditioned O(cadence) quantity; the absolute epoch never does.
        self._dt64 = np.concatenate([[0.0], d])
        self._x_mean64 = (None if x_mean is None
                          else np.asarray(x_mean, dtype=np.float64))

        self._dt32 = mx.array(self._dt64.astype(np.float32))
        # Distinct lags.  Real photometry has one cadence plus one lag per
        # gap; only a synthetic irregular grid has N of them.
        #
        # Grouped *per dtype*, because that is the only way the reuse is
        # exact.  A nominally regular cadence is not regular in float64 --
        # `arange(n) * 0.02` has 15 distinct diffs at n = 1e4, pure
        # representation noise -- but it has exactly **one** in float32.
        # So the production path groups the float32 lags it will actually
        # evaluate, and the verification path groups the float64 ones; each
        # is exact for itself, and neither needs a tolerance.
        self._uniq32 = self._distinct_lags(np.float32)
        self._uniq64 = self._distinct_lags(np.float64)
        # Lag table for the Metal kernel.  Row 0 is reserved for the
        # no-predecessor case (Phi = 0, Q = P_inf = I), so the kernel needs
        # no special case for the first observation -- the table says it.
        uniq32, inv32 = np.unique(self._dt64.astype(np.float32),
                                  return_inverse=True)
        lag = inv32.astype(np.int32) + 1
        lag[0] = 0
        self._metal_uniq_dt = mx.array(uniq32, dtype=mx.float32)
        self._metal_lag = mx.array(lag)
        #: rows of the kernel's lag table after row 0: the distinct lags,
        #: or for a multi-output term the distinct (lag, previous channel,
        #: channel) triples (`_resolve_channel`)
        self._metal_n_rows = int(uniq32.size)
        # Instrument label per observation, for the kernel's per-instrument
        # jitter.  Always present and always int32: the kernel indexes it
        # unconditionally in the multi-jitter variant, and a zero vector is
        # the right answer when there is one instrument or none.
        if param_map.instrument is None:
            for what, entries in (("jitter", param_map.jitter),
                                  ("offset", param_map.offset)):
                if len(entries) > 1:
                    raise ValueError(
                        f"{len(entries)} {what}s are declared but "
                        f"param_map.instrument is None: it says which datum "
                        f"belongs to which instrument")
        elif np.asarray(param_map.instrument).dtype.kind not in "iufb":
            raise ValueError(
                f"param_map.instrument must be integer labels 0, 1, ...; "
                f"got dtype {np.asarray(param_map.instrument).dtype} (map "
                f"names to integers with np.unique(names, "
                f"return_inverse=True)[1])")
        self._metal_inst = (mx.zeros((self.n_data,), dtype=mx.int32)
                            if param_map.instrument is None
                            else mx.array(np.asarray(param_map.instrument,
                                                     dtype=np.int32)))
        self.n_distinct_lags = (self.n_data if self._uniq32 is None
                                else int(self._uniq32[0].size))
        self._y32 = mx.array(self._y64.astype(np.float32))
        self._r_ref32 = mx.array((self._yerr64 ** 2).astype(np.float32))
        self._x_mean32 = (None if self._x_mean64 is None
                          else mx.array(self._x_mean64.astype(np.float32)))
        # `noise_fn`'s abscissa: the mean model's own if there is one.
        self._noise_x64 = (self._t64 if self._x_mean64 is None
                           else self._x_mean64)
        self._noise_x32 = mx.array(self._noise_x64.astype(np.float32))
        self._check_mean_fn()
        self._cache_shared_basis()
        self._resolve_channel(channel, held_out)
        self._resolve_held_out(held_out)
        inst = param_map.instrument
        if inst is not None:
            # `mx.take` is silent on an out-of-range label -- it clamps or
            # wraps -- so a typo'd instrument would quietly score against
            # the wrong jitter.  In the kernel it would index the *next
            # chain's* row, or past the buffer on the last chain.
            #
            # Each list is checked on its own.  A single entry is shared by
            # every instrument and is never indexed; a list of several is
            # indexed by the label, so the label must fit *that* list.
            # Checking against the longer of the two (as this did until
            # 2026-11-10) let 2 jitters + 3 offsets with labels 0..2 through,
            # and label 2 then read the next chain's jitter.
            lab = np.asarray(inst)
            if lab.shape != (len(self._y64),):
                raise ValueError(
                    f"param_map.instrument has shape {lab.shape}, expected "
                    f"({len(self._y64)},) -- one label per observation")
            if lab.dtype.kind not in "iu":
                # int32 conversion would truncate 0.9 to 0 before any check
                if (lab.dtype.kind not in "fb"
                        or not np.all(lab == np.round(lab))):
                    raise ValueError(
                        f"param_map.instrument must be integer labels, got "
                        f"dtype {lab.dtype}")
            for what, entries in (("jitter", param_map.jitter),
                                  ("offset", param_map.offset)):
                n_lab = len(entries)
                if n_lab > 1 and (lab.min() < 0 or lab.max() >= n_lab):
                    raise ValueError(
                        f"param_map.instrument labels run "
                        f"{lab.min()}..{lab.max()} but {n_lab} {what}s are "
                        f"declared: with more than one, each label indexes "
                        f"that list (declared: {len(param_map.jitter)} "
                        f"jitter, {len(param_map.offset)} offset)")
        self._inst32 = (None if inst is None
                        else mx.array(np.asarray(inst, dtype=np.int32)))
        self._init_kappa(inst)

        #: float64 host constant ``-1/2 sum log(2 pi yerr^2)``.
        #: Deliberately *outside* the graph: at N = 1e5 and 500 ppm it is
        #: ~7e5, and adding that to an O(1) float32 number would quantise the
        #: answer at 0.06 -- worse than the Metropolis decision scale it is
        #: supposed to preserve.  The hyperparameter-*dependent* part of
        #: log|K| is inside, as ``log(S / yerr^2)``.  Use
        #: :meth:`log_prob_absolute` for parity tests, which must compare
        #: absolute values: a wrong constant is invisible to MCMC.
        self.log_norm_const = float(
            -0.5 * np.sum(np.log(2.0 * np.pi * self._yerr64 ** 2)))

        # A convolved term's kernel is the exponential sum only at lags at
        # or beyond its exposure width.  Inside it the sum is the wrong
        # function, and for a term with a real component the observed
        # matrix goes indefinite (measured min eigenvalue -3.0e-2 at
        # delta = 0.1), which makes the innovation variance negative and
        # the likelihood NaN.  Zero spacing is the case that bites, and
        # this library supports duplicate timestamps -- so the check
        # includes it.  Two instruments observing simultaneously is this
        # same case, not a separate one.
        delta = getattr(kernel_spec, "delta", None)
        if delta is not None and self.n_data > 1:
            gaps = np.diff(self._t64)
            worst = float(gaps.min())
            if worst < delta * (1.0 - 1e-9):
                where = int(np.argmin(gaps))
                raise ValueError(
                    f"{type(kernel_spec).__name__} has an exposure width of "
                    f"{delta:g}, but observations {where} and {where + 1} are "
                    f"{worst:g} apart. Every spacing must be at least the "
                    f"exposure width: inside it the convolved kernel is not "
                    f"the sum of exponentials the state-space form "
                    f"evaluates, and for a real component the covariance "
                    f"goes indefinite. Duplicate timestamps (spacing 0) are "
                    f"the common case -- bin them, or drop the convolution.")

        # A convolved term's matrix functions are series in `(F delta)^2`.
        # The coefficients are positive, `F delta` is not, so far enough out
        # the alternating powers cost float32 digits -- and unlike the
        # amplitude cancellation this replaced, nothing analytic removes it.
        # Refuse beyond the validated range rather than degrade quietly.
        # `||F delta|| > 8` means the exposure is longer than the fastest
        # correlation time, where the process is nearly white over a frame.
        #: spectral ||F delta|| at the reference point, for a convolved term
        #: (`_convolution_takes_sqrt`)
        self._ref_fdelta = None
        if delta is not None:
            ref = np.zeros((1, param_map.n_dim), dtype=np.float64)
            with mx.stream(mx.cpu):
                kp = param_map.kernel_params(mx.array(ref, dtype=mx.float64))
                gens = kernel_spec.term.generator(kp)
                norms = [float(np.max(np.abs(np.asarray(g)))) * delta
                         for g in gens]
                self._ref_fdelta = max(
                    float(np.linalg.norm(np.asarray(g)[0], 2)) * delta
                    for g in gens)
                probe = [np.asarray(x) for x in kernel_spec.p_inf_blocks(kp)]
                corr = kernel_spec.diag_correction(kp)
                if corr is not None:
                    probe.append(np.asarray(corr))
            worst_fd = max(norms)
            if worst_fd > terms.MAX_FDELTA:
                raise ValueError(
                    f"{type(kernel_spec).__name__} has ||F delta|| = "
                    f"{worst_fd:.3g} at the parameter map's reference point, "
                    f"above the validated {terms.MAX_FDELTA:g}. The "
                    f"convolution's matrix functions are series in "
                    f"(F delta)^2 and lose float32 digits beyond it. The "
                    f"exposure width is then longer than the kernel's "
                    f"fastest correlation time, so the process is nearly "
                    f"white across one frame -- model it as white noise, or "
                    f"bin.")
            if not all(np.all(np.isfinite(x)) for x in probe):
                raise ValueError(
                    f"{type(kernel_spec).__name__} is not finite at the "
                    f"parameter map's reference point "
                    f"({np.asarray(kp)[0].tolist()}).")

        #: Whether the term wants a stationary covariance other than `I`.
        #: Structural, so it is settled once here: every term but a
        #: convolved one returns `None`, and asking per evaluation would
        #: cost a second `kernel_params` on the hot path for nothing.
        with mx.stream(mx.cpu):
            self._has_p_inf = kernel_spec.p_inf_blocks(
                param_map.kernel_params(
                    mx.zeros((1, param_map.n_dim), dtype=mx.float64))
            ) is not None
        #: Whether the state-space form is only *formally* Gaussian, which is
        #: exactly when ``P_inf`` is not the identity: a convolved term.  Its
        #: ``Q`` can be indefinite for ordinary parameters and the algebra
        #: is still exact, so long as nothing assumes positivity: on this
        #: path the variance clamps are dropped and the block composition
        #: uses a direct inverse instead of a Cholesky factor.  See
        #: `elements.combine`.  Every other term is untouched.
        self._formal = self._has_p_inf
        if self._formal:
            # its lag table in float64: see _Float64FrontEnd
            self.term = _Float64FrontEnd(self.term)
        sqrt_ok = (not self._formal
                   or _convolution_takes_sqrt(self.term._term.term,
                                              self._ref_fdelta))
        if self.policy.metal_boundary == "sqrt" and not sqrt_ok:
            raise ValueError(
                "GPPolicy(metal_boundary='sqrt') cannot serve this convolved "
                "term: the square-root boundary clamps its (formally "
                "indefinite) Q, which is measured safe only for SHOTerm "
                "and RotationTerm members -- a RealTerm's exposure "
                "correction drives the leaf's white noise below zero, and "
                "a Matern term's value comes out wrong by up to several "
                "log-units -- and only up to ||F delta|| = "
                f"{_SQRT_FDELTA:g} at the reference point (here "
                f"{self._ref_fdelta:.3g}).  Use None (which picks 'dense' "
                "here) or 'dense'")
        #: the kernel's block boundary; see GPPolicy.metal_boundary
        self._metal_boundary = (self.policy.metal_boundary
                                or ("sqrt" if sqrt_ok else "dense"))

        if self._multi:
            lag = self._channel_rows(lag)
        self._lag_np = lag
        # Assigning `metal_block` (a property) builds the kernel's slot map
        # from it, so the map can never disagree with the launch.  Stage R2
        # showed what a stale map does: a correct value with a gradient
        # wrong by 2.6x, or a read past the end of the block table that
        # hangs the process at 0% CPU.
        if self._may_use_metal() and self.policy.metal_block is not None:
            cap = _MAX_METAL_BLOCK.get(kernel_spec.n_state,
                                       _MAX_METAL_BLOCK_HI_M)
            if int(self.policy.metal_block) > cap:
                # Allowed -- one long block is a real option, e.g. on a
                # quiet machine -- but it is the GPU watchdog's trigger:
                # say so once, here, rather than let a long run die.
                warnings.warn(
                    f"metal_block = {self.policy.metal_block} exceeds the "
                    f"automatic cap of {cap} at m = {kernel_spec.n_state}: "
                    f"threads that long can be killed by the GPU watchdog "
                    f"('Impacting Interactivity') while the display is in "
                    f"use.  See likelihood._MAX_METAL_BLOCK.")
        self.metal_block = (self.policy.metal_block
                            if self.policy.metal_block is not None
                            else _auto_metal_block(
                                self.n_data, kernel_spec.n_state,
                                self._metal_n_rows))

        # Decided once, not per call: whether the fused kernel can serve this
        # problem, and the gradient guard that wraps whichever path does.
        self._metal_ok, self._metal_why = self.metal_eligible()
        if self.policy.metal is None:
            _notice_metal_choice(self._metal_ok, self._metal_why)
        if self._held is not None and not self._metal_ok:
            self._warn_masked_on_mlx()
        #: a multi-output fit with tied samples on the MLX path, whose
        #: float32 error follows `_tie_kappa` (refused past
        #: `_MLX_TIED_KAPPA_MAX`)
        self._tied_mlx = bool(self._multi and not self._metal_ok
                              and np.any(self._dt64[1:] == 0.0))
        if self._tied_mlx:
            warnings.warn(
                "a MultiOutput fit with simultaneous samples on the MLX path "
                f"({self._metal_why}): its float32 value is inaccurate there "
                "-- measured up to 16 log-units at sigma/yerr = 100 and "
                "thousands beyond (docs/float32.md, section 6) -- so chains "
                f"with k(0)/r above {_MLX_TIED_KAPPA_MAX:g} are refused.  "
                "The fused kernel has no such limit: keep the stacked state "
                "at m <= 6.", RuntimeWarning, stacklevel=2)
        if self.policy.metal is True and not self._metal_ok:
            # Asking for the kernel and silently getting the MLX path is a
            # 40x performance surprise with no signal.  Say so once, here,
            # rather than leaving the user to infer it from the wall clock.
            warnings.warn(
                f"GPPolicy(metal=True) cannot be honoured: {self._metal_why}. "
                "Falling back to the MLX path, which is correct but ~40x "
                "slower. Call metal_eligible() to check in advance.",
                RuntimeWarning, stacklevel=2)
        self._guard = self._build_guard()

    def _distinct_lags(self, dtype, dt64=None):
        """(values, inverse index) for the lags as seen in ``dtype``, or None.

        Reuse only pays once the saving is at least 4x; below that the gather
        costs more than the transcendentals it avoids.  ``dt64`` replaces
        the data's own lags (the held-out evaluation's S lags).
        """
        lags = (self._dt64 if dt64 is None else dt64).astype(dtype)
        uniq, inv = np.unique(lags, return_inverse=True)
        if uniq.size * 4 > lags.size:
            return None
        mxd = mx.float32 if dtype is np.float32 else mx.float64
        return (mx.array(uniq, dtype=mxd), mx.array(inv.astype(np.int32)))

    # -- shared machinery -------------------------------------------------

    def _matrices_fn(self, kp, dt, uniq):
        """Return ``get(s, e) -> (phi, q, h)`` for a block, reusing cadences.

        ``Phi`` and ``Q`` depend on the parameters and on ``dt`` -- and ``dt``
        is *data*, which for real photometry takes a handful of distinct
        values (one cadence, plus one per gap).  Evaluating the propagator's
        transcendentals and series once per distinct lag instead of once per
        point turns the term matrices from a third of the runtime into a
        gather.  Measured: at 1024 chains x N = 1e4 the term matrices cost
        96 ms of a 285 ms eager evaluation on *randomly* sampled times (9999
        distinct lags, the worst case); on a regular cadence there are two.

        Falls back to the direct route when the lags really are all distinct,
        because then the gather is pure overhead.
        """
        get = (self.term.matrices_blocks if self.blocked
               else self.term.matrices)
        if uniq is None:
            return lambda s, e: get(kp, dt[s:e])
        dt_u, inv = uniq
        phi_u, q_u, h = get(kp, dt_u)
        if self.blocked:
            return lambda s, e: ([mx.take(b, inv[s:e], axis=1) for b in phi_u],
                                 [mx.take(b, inv[s:e], axis=1) for b in q_u], h)
        return lambda s, e: (mx.take(phi_u, inv[s:e], axis=1),
                             mx.take(q_u, inv[s:e], axis=1), h)

    def leaf_inputs(self, v, dt, y, r_ref, x_mean, idx, s, e, get_mat=None,
                    resid=None):
        """``(phi, q, h, residual, r_var, r_ref, s_floor)`` for one data block.

        Exactly the argument list of :func:`~anvilgp.elements.leaf_elements`
        and :func:`~anvilgp.kalman.sequential_loglike`, so the tree reduction
        and the sequential-filter oracle consume byte-identical inputs and
        any disagreement between them is attributable to the recursion
        alone.  The Metal path does *not* come through here: it builds its
        own lag table, residual and jitter in :meth:`_evaluate_metal`, and
        is tied to this one by the parity tests rather than by sharing the
        tuple.
        """
        pm = self.param_map
        dtype = v.dtype
        n = v.shape[0]
        sub = None if idx is None else idx[s:e]

        if get_mat is None:
            get_mat = self._matrices_fn(pm.kernel_params(v), dt, None)
        phi, q, h = get_mat(s, e)
        if h.ndim == 3:
            # a multi-output term's (n, C, m) table: each datum's row
            h = mx.take(h, self._chan32[s:e], axis=1)
        if s == 0:
            pin = (self._p_inf(pm.kernel_params(v), dtype)
                   if self._has_p_inf else None)
            phi, q = first_point(phi, q, dtype, pin)

        if resid is not None:          # `_marginal`'s combinations
            r = resid[:, s:e]
        else:
            r = mx.broadcast_to(y[s:e], (n, e - s))
            if self.mean_fn is not None and pm.mean is not None:
                r = r - self.mean_fn(v[:, pm.mean], x_mean[..., s:e])
            off = pm.offsets(v, sub)
            if off is not None:
                r = r - off

        r_ref = r_ref[s:e]
        jit2 = (self._noise_extra(v, r_ref, s, e) if self.noise_fn is not None
                else pm.jitter_var(v, sub))
        # A convolved term is not a sum of exponentials below its exposure
        # width, and the difference at zero lag is a constant on the
        # diagonal.  It is a function of the sampled parameters, so it goes
        # here rather than into `r_ref`, and MLX differentiates it.
        corr = self.term.diag_correction(pm.kernel_params(v))
        if corr is not None:
            jit2 = corr if jit2 is None else jit2 + corr
        r_var = r_ref if jit2 is None else r_ref + jit2
        r_var = mx.broadcast_to(r_var, r.shape)
        s_floor = self.policy.s_floor_rel * r_ref
        return phi, q, h, r, r_var, r_ref, s_floor

    def _noise_extra(self, v: mx.array, r_ref: mx.array, s: int,
                     e: int) -> mx.array:
        """``noise_fn``'s variance minus ``r_ref`` over data ``[s, e)``,
        ``(n_chains, e - s)``: the part the likelihood adds to the
        reference variance, as it adds a jitter."""
        from .noise import NoiseData
        pm = self.param_map
        vn = v[:, pm.noise] if pm.noise is not None else v[:, :0]
        x = (self._noise_x32 if v.dtype == mx.float32
             else mx.array(self._noise_x64, dtype=v.dtype))
        inst = None if self._inst32 is None else self._inst32[s:e]
        var = self.noise_fn(vn, NoiseData(mx.sqrt(r_ref), x[..., s:e], inst))
        return mx.broadcast_to(var, (v.shape[0], e - s)) - r_ref

    @property
    def metal_block(self) -> int:
        """Observations condensed per kernel thread.

        Assigning it rebuilds the backward kernel's slot map, which is
        indexed by block and so is only valid for the block length it was
        built with.  Stage R2 of the lag-buffer work found that mutating
        this attribute on a built instance left the map stale: the value
        stayed correct (the forward never reads the map) while the gradient
        came back wrong by 2.6x at one setting, exactly right by scheduling
        luck at another, and at a third the kernel read past the end of
        the block table and parked the process at 0% CPU indefinitely.
        """
        return self._metal_block

    @metal_block.setter
    def metal_block(self, blk) -> None:
        blk = int(blk)
        if blk < 1:
            raise ValueError(f"metal_block must be >= 1, got {blk}")
        self._metal_block = blk
        self._build_slot_map()

    def _build_slot_map(self) -> None:
        """Per-(block, lag) slot map and fold plan for ``self.metal_block``.

        Only the Metal backward reads this, so it is skipped when the
        policy does not ask for the kernel: at N = 1e5 it is an
        ``np.unique`` over 1e5 keys plus an argsort and three device
        arrays, paid by every float64-only or MLX-path instance, and
        `error_scaling.py`-style sweeps build many.  The setter still
        rebuilds on every assignment, so the never-stale property holds.
        """
        if not self._may_use_metal() or self._held is not None:
            # Deferred, not skipped: `_evaluate_metal` rebuilds on first
            # use, so flipping `policy.metal` after construction still
            # works.  `_slot_map_blk` stays unset so the launch guard
            # cannot mistake a deferred map for a stale one.  A held-out
            # instance never reads this map: its kernel path builds its
            # own, for its placed blocks (`_masked_metal_layout`).
            self._metal_slot_id = self._metal_slot_start = None
            self._metal_slot_lag = self._metal_fold_plan = None
            self._slot_map_blk = None
            self.n_metal_slots = 0
            return

        sid, sstart, slag = _slot_map(self._lag_np, self._metal_block)
        #: the block length this map was built for.  Comparing block
        #: *counts* is not enough: 512 and 600 both give 2 blocks at
        #: N = 1000, so a bypassed change between them passed the guard
        #: and misattributed adjoints with the value still exact.
        self._slot_map_blk = int(self._metal_block)
        self._metal_slot_id = mx.array(sid)
        self._metal_slot_start = mx.array(sstart)
        self._metal_slot_lag = mx.array(slag)
        # Row count from the table itself, not `lag.max() + 1`: the two
        # differ at N = 1, where the table still has its constant row 0
        # and one lag row but every observation is lag 0 (stage R2).
        n_lags = self._metal_n_rows + 1
        kind, plan = _lag_fold_plan(slag, n_lags)
        self._metal_fold_plan = _fold_plan_mx(kind, plan)
        #: slots the backward's adjoint buffer actually needs, as against
        #: ``n_blocks x n_distinct_lags`` if every block used every lag.
        #: Equal on a regular cadence; ~1/13 of it when every timestamp
        #: spacing is distinct at 13 blocks.
        self.n_metal_slots = int(slag.size)

    #: held-out windows past which the MLX path's gradient is warned
    #: about: its graph grows with every segment, and Metal's resource
    #: limit (499000 live buffers) ended the process at 150 windows of a
    #: convolved term at N = 6000, 64 chains; 80 survived, in 13 s.
    _MLX_MASK_WINDOWS = 64

    def _warn_masked_on_mlx(self) -> None:
        """A held-out fit that is not on the kernel: say what that costs,
        at construction.  Speed is in the path notice already; these are
        the two things it does not say (2026-11-10 review)."""
        n_seg = len(self._held["bounds"])
        if not self._formal:
            warnings.warn(
                "held_out on the MLX path: its float32 value is less "
                "accurate than the unmasked MLX path's.  Measured on a "
                "four-SHO sum (m = 8), 96 draws within two prior sd: 1-2 "
                "more than a log-unit from float64 (worst 2.5) and 3-8 "
                "past 0.1, against none and 2 unmasked.  Check with "
                "anvil.validate_precision, or keep the term within the "
                "kernel's state budget.", RuntimeWarning, stacklevel=4)
        if n_seg > self._MLX_MASK_WINDOWS:
            warnings.warn(
                f"held_out leaves {n_seg} kept segments on the MLX path, "
                f"whose gradient graph grows with each: past about "
                f"{self._MLX_MASK_WINDOWS} it takes tens of seconds, and "
                f"at 150 it exhausted Metal's resource limit and ended the "
                f"process (N = 6000, 64 chains).  The value alone is "
                f"unaffected; use a gradient-free sampler, fewer windows, "
                f"or a term the kernel serves.", RuntimeWarning, stacklevel=4)

    def __deepcopy__(self, memo):
        """A copy without the cached front-end functions, which are
        `mx.custom_function` objects (not copyable) built on first use by
        a call large enough to chunk; the copy rebuilds its own.  Its
        gradient guard is rebuilt too: `deepcopy` copies a function by
        reference, and the guard closes over the instance, so the copy
        would have evaluated through the original."""
        import copy
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        skip = ("_metal_matrices_fn", "_masked_matrices_fn", "_guard")
        for key, val in self.__dict__.items():
            new.__dict__[key] = (None if key in skip
                                 else copy.deepcopy(val, memo))
        new._guard = new._build_guard()
        return new

    def _may_use_metal(self) -> bool:
        """Whether this instance can end up on the kernel: asked for, or
        left to the default with a state dimension the kernel holds."""
        from .metal import MAX_STATE
        if self.policy.metal is None:
            return self.term.n_state <= MAX_STATE
        return bool(self.policy.metal)

    def metal_eligible(self) -> tuple[bool, str]:
        """Whether the fused kernel can serve this problem, and why not."""
        from .metal import MAX_STATE, metal_available
        if self.policy.metal is False:
            return False, "GPPolicy.metal is off"

        if self.term.n_state > MAX_STATE:
            return False, (f"m = {self.term.n_state} exceeds the kernel's "
                           f"register budget (max {MAX_STATE})")
        if len(self.param_map.jitter) > 1 and self.param_map.instrument is None:
            return False, ("per-instrument jitter needs "
                           "param_map.instrument to say which datum is which")
        if self._held is not None and self.term.reversal_signs() is None:
            return False, ("a held-out mask needs the term's time reversal "
                           "(Term.reversal_signs), which "
                           + ("a convolved term does not have"
                              if self._formal else
                              f"{type(self.term).__name__} does not declare")
                           + "; a masked fit runs at the MLX path's speed "
                           "(roughly 10-30x the kernel's)")
        if not metal_available():
            return False, "mx.fast.metal_kernel is unavailable here"
        return True, ""

    def _p_inf(self, kp: mx.array, dtype, dense: bool = False):
        """The term's stationary covariance, or ``None`` for the identity.

        ``None`` is the fast path and the common one: every term but
        :class:`~anvilgp.terms.TermConvolution` keeps ``P_inf = I``, and then
        row 0 of the lag table is a constant that needs no per-chain array.

        ``dense`` assembles the blocks into one ``m x m`` matrix, which is
        what the Metal kernel's table row and the unblocked leaves want; the
        blocked leaves take the list.
        """
        blocks = self.term.p_inf_blocks(kp)
        if blocks is None:
            return None
        blocks = [b.astype(dtype) for b in blocks]
        if dense or not self.blocked:
            return _block_diag(*blocks) if len(blocks) > 1 else blocks[0]
        return blocks

    def _metal_front_end(self, v: mx.array, uniq=None):
        """``(Phi table, Q table, h, Q)``: the kernel's lag tables
        (`_metal_tables`) and ``Q`` at the distinct lags, for `kappa`.

        When the table is large enough for `_metal_matrices` to chunk, the
        tables come from it directly, row 0 and all.  On an all-distinct
        cadence the term algebra, not the kernels, is the value's peak:
        at N = 20000 x 1024 chains (SHO, a 313 MiB table) `Term.matrices`
        peaked at 7.5 tables to return two, prepending row 0 made it 9.0,
        and every kernel after that added 0.2 (2026-11-11).
        """
        if self._multi:
            return self._channel_front_end(v)
        tabs = self._metal_matrices(v, uniq, tables=True)
        if len(tabs) == 4:
            return tabs
        phi, q, h = tabs
        return (*self._metal_tables(v, phi, q), h, q)

    def _channel_rows(self, lag):
        """A multi-output term's kernel lag index: one row per distinct
        (lag, previous channel, channel), row 0 still the first point's.
        Sets the row tables `_channel_front_end` builds from."""
        ch = self._chan_np.astype(np.int64)
        nc = self.term.n_channels
        n_lag = self._metal_n_rows + 1            # the lag table's rows
        key = (lag.astype(np.int64) * nc + np.roll(ch, 1)) * nc + ch
        key[0] = -1
        uk, inv = np.unique(key[1:], return_inverse=True)
        rows = np.concatenate([[0], inv.astype(np.int32) + 1]).astype(np.int32)
        #: per row: its lag (0-based into the distinct lags), the previous
        #: datum's channel and its own
        self._row_lag = mx.array((uk // (nc * nc) - 1).astype(np.int32))
        self._row_prev = mx.array(((uk // nc) % nc).astype(np.int32))
        self._row_chan = mx.array((uk % nc).astype(np.int32))
        assert np.all(uk // (nc * nc) >= 1) and np.all(uk // (nc * nc) < n_lag)
        self._metal_n_rows = int(uk.size)
        self._metal_lag = mx.array(rows)
        #: the first datum's channel: row 0's stationary covariance is its
        #: frame's (`_channel_front_end`)
        self._chan0 = int(ch[0])
        return rows

    def _channel_frames(self, htab):
        """``(M, s)`` for a multi-output term's ``(n, C, m)`` table: an
        orthogonal ``M_c`` and scale ``s_c`` per channel with ``h_ref M_c =
        h_c / s_c``, so the state ``x' = s_c M_c x`` is observed by the
        reference channel's ``h``.  ``M_c`` is the rotation
        in the plane of ``h_ref`` and ``h_c`` that takes one direction to
        the other, ``s_c`` signed so the angle is at most 90 degrees: the
        rotation ``I + K + K^2 / (1 + cos)`` (``K = w u^T - u w^T``) then
        never nears its pole, and is the identity on the reference channel
        and wherever ``h_c`` is a positive multiple of ``h_ref``.  Exact:
        any invertible change of state basis is, and this one is a
        rotation times a scalar, so it costs float32 nothing.  A channel
        whose ``h`` vanishes (no process of its own, loading 0) is floored
        at 1e-12 of the reference's norm."""
        dtype = htab.dtype
        m = htab.shape[-1]
        h0 = htab[:, self.term.ref_channel]                    # (n, m)
        n0 = mx.sqrt(mx.sum(h0 * h0, -1, keepdims=True))       # (n, 1)
        u = (h0 / n0)[:, None, :]                              # (n, 1, m)
        nc_ = mx.sqrt(mx.sum(htab * htab, -1))                 # (n, C)
        live = nc_ > 1e-12 * n0
        nc_ = mx.where(live, nc_, 1e-12 * n0)
        w = mx.where(live[..., None], htab / nc_[..., None], u)
        cos = mx.sum(u * w, -1)                                # (n, C)
        sign = mx.where(cos < 0, -1.0, 1.0).astype(dtype)
        w = w * sign[..., None]
        cos = cos * sign
        # K^2 = cos (w u^T + u w^T) - u u^T - w w^T for unit u, w: outer
        # products only, which `mx.compile` fuses (a batched matmul of
        # 2 x 2 blocks is a launch of its own)
        wu = w[..., :, None] * u[..., None, :]
        uw = u[..., :, None] * w[..., None, :]
        uu = u[..., :, None] * u[..., None, :]
        ww = w[..., :, None] * w[..., None, :]
        c_ = cos[..., None, None]
        rot = (mx.eye(m, dtype=dtype) + wu - uw
               + (c_ * (wu + uw) - uu - ww) / (1.0 + c_))       # takes u to w
        return mx.swapaxes(rot, -1, -2), sign * nc_ / n0

    def _channel_front_end(self, v):
        """`_metal_front_end` for a multi-output term: the kernel's tables
        in each datum's channel frame ``x' = s_c M_c x``
        (`_channel_frames`), row ``k`` being ``(s_c / s_c') M_c Phi(lag)
        M_c'^T`` and ``s_c^2 M_c Q(lag) M_c^T`` for its (lag, previous
        channel c', channel c), and row 0's stationary covariance ``s^2 I``
        in the first datum's frame.  ``h`` is the reference channel's, and
        the residual, noise and columns are untouched, so the kernel sees a
        single-output problem.  Returns ``(Phi table, Q table, h, (Q, h
        table))``: the last for `kappa`, ``Q`` at the distinct lags and the
        channels' own ``h``."""
        phi_u, q_u, htab = self._metal_matrices(v, None, tables=False)
        rot, s = self._channel_frames(htab)
        n, m, dtype = v.shape[0], self.term.n_state, v.dtype
        mc = mx.take(rot, self._row_chan, axis=1)              # (n, R, m, m)
        mp = mx.take(rot, self._row_prev, axis=1)
        ph = mx.take(phi_u, self._row_lag, axis=1)
        qq = mx.take(q_u, self._row_lag, axis=1)
        sc = mx.take(s, self._row_chan, axis=1)[..., None, None]
        sp = mx.take(s, self._row_prev, axis=1)[..., None, None]
        mct = mx.swapaxes(mc, -1, -2)
        pt = mx.concatenate([mx.zeros((n, 1, m, m), dtype=dtype),
                             (sc / sp) * _mm(_mm(mc, ph),
                                             mx.swapaxes(mp, -1, -2))],
                            axis=1)
        qr = (sc * sc) * _mm(_mm(mc, qq), mct)
        qr = 0.5 * (qr + mx.swapaxes(qr, -1, -2))
        s0 = s[:, self._chan0][:, None, None, None]
        qt = mx.concatenate([(s0 * s0) * mx.eye(m, dtype=dtype), qr], axis=1)
        return pt, qt, htab[:, self.term.ref_channel], (q_u, htab)

    def _metal_matrices(self, v: mx.array, uniq=None, tables=False):
        """``(Phi, Q, h)`` for the lag table, with a chunked backward.
        ``uniq`` replaces the data's own table (the held-out path's S lags,
        `_masked_metal_layout`), with its own cached custom function.

        ``tables``: when chunked, return `_metal_front_end`'s four instead,
        with the *forward* chunked too.  Each chunk's ``Phi`` and ``Q`` are
        stacked into one array, so a chunk's shared intermediates are freed
        before the next chunk is built, and the tables are concatenated
        from the chunks with row 0 as one more piece -- no second copy.
        Same N = 20000 x 1024 case, front end alone, compiled: 9.9 -> 6.3
        tables of peak and 61.8 -> 39.7 ms at 64 chunks (SHO); SHO + SHO at
        32, 8.0 -> 5.1 and 196 -> 180 ms.  The values are bit-identical.
        What is left above the four tables the pieces and their
        concatenation need is Metal's command-buffer batching, which holds
        freed buffers until the batch commits: ``MLX_MAX_OPS_PER_BUFFER=5``
        in the environment gave 4.6 tables at the same speed.

        The value is exactly :meth:`Term.matrices`; only the *backward* is
        different, and only when the lag table is large.  MLX retains every
        intermediate of the term algebra at full table size, so its
        backward costs ~25-47x the table -- 0.009 GiB on a regular cadence
        and **75 GiB** at 1024 chains x N = 1e5 when every timestamp
        spacing is distinct, which is what made the kernel gradient
        unusable there rather than the per-lag adjoint buffer it was first
        blamed on.  Splitting the backward over the lag axis bounds it:
        each chunk builds, differentiates and frees its own slice.

        ``mx.checkpoint`` was tried first and does nothing here (identical
        peak to three decimals at every size).

        **``h`` does not depend on the lag.** Its cotangent is therefore
        charged to the first chunk only; charging it to every chunk
        multiplies that part of the gradient by the chunk count, an error
        large enough to see (9e-2 relative) and small enough to mistake for
        conditioning.  Pinned by
        ``tests/test_metal.py::test_the_chunked_front_end_charges_h_once``.
        """
        term = self.term
        own = uniq is None
        if own:
            uniq = self._metal_uniq_dt
        kp = self.param_map.kernel_params
        n_chunk = _front_end_chunks(v.shape[0], uniq.shape[0], term.n_state)
        if n_chunk <= 1:
            return term.matrices(kp(v), uniq)
        m, dtype = term.n_state, v.dtype
        # A few chunks' pieces and transients are no smaller than the
        # whole (6 chunks: 638 -> 718 MiB on the value), so the forward is
        # chunked only where the table is large.
        tables = tables and n_chunk >= _FRONT_END_FWD_MIN_CHUNKS

        # The chunk geometry depends only on (n_chains, n_lags, m), all
        # fixed for an instance after the first call, so build the
        # custom_function once: it is on the hot path (one or two per MCMC
        # step) and a fresh primitive each time defeats any graph-level
        # caching keyed on identity.  Same pattern as
        # `metal._bwd_ckpt_kernels`.
        attr = "_metal_matrices_fn" if own else "_masked_matrices_fn"
        cached = getattr(self, attr, None)
        key = (v.shape[0], n_chunk, bool(tables), dtype)

        def out(res):
            # ``Q`` at the distinct lags is a view of its table
            return (*res, res[1][:, 1:]) if tables else res
        if cached is not None and cached[0] == key:
            return out(cached[1](v))

        n_lags = uniq.shape[0]
        step = -(-n_lags // n_chunk)
        off = 1 if tables else 0

        def p_inf(w):
            return self._p_inf(kp(w), dtype, dense=True)

        @mx.custom_function
        def core(vv):
            if not tables:
                return term.matrices(kp(vv), uniq)
            k_ = kp(vv)
            n = vv.shape[0]
            parts, h = [], None
            # Not the backward's chunks: `mx.compile` merges a forward
            # chunk with the identical forward inside the backward's
            # `mx.vjp` of the same slice, which keeps every chunk's
            # intermediates alive from here to the backward -- the peak
            # the chunking exists to prevent (value + gradient 3.7 ->
            # 14.5 GiB at N = 20000 x 1024 chains with equal steps, 3.6
            # with these).
            for lo in range(0, n_lags, step + 1):
                ph, q, hh = term.matrices(k_, uniq[lo:lo + step + 1])
                h = hh if h is None else h
                parts.append(mx.stack([ph, q], axis=0))
            # row 0 as `_metal_tables` has it
            pin = p_inf(vv) if self._has_p_inf else None
            q0 = (mx.broadcast_to(mx.eye(m, dtype=dtype), (n, 1, m, m))
                  if pin is None else pin[:, None, :, :])
            return (mx.concatenate([mx.zeros((n, 1, m, m), dtype=dtype)]
                                   + [x[0] for x in parts], axis=1),
                    mx.concatenate([q0] + [x[1] for x in parts], axis=1), h)

        @core.vjp
        def _core_vjp(primals, cotangents, outputs):
            # one input, so MLX hands the array itself rather than a
            # one-tuple -- `primals[0]` would silently take its first row.
            vv = primals[0] if isinstance(primals, (list, tuple)) else primals
            c_phi, c_q, c_h = cotangents
            z_h = mx.zeros_like(c_h)
            acc = []
            for i, lo in enumerate(range(0, n_lags, step)):
                hi = min(lo + step, n_lags)
                du = uniq[lo:hi]

                def part(w, du=du):
                    return term.matrices(kp(w), du)

                g = mx.vjp(part, [vv],
                           [c_phi[:, off + lo:off + hi],
                            c_q[:, off + lo:off + hi],
                            c_h if i == 0 else z_h])[1][0]
                # Deliberately no `mx.eval(g)` here.  Forcing each chunk to
                # complete looks like the way to free it and does the
                # opposite: it materialises the upstream graph -- the
                # backward kernel and its per-lag slab -- and pins it for
                # the whole loop, measured 3.6x *worse* than not chunking
                # at all (7.76 GiB against 2.17).  Left lazy, MLX frees
                # each chunk's intermediates as the sum is built: 0.97 GiB.
                acc.append(g)
            if tables and self._has_p_inf:   # row 0 of Q is the term's
                acc.append(mx.vjp(p_inf, [vv], [c_q[:, 0]])[1][0])
            # Stacked and summed, not a running ``acc + g``: `mx.compile`
            # fuses a chain of adds into one kernel, and past ~31 chunks
            # that kernel has more arguments than Metal allows ("Too many
            # inputs/outputs fused"; SHO + SHO at N = 20000 x 1024 chains
            # is 236 chunks).
            return mx.sum(mx.stack(acc, axis=0), axis=0)

        setattr(self, attr, (key, core))
        return out(core(v))

    def _evaluate_metal(self, v: mx.array, resid: mx.array | None = None):
        """Design C: one kernel condenses the blocks, a second folds them.

        The whole thing sits behind :func:`anvilgp.metal.scan_loglike`'s
        ``custom_function``, whose VJP runs the backward kernels, so this
        path is differentiable (M4).  Returns ``(log L, (Q, h))``: the lag
        table goes on to :meth:`kappa`.
        """
        from .metal import scan_loglike
        if self._held is not None:
            return self._evaluate_metal_masked(v, resid)
        pt, qt, h, r, jit2, q = self._metal_inputs(v, resid)
        # scan_loglike, not scan_blocks + tree_reduce here: the
        # differentiation boundary has to enclose the reduction so the
        # custom function's output is one scalar per chain.  See its
        # docstring.
        out = scan_loglike(pt, qt, self._metal_lag, self._metal_inst, h, r,
                           self._r_ref32,
                           jit2, self.policy.s_floor_rel, self.metal_block,
                           slots=(self._metal_slot_id,
                                  self._metal_slot_start,
                                  self.n_metal_slots,
                                  self._metal_fold_plan),
                           formal=self._formal,
                           boundary=self._metal_boundary,
                           ckpt=self.policy.forward_checkpoints)
        return out, (q if self._multi else (q, h))

    def _check_mean_fn(self):
        """One two-chain call of ``mean_fn`` at construction, for its type
        and shape only (its value at ``v_mean = 0`` need not be physical).
        A wrong shape used to surface at the first evaluation as an MLX
        ``swapaxes`` or broadcast error with no mention of the mean
        model."""
        pm = self.param_map
        if self.mean_fn is None or pm.mean is None:
            return
        n_mean = len(range(pm.n_dim)[pm.mean])
        with mx.stream(mx.cpu):
            out = self.mean_fn(
                mx.zeros((2, n_mean), dtype=mx.float64),
                None if self._x_mean64 is None
                else mx.array(self._x_mean64, dtype=mx.float64))
        if not isinstance(out, mx.array):
            raise TypeError(
                f"mean_fn must return an mx.array built from its arguments, "
                f"got {type(out).__name__}")
        if tuple(out.shape) != (2, self.n_data):
            raise ValueError(
                f"mean_fn returned shape {tuple(out.shape)} for 2 chains; "
                f"it must be (n_chains, {self.n_data}): one row per chain, "
                f"one column per observation")

    def _cache_shared_basis(self):
        """A ``linear_basis`` shared by every chain -- one returning ``(N,
        p)`` -- is a constant, so it is evaluated once, here, in float64
        from the float64 abscissa, and replaced by an orthonormal basis
        ``Q = Phi A`` (``Q^T W Q = I`` under the white-noise weights ``W =
        1 / yerr^2``) that every evaluation, float32 or float64, uses
        instead.

        That is exact: the marginal over ``beta`` is the same model in
        ``gamma = A^-1 beta``, with a Gaussian prior mapped alike (``mu' =
        A^-1 mu``, ``S'^-1 = A^T S^-1 A``) and, under the flat prior, the
        constant ``log|det A|`` added back (``-1/2 log|C|`` moves by it).
        What it buys is conditioning: columns float32 cannot tell apart --
        ``[1, t]`` with raw times, ``1 - rho^2`` from 3.7e-6 (t ~ 3000) to
        1e-11 (a BJD), which float32 refused and before 2026-10-26 got
        silently wrong -- are orthonormal before any float32 arithmetic
        sees them.  A direction the basis does not span (exactly collinear
        columns) becomes an exactly zero column: improper and refused under
        the flat prior, carried by the prior under a Gaussian one, which
        float32 then resolves exactly as it does a zero column.

        Sets ``_basis_q64`` / ``_basis_q32`` (None for a per-chain basis,
        which depends on the chain and is evaluated every time),
        ``_basis_a``, ``_basis_logdet_a`` and the prior in ``gamma``
        (``_prior_mu_eff``, ``_prior_prec_eff``, ``_prior_logdet_eff``)."""
        self._basis_q64 = self._basis_q32 = self._basis_a = None
        self._basis_logdet_a = 0.0
        if self._linear_prior is not None:
            self._prior_mu_eff = self._linear_prior[0]
            self._prior_prec_eff = self._prior_prec
            self._prior_logdet_eff = self._prior_logdet
        if self.linear_basis is None:
            return
        pm = self.param_map
        n_mean = (0 if pm.mean is None
                  else len(range(pm.n_dim)[pm.mean]))
        with mx.stream(mx.cpu):
            phi = self.linear_basis(
                mx.zeros((1, n_mean), dtype=mx.float64),
                mx.array(self._noise_x64, dtype=mx.float64),
                mx.zeros((1, self.n_data), dtype=mx.float64))
            if not isinstance(phi, mx.array):
                raise TypeError(
                    f"linear_basis must return an mx.array built from its "
                    f"arguments, got {type(phi).__name__}")
            shape = tuple(phi.shape)
            ok = (phi.ndim == 2 and shape[0] == self.n_data
                  or phi.ndim == 3 and shape[:2] == (1, self.n_data))
            if not ok or shape[-1] < 1:
                raise ValueError(
                    f"linear_basis returned shape {shape}; it must be "
                    f"({self.n_data}, p) for a basis shared by every chain "
                    f"or (n_chains, {self.n_data}, p) per chain, p >= 1")
            if (self._linear_prior is not None
                    and self._linear_prior[0].size != shape[-1]):
                raise ValueError(
                    f"linear_prior is for {self._linear_prior[0].size} "
                    f"linear parameter(s) but linear_basis has "
                    f"{shape[-1]} column(s)")
            if not bool(mx.all(mx.isfinite(phi))):
                raise ValueError(
                    "linear_basis is not finite at the mean model's zero "
                    "point (v_mean = 0, m0 = 0)")
            if phi.ndim != 2:
                return                        # per chain: evaluated each time
            phi = np.array(phi.astype(mx.float64))
        # Gram-Schmidt, twice per column, of the weighted, column-normalised
        # basis, W^1/2 Phi D^-1 = Q_w R.  R_jj -- the part of column j not in
        # the earlier ones, relative to its own norm -- decides a dead
        # direction, not a singular value against the largest, which a BJD
        # column's 2.5e6 scale swamps.  A dead column gets a zero q_j, so no
        # later column has a component along it (Householder QR gives it an
        # arbitrary direction that later columns do project on, and zeroing
        # it afterwards broke Q = Phi A).  The orthonormal columns come from
        # Q_w directly: no Phi @ A recombination to cancel.
        w = 1.0 / self._yerr64
        d = np.sqrt(np.sum((phi * w[:, None]) ** 2, axis=0))
        d = np.where(d > 0, d, 1.0)
        x = phi * w[:, None] / d[None, :]
        n_col = x.shape[1]
        q_w = np.zeros_like(x)
        r = np.zeros((n_col, n_col))
        live = np.zeros(n_col, dtype=bool)
        for j in range(n_col):
            vj = x[:, j].copy()
            for _ in range(2):                  # reorthogonalised
                cj = q_w[:, :j].T @ vj
                vj -= q_w[:, :j] @ cj
                r[:j, j] += cj
            norm = np.sqrt(vj @ vj)
            live[j] = norm > 1e-12
            r[j, j] = norm if live[j] else 1.0  # any invertible map is exact
            if live[j]:
                q_w[:, j] = vj / norm
        a = np.diag(1.0 / d) @ np.linalg.inv(r)          # A = D^-1 R^-1
        q = q_w / w[:, None]                             # Phi A, Q^T W Q = I
        self._basis_a = a
        self._basis_logdet_a = float(-np.sum(np.log(d))
                                     - np.sum(np.log(np.abs(np.diag(r)))))
        self._basis_q64 = q
        self._basis_q32 = mx.array(q.astype(np.float32))
        if self._linear_prior is not None:
            mu, _ = self._linear_prior
            a_inv = r @ np.diag(d)                     # A^-1 = R D
            self._prior_mu_eff = a_inv @ mu
            self._prior_prec_eff = a.T @ self._prior_prec @ a
            self._prior_logdet_eff = (self._prior_logdet
                                      - 2.0 * self._basis_logdet_a)

    def _resolve_channel(self, channel, held_out) -> None:
        """Validate ``channel`` against a multi-output term; ``_chan32`` is
        each datum's channel, int32, or None for a single-output term."""
        self._chan_np = self._chan32 = None
        if not self._multi:
            if channel is not None:
                raise ValueError(
                    "`channel` labels the data of a multi-output term, but "
                    f"the term is a {type(self.term).__name__}; use "
                    "anvilgp.MultiOutput, or label instruments with "
                    "param_map.instrument")
            return
        if channel is None:
            raise ValueError(
                "a MultiOutput term needs `channel`: one integer label per "
                "datum saying which channel it belongs to")
        lab = np.asarray(channel)
        if lab.shape != (self.n_data,):
            raise ValueError(f"channel has shape {lab.shape}, expected "
                             f"({self.n_data},): one label per datum")
        if lab.dtype.kind not in "iu" and not (
                lab.dtype.kind in "fb" and np.all(lab == np.round(lab))):
            raise ValueError(f"channel must be integer labels, got dtype "
                             f"{lab.dtype}")
        lab = lab.astype(np.int64)
        nc = self.term.n_channels
        if lab.min() < 0 or lab.max() >= nc:
            raise ValueError(
                f"channel labels run {lab.min()}..{lab.max()} but the term "
                f"has {nc} channels (0..{nc - 1})")
        if held_out is not None:
            raise NotImplementedError(
                "held_out with a MultiOutput term is not supported "
                "(docs/multi-output-plan.md)")
        self._chan_np = lab.astype(np.int32)
        self._chan32 = mx.array(self._chan_np)

    def _resolve_held_out(self, held_out) -> None:
        """The fixed partition into S and the held-out M, and what
        `_evaluate_masked` needs of it, host-side: ``self._held`` is None
        without a mask (or with an empty one).

        The S points fall into runs, *segments*, separated by M's windows.
        Each segment is reduced with its first step at lag 0, and the true
        lag into it (``gaps``) is a separate transition.  Each held-out
        point records the segment before and after it (``prev``, ``next``;
        the segment count for none) and its lags to their nearest points
        (``lag_a``, ``lag_b``; 0 for none).  Lags are differences of the
        float64 times, cast after.
        """
        self._held = None
        if held_out is None:
            return
        t = self._t64
        mask = _held_mask(t, held_out)
        if mask.all():
            raise ValueError("held_out holds out every point; at least one "
                             "must condition the GP")
        if not mask.any():
            return
        s_pos, m_pos = np.flatnonzero(~mask), np.flatnonzero(mask)
        n_s = s_pos.size
        first = np.flatnonzero(np.concatenate([[True], np.diff(s_pos) > 1]))
        seg_of = np.cumsum(np.isin(np.arange(n_s), first)) - 1
        t_s = t[s_pos]
        dt_s = np.concatenate([[0.0], np.diff(t_s)])
        gaps = dt_s[first[1:]].copy()
        dt_s[first] = 0.0
        nxt = np.searchsorted(s_pos, m_pos)
        has_next, has_prev = nxt < n_s, nxt > 0
        nx, pv = np.minimum(nxt, n_s - 1), np.maximum(nxt - 1, 0)
        lag_a = np.where(has_prev, t[m_pos] - t_s[pv], 0.0)
        lag_b = np.where(has_next, t_s[nx] - t[m_pos], 0.0)
        i32 = lambda x: mx.array(x.astype(np.int32))      # noqa: E731
        f32 = lambda x: mx.array(x.astype(np.float32))    # noqa: E731
        prev = np.where(has_prev, seg_of[pv], first.size)
        nxt_seg = np.where(has_next, seg_of[nx], first.size)
        # `bounds`, `prev_np` and `next_np` are the one definition of the
        # segments and of each held-out point's neighbours: the MLX path
        # reads them here and the kernel's layout (`_masked_metal_layout`)
        # builds its blocks from them.
        dt_r = np.concatenate([[0.0], dt_s[::-1][:-1]])
        self._held = dict(
            mask=mask, s_pos=i32(s_pos), m_pos=i32(m_pos),
            s_pos_np=s_pos, m_pos_np=m_pos,
            bounds=list(zip(first.tolist(), np.append(first[1:], n_s).tolist())),
            dt_true=np.concatenate([[0.0], np.diff(t_s)]),
            dt64=a64(dt_s), dt32=f32(dt_s),
            uniq64=self._distinct_lags(np.float64, dt_s),
            uniq32=self._distinct_lags(np.float32, dt_s),
            gaps=gaps, gaps32=f32(gaps),
            # S reversed, for the two-filter window step of the MLX and
            # float64 paths: reversed position p is S index n_s - 1 - p,
            # and each reversed segment again starts at lag 0.
            rev_pos=i32(np.arange(n_s)[::-1].copy()),
            dtr64=a64(dt_r), dtr32=f32(dt_r),
            uniqr64=self._distinct_lags(np.float64, dt_r),
            uniqr32=self._distinct_lags(np.float32, dt_r),
            prev_np=prev, next_np=nxt_seg, prev=i32(prev), next=i32(nxt_seg),
            lag_a=lag_a, lag_a32=f32(lag_a), lag_b=lag_b, lag_b32=f32(lag_b))

    #: Tests only: route the held-out window step through MLX ops rather
    #: than its kernel (`metal.window_walk`), to check one against the
    #: other.
    _force_mlx_window = False

    #: The window walk restarts from the edge with a direct propagator
    #: every this many points (`metal.window_walk`'s anchors).  Measured at
    #: N = 2800, 169 points held out (2026-11-07): unanchored, 6.4e-3
    #: log-units of float32 error at sigma = 30 yerr, rho = 30 hr, and 1.75
    #: at sigma = 300 yerr; every 16 points, 7.6e-4 and 0.49 (every point,
    #: 1.8e-3 and 0.32), for 0.2 ms of value + gradient at 1024 chains.
    _walk_anchor = 16

    def _masked_metal_layout(self) -> dict:
        """Host-side layout of the held-out likelihood on the kernel, for
        the current `metal_block`; built on first use.

        The S points are a series of their own (true lags across the
        windows), cut into blocks of at most `metal_block` that also break
        at every window, so each window's edges are block boundaries.  It
        is run forward and, for the information from the right, backward
        (`Term.reversal_signs`): the backward series is S reversed, whose
        lag ``j`` is the forward's lag ``n_s - j``, so one lag table
        serves both.  ``ia``/``ib`` pick each held-out point's left and
        right edge state among the forward and backward blocks' exit
        states, with one slot past the last for "no data on that side"
        (the stationary prior).

        ``walk`` is the window step's layout (`metal.window_walk`): the
        windows (runs of held-out points between the same two segments)
        cut into chunks of `_walk_anchor` points, each chunk's edge blocks
        (-1 for the prior), and each point's table row for the step from
        the previous point (or the left edge) and toward the next (or the
        right edge).  Those lags -- the cadence, mostly -- are added to
        the table, so the walk needs no other propagator.

        A chunk is what the kernel calls a window and gives a thread.
        Both walks restart from the window's edge at an anchor, so with
        the anchors of both on one grid -- a chunk's first point for the
        walk from the left, its last for the walk from the right -- no
        chunk reads another's state, and the walk's sequential depth is
        `_walk_anchor`, not the window's length.  One thread per window
        cost 1.9 us a held-out point at m = 2 and 11.5 at m = 4 whatever
        the chain count: 26 of a 31 ms value for one window of 14,000
        points at m = 2, 161 of 182 ms at m = 4 (2026-11-11).
        """
        hd = self._held
        blk = int(self.metal_block)
        lay = hd.get("metal")
        if lay is not None and lay["blk"] == blk:
            return lay
        n_s = hd["s_pos_np"].size
        bounds = hd["bounds"]
        k = len(bounds)
        s_pos, m_pos = hd["s_pos_np"], hd["m_pos_np"]
        n_m = m_pos.size
        prev, nxt = hd["prev_np"], hd["next_np"]
        # windows: runs of held-out points between the same two segments
        cut = np.flatnonzero((np.diff(prev) != 0) | (np.diff(nxt) != 0)) + 1
        win_start = np.concatenate([[0], cut, [n_m]]).astype(np.int32)
        p_first, p_last = win_start[:-1], win_start[1:] - 1
        t_m = self._t64[m_pos]
        step_f = np.concatenate([[0.0], np.diff(t_m)])
        step_b = np.concatenate([np.diff(t_m), [0.0]])
        # anchors: every `_walk_anchor`-th point from each edge steps from
        # the edge itself (its lag to the edge; 0 from the prior)
        w_of = np.repeat(np.arange(p_first.size), np.diff(win_start))
        pos = np.arange(n_m)
        na = self._walk_anchor
        anc_f = (pos - p_first[w_of]) % na == 0
        anc_b = ((pos - p_first[w_of]) % na == na - 1) | (pos == p_last[w_of])
        # the chunks: from one left anchor to before the next
        ch_start = np.concatenate(
            [np.flatnonzero(anc_f), [n_m]]).astype(np.int32)
        ch_win = w_of[ch_start[:-1]]
        step_f[anc_f] = np.where(prev[anc_f] < k, hd["lag_a"][anc_f], 0.0)
        step_b[anc_b] = np.where(nxt[anc_b] < k, hd["lag_b"][anc_b], 0.0)
        # one table for the scans and the walk; row 0 is the first S
        # point's absent predecessor, as the whole series' table has it
        f32 = np.float32
        uniq = np.unique(np.concatenate(
            [hd["dt_true"], step_f, step_b]).astype(f32))
        row = lambda d: (np.searchsorted(                       # noqa: E731
            uniq, d.astype(f32)) + 1).astype(np.int32)
        lag_f = row(hd["dt_true"])
        lag_f[0] = 0
        lagf_w, lagb_w = row(step_f), row(step_b)
        # The backward series stops where the last window that reads it
        # does.  Its state at a window's right edge comes from the S points
        # after that window, so nothing before the earliest right edge
        # (segment `j_min`'s first point) is ever read: on a transit in
        # the middle of a visit that was 42% of the backward scan, its
        # square-root pass, its r-sensitivities and its backward sweep,
        # all for exits with zero cotangent (2026-11-10 review, E1).  One
        # more point is kept past it, as a block of its own: its entry
        # state *is* the exit the earliest window reads, so the backward
        # direction still needs no replay (`entry_exits`).  A leading
        # window (j_min = 0) reads the whole series, as before; with no
        # right edge at all one point stands in for it, unread.
        right = nxt[nxt < k]
        j_min = int(right.min()) if right.size else k
        if j_min == k:
            n_b, b_segs = 1, [(0, 1)]
        else:
            n_b = n_s - bounds[j_min][0]
            b_segs = [(n_s - e0, n_s - s0) for s0, e0 in bounds[j_min:]][::-1]
            if j_min > 0:
                b_segs.append((n_b, n_b + 1))
                n_b += 1
        lag_b = np.concatenate([[0], lag_f[:0:-1]]).astype(np.int32)[:n_b]

        def place(segs, end):
            starts, last = [], []
            for s0, e0 in segs:
                starts.extend(range(s0, e0, blk))
                last.append(len(starts) - 1)
            return np.array(starts + [end], dtype=np.int32), np.array(last)
        starts_f, last_f = place(bounds, n_s)
        starts_b, last_rev = place(b_segs, n_b)
        # each forward segment's last backward block (0 where it has none:
        # those segments are not a right edge of anything)
        last_b = np.zeros(k, dtype=np.int64)
        if j_min < k:
            last_b[j_min:] = last_rev[:k - j_min][::-1]
        nb_f, nb_b = starts_f.size - 1, starts_b.size - 1
        ia = np.where(hd["prev_np"] < k,
                      last_f[np.minimum(hd["prev_np"], k - 1)], nb_f)
        ib = np.where(hd["next_np"] < k,
                      last_b[np.minimum(hd["next_np"], k - 1)], nb_b)
        rev = np.arange(n_s - 1, -1, -1)[:n_b]
        # the MLX window step's lags to either edge, distinct (float32)
        lag_u, lag_inv = np.unique(np.concatenate(
            [hd["lag_a"], hd["lag_b"]]).astype(np.float32),
            return_inverse=True)
        i32 = lambda x: mx.array(np.asarray(x, dtype=np.int32))  # noqa: E731
        inst = np.array(self._metal_inst)
        rr = self._yerr64 ** 2
        n_lags = int(uniq.size) + 1
        slots = {}
        steps = np.concatenate([lagf_w, lagb_w])
        w_starts = np.concatenate([ch_start, n_m + ch_start[1:]])
        for d, lg, st in (("f", lag_f, starts_f), ("b", lag_b, starts_b),
                          ("w", steps, w_starts)):
            sid, sstart, slag = _slot_map(lg, blk, starts=st)
            kind, plan = _lag_fold_plan(slag, n_lags)
            slots[d] = (mx.array(sid), mx.array(sstart), int(slag.size),
                        _fold_plan_mx(kind, plan))
        # the median cadence's row of this table, for `kappa`
        k_hit = (np.flatnonzero(uniq == f32(self._kappa_dt))
                 if self._kappa_dt is not None else np.zeros(0, int))
        lay = dict(
            kappa_row=int(k_hit[0]) if k_hit.size else None,
            blk=blk, uniq=mx.array(uniq, dtype=mx.float32),
            slots_f=slots["f"], slots_b=slots["b"],
            lag_f=i32(lag_f), lag_b=i32(lag_b),
            starts_f=i32(starts_f), starts_b=i32(starts_b),
            ia=i32(ia), ib=i32(ib), s_pos=i32(s_pos), m_pos=i32(m_pos),
            lag_u=mx.array(lag_u, dtype=mx.float32),
            lag_ia=i32(lag_inv[:n_m]), lag_ib=i32(lag_inv[n_m:]),
            s_rev=i32(s_pos[rev]),
            inst_f=i32(inst[s_pos]), inst_b=i32(inst[s_pos][rev]),
            rref_f=mx.array(rr[s_pos].astype(np.float32)),
            rref_b=mx.array(rr[s_pos][rev].astype(np.float32)),
            rref_m=mx.array(rr[m_pos].astype(np.float32)),
            signs=mx.array(np.array(self.term.reversal_signs(),
                                    dtype=np.float32)))
        p_ok = (prev[p_first] < k, nxt[p_first] < k)
        edge_l = np.where(p_ok[0], last_f[np.minimum(prev[p_first], k - 1)],
                          -1).astype(np.int32)
        edge_r = np.where(p_ok[1], last_b[np.minimum(nxt[p_first], k - 1)],
                          -1).astype(np.int32)
        sid_w, sstart_w = _slot_map(steps, blk, starts=w_starts)[:2]
        # The backward series' exits are its next blocks' entry states,
        # except after its last block, which only a leading window reads.
        lay["entry_exits"] = not bool(np.any(edge_r == nb_b - 1))
        from .metal import WALK_ANCHOR_BIT
        edge_l, edge_r = edge_l[ch_win], edge_r[ch_win]       # per chunk
        lay["walk"] = dict(
            idx=i32(np.concatenate([
                ch_start, edge_l, edge_r,
                np.where(anc_f, lagf_w | WALK_ANCHOR_BIT, lagf_w),
                np.where(anc_b, lagb_w | WALK_ANCHOR_BIT, lagb_w)])),
            slots_packed=i32(np.concatenate([sid_w, sstart_w])),
            edge_l_np=edge_l, edge_r_np=edge_r, n_win=ch_start.size - 1,
            n_m=n_m, signs=lay["signs"], slots=slots["w"])
        hd["metal"] = lay
        return lay

    def _held_out_mean(self, kp, lay, xm_f, xC_f, xm_b, xC_b, tables=None):
        """``h`` of the smoothed state at every held-out point: ``(n_chains,
        n_m, k)`` for exit means ``(n_chains, n_blocks, k, m)``.

        The two-filter form: the forward filter's state at the window's
        left edge, ``N(a, A)`` once predicted to the point, and the
        backward filter's at its right edge, ``N(b, B)`` predicted back to
        it, are both conditionals of a process whose marginal is ``N(0,
        I)``, so the smoothed state is ``N(a, A) N(b, B) / N(0, I)``.  With
        ``G = A + B - A B`` its mean is

            B G^-1 a + A G^-T b,

        with no inverse of ``A`` or ``B`` (both are small where the data
        pin the state), and exact at either extreme: ``B = I, b = 0`` (no
        data to the right) gives ``a``, and ``A = I, a = 0`` gives ``b``.
        Linear in the means, so every column shares ``G``.

        With ``tables`` -- the scans' own ``(Phi table, Q table, h)`` -- in
        float32 on the GPU this is one kernel each way, walking each window
        with the table's propagators (`metal.window_walk`).  The MLX ops
        below are the reference it is tested against (`_force_mlx_window`).

        In the MLX route every product is `linalg.matmul`, never ``@``:
        MLX's batched matmul on (chains x held-out points) 2 x 2 matrices
        measured 10.7 ms a product at 1024 x 398, against 0.43 ms unrolled
        (2026-11-06).  Its propagators come from the distinct lags to
        either edge, gathered.
        """
        from .linalg import inv_logdet_fast, matmul
        if (tables is not None and xm_f.dtype == mx.float32
                and mx.default_device() == mx.gpu
                and not self._force_mlx_window):
            from .metal import window_walk
            pt, qt, h = tables
            return window_walk(xm_f, xC_f, xm_b, xC_b, pt, qt, h, lay["walk"])
        n, m = xm_f.shape[0], self.term.n_state
        sg = lay["signs"]

        def edge(xm, xC, idx):
            zm = mx.zeros((n, 1) + xm.shape[2:], dtype=xm.dtype)
            eye = mx.broadcast_to(mx.eye(m, dtype=xC.dtype), (n, 1, m, m))
            xm = mx.take(mx.concatenate([xm, zm], 1), idx, axis=1)
            xC = mx.take(mx.concatenate([xC, eye], 1), idx, axis=1)
            return mx.swapaxes(xm, -1, -2), xC          # means (n, n_m, m, k)
        ma, pa = edge(xm_f, xC_f, lay["ia"])
        mb, pb = edge(xm_b, xC_b, lay["ib"])
        phi_u, q_u, h = self.term.matrices(kp, lay["lag_u"])
        phi_a, q_a = (mx.take(x, lay["lag_ia"], axis=1) for x in (phi_u, q_u))
        phi_b, q_b = (mx.take(x, lay["lag_ib"], axis=1) for x in (phi_u, q_u))
        tr = lambda x: mx.swapaxes(x, -1, -2)                   # noqa: E731
        big_a = matmul(matmul(phi_a, pa), tr(phi_a)) + q_a
        big_b = ((matmul(matmul(phi_b, pb), tr(phi_b)) + q_b)
                 * (sg[:, None] * sg[None, :]))
        a = matmul(phi_a, ma)
        b = matmul(phi_b, mb) * sg[:, None]
        g_inv, _ = inv_logdet_fast(big_a + big_b - matmul(big_a, big_b))
        mean = (matmul(big_b, matmul(g_inv, a))
                + matmul(big_a, matmul(tr(g_inv), b)))
        return mx.sum(h[:, None, :, None] * mean, axis=-2)

    def _masked_metal_noise(self, lay, jit2):
        """M's white-noise variance ``(n_chains, n_m)`` from the kernel's
        jitter input (`_metal_resid_jit`)."""
        if jit2.ndim == 3:                       # per datum
            extra = mx.swapaxes(mx.take(jit2[..., 0], lay["m_pos"], 0), 0, 1)
            return lay["rref_m"][None, :] + extra
        if jit2.shape[1] == 0:
            return mx.broadcast_to(lay["rref_m"][None, :],
                                   (jit2.shape[0], lay["rref_m"].size))
        return lay["rref_m"][None, :] + jit2[:, :1]

    def _masked_metal_inputs(self, v, resid=None, need_resid=True):
        """Lag tables, ``h``, ``Q``, the time-major residual and jitter, and
        both series' share of the jitter, for the held-out kernel path."""
        lay = self._masked_metal_layout()
        kp = self.param_map.kernel_params(v)
        pt, qt, h, q = self._metal_front_end(v, lay["uniq"])
        r, jit2 = self._metal_resid_jit(v, resid, need_resid)
        if jit2.ndim == 3:
            jf = mx.contiguous(mx.take(jit2, lay["s_pos"], 0))
            jb = mx.contiguous(mx.take(jit2, lay["s_rev"], 0))
        else:
            jf = jb = jit2
        return lay, kp, pt, qt, h, q, r, jit2, jf, jb

    def _masked_sides(self, lay):
        """The two series' kernel inputs for `metal.scan_masked`."""
        return tuple(dict(lag=lay["lag_" + d], inst=lay["inst_" + d],
                          r_ref=lay["rref_" + d], starts=lay["starts_" + d],
                          slots=lay["slots_" + d],
                          entry_exits=d == "b" and lay["entry_exits"])
                     for d in "fb")

    def _evaluate_metal_masked(self, v, resid=None):
        """``log N(r_S; 0, C) + log N(r_M - P r_S; 0, W_M)`` on the kernel,
        value and gradient: S's term and every block's exit state from
        `metal.scan_masked` (forward, and time-reversed), ``P r_S`` from
        the window-edge exits (`_held_out_mean`, by MLX, whose cotangents
        on the exits the scan's VJP carries into the kernels).  Returns
        ``(log L, tables)``, `kappa`'s ``(Q, h, row)`` with the median
        cadence's row of *this* table (None if it has none: `kappa` then
        rebuilds the row, as on the MLX path)."""
        from .metal import scan_masked
        lay, kp, pt, qt, h, q, r, jit2, jf, jb = self._masked_metal_inputs(
            v, resid)
        fwd, bwd = self._masked_sides(lay)
        ell, xm_f, xc_f, xm_b, xc_b = scan_masked(
            pt, qt, h, mx.take(r, lay["s_pos"], 0),
            mx.take(r, lay["s_rev"], 0), jf, jb, fwd, bwd,
            self.policy.s_floor_rel, lay["blk"], boundary=self._metal_boundary,
            ckpt=self.policy.forward_checkpoints)
        pred = self._held_out_mean(kp, lay, xm_f[..., None, :], xc_f,
                                   xm_b[..., None, :], xc_b,
                                   (pt, qt, h))[..., 0]
        d = mx.swapaxes(mx.take(r, lay["m_pos"], 0), 0, 1) - pred
        w_m = self._masked_metal_noise(lay, jit2)
        ell_m = -0.5 * mx.sum(d * d / w_m + mx.log(w_m / lay["rref_m"]), -1)
        return ell + ell_m, self._masked_kappa_tables(lay, q, h)

    @staticmethod
    def _masked_kappa_tables(lay, q, h):
        return None if lay["kappa_row"] is None else (q, h, lay["kappa_row"])

    def _gram_metal_masked(self, v, cols):
        """`_gram_metal` with points held out: ``(ld, Z^T Sigma^-1 Z)``.
        ``Sigma^-1``'s Gram is S's, from the forward multi-column scan
        (`metal.scan_masked_mc`), plus ``D^T W_M^-1 D`` with ``D = Z_M - P
        Z_S``, every column's held-out residual (`_held_out_mean`); ``ld``
        adds M's log-determinant half.  Differentiable as
        `_evaluate_metal_masked`; a shared basis gets no cotangent."""
        from .metal import scan_masked_mc
        lay, kp, pt, qt, h, q, _, jit2, jf, jb = self._masked_metal_inputs(
            v, need_resid=False)
        sp, sr = lay["s_pos"], lay["s_rev"]
        if isinstance(cols, tuple):
            rc, phi = cols
            n = rc.shape[0]
            a = mx.swapaxes(rc, 0, 1)[..., None]                 # (N, n, 1)
            if phi.ndim == 2:                                    # shared
                b = mx.stop_gradient(phi)
                z_m = mx.concatenate(
                    [mx.take(rc, lay["m_pos"], 1)[..., None],
                     mx.broadcast_to(mx.take(b, lay["m_pos"], 0)[None],
                                     (n, lay["m_pos"].size, b.shape[1]))], -1)
            else:
                b = mx.swapaxes(phi, 0, 1)                       # (N, n, p)
                z_m = mx.concatenate(
                    [mx.take(rc, lay["m_pos"], 1)[..., None],
                     mx.take(phi, lay["m_pos"], 1)], -1)
            zf = (mx.take(a, sp, 0), mx.take(b, sp, 0))
            zb = (mx.take(a, sr, 0), mx.take(b, sr, 0))
        else:                                                    # (n, k, N)
            a = mx.transpose(cols, (2, 0, 1))
            zf, zb = mx.take(a, sp, 0), mx.take(a, sr, 0)
            z_m = mx.swapaxes(mx.take(cols, lay["m_pos"], 2), 1, 2)
        fwd, bwd = self._masked_sides(lay)
        ld, g, xm_f, xc_f, xm_b, xc_b = scan_masked_mc(
            pt, qt, h, zf, zb, jf, jb, fwd, bwd, self.policy.s_floor_rel,
            lay["blk"], boundary=self._metal_boundary,
            ckpt=self.policy.forward_checkpoints)
        d = z_m - self._held_out_mean(kp, lay, xm_f, xc_f, xm_b, xc_b,
                                      (pt, qt, h))
        w_m = self._masked_metal_noise(lay, jit2)
        gram = g + mx.swapaxes(d / w_m[..., None], 1, 2) @ d
        ld = ld - 0.5 * mx.sum(mx.log(w_m / lay["rref_m"]), -1)
        return ld, gram, self._masked_kappa_tables(lay, q, h)

    def _metal_inputs(self, v: mx.array, resid: mx.array | None = None,
                      need_resid: bool = True):
        """The kernel's inputs for ``v``: ``(phi table, Q table, h, residual
        (npts, n_chains[, k]), jit2, Q)``.  ``resid`` replaces the data's
        residual: ``(n_chains, n_data)``, or ``(n_chains, k, n_data)``
        columns for :func:`anvilgp.metal.scan_gram`; ``need_resid=False``
        builds none (the residual slot is None), for a caller that lays out
        its own columns."""
        if self._metal_slot_id is None:        # deferred at construction
            self._build_slot_map()
        # The property setter makes this unreachable; it stays because the
        # failure it guards is silent (see `metal_block`) and the check is
        # a host-side comparison of the block length the map was built for.
        if self._slot_map_blk != self.metal_block:
            raise RuntimeError(
                f"the kernel's slot map was built for metal_block="
                f"{self._slot_map_blk} but the launch uses "
                f"{self.metal_block}; assign `metal_block` rather than "
                f"`_metal_block` so the map is rebuilt")
        pt, qt, h, q = self._metal_front_end(v)
        r, jit2 = self._metal_resid_jit(v, resid, need_resid)
        return pt, qt, h, r, jit2, q

    def _metal_tables(self, v, phi, q):
        """The kernel's lag tables from ``(Phi, Q)`` at the distinct lags:
        row 0 prepended for the first point's absent predecessor (``Phi =
        0``, ``Q`` the stationary covariance -- the identity for every term
        but a convolved one, which supplies its own; `Term.p_inf_blocks`)."""
        n, m, dtype = v.shape[0], self.term.n_state, v.dtype
        pt = mx.concatenate(
            [mx.zeros((n, 1, m, m), dtype=dtype), phi], axis=1)
        pin = (self._p_inf(self.param_map.kernel_params(v), dtype, dense=True)
               if self._has_p_inf else None)
        q0 = (mx.broadcast_to(mx.eye(m, dtype=dtype), (n, 1, m, m))
              if pin is None else pin[:, None, :, :])
        return pt, mx.concatenate([q0, q], axis=1)

    def _metal_resid_jit(self, v, resid=None, need_resid=True):
        """The kernel's residual and jitter for ``v``: ``(r, jit2)`` as
        `_metal_inputs` returns them."""
        pm = self.param_map
        n, dtype = v.shape[0], v.dtype

        # Built time-major, (npts, n_chains), to match the kernel's flat
        # chains-fastest grid: adjacent threads then read adjacent floats.
        # Constructed transposed rather than transposed afterwards, which
        # would be a full copy of the residual every call.  A supplied
        # residual is transposed, and is then made contiguous ONCE: a
        # `metal_kernel` copies a non-contiguous input on every use, and
        # the columns are read by up to five kernels (boundary, affine,
        # replay; r-sensitivities and the backward in the VJP) -- 1.2 GB
        # a copy at N = 1e5 x 1024 chains x 3 columns.
        if not need_resid:
            r = None
        elif resid is not None and resid.ndim == 3:   # `gram`'s columns
            r = mx.contiguous(mx.transpose(resid, (2, 0, 1)))
        elif resid is not None:        # `_marginal`'s combinations
            r = mx.contiguous(mx.swapaxes(resid, 0, 1))
        else:
            r = mx.broadcast_to(self._y32[:, None], (self.n_data, n))
            if self.mean_fn is not None and pm.mean is not None:
                r = r - mx.swapaxes(
                    self.mean_fn(v[:, pm.mean], self._x_mean32), 0, 1)
            off = pm.offsets(v, self._inst32)
            if off is not None:
                r = r - mx.swapaxes(off, 0, 1)
        # Same correction as the reference path.  It is per chain and
        # applies to every observation, so it is added to the jitter
        # wherever it is; with no jitter declared it becomes the one
        # column, which is why stage 2's slot had to be additive rather
        # than "the jitter".
        corr = self.term.diag_correction(pm.kernel_params(v))
        if self.noise_fn is not None or len(pm.jitter) > 1:
            # Per datum, (npts, n_chains, 1) in the residual's layout: the
            # kernel reads it per observation and writes its adjoint per
            # observation (`metal._jitter_src`).  Several per-instrument
            # jitters go this way too since 2026-10-25 -- measured within
            # 0-10% of the old compact per-instrument variant, which kept
            # one adjoint accumulator per jitter in registers and capped
            # them at eight.
            if self.noise_fn is not None:
                extra = self._noise_extra(v, self._r_ref32, 0, self.n_data)
            else:
                extra = mx.take(pm.jitter_var_per_instrument(v),
                                self._metal_inst, axis=1)
            if corr is not None:
                extra = extra + corr
            # Contiguous once, as the residual: every kernel reading it
            # (four on the value, seven with the gradient) would otherwise
            # copy the transposed view -- 1957 against 1176 MB peak on the
            # value at N = 1e5 x 1024 chains.
            jit2 = mx.contiguous(mx.swapaxes(extra, 0, 1)[:, :, None])
        else:
            # One jitter or none: one value per chain, read once per thread.
            jit = pm.jitter_var_per_instrument(v)
            if corr is not None:
                jit = corr if jit is None else jit + corr
            jit2 = (mx.zeros((n, 0), dtype=dtype) if jit is None
                    else mx.broadcast_to(jit, (n, 1)))
        return r, jit2

    def _evaluate(self, v, dt, y, r_ref, x_mean, idx, block, do_eval, uniq=None,
                  resid=None):
        """Blocked chunked-scan reduction over the whole series -> (n_chains,).

        The per-block roots are composed by a *pairwise tree*, not folded
        left to right.  ``ell`` grows to the full ``|log L|`` along the way,
        so a sequential fold accumulates it in float32 at magnitude ~1e5 and
        the block size silently becomes a precision knob: measured at
        N = 1e5, a left fold costs 0.10 log-units at ``block = 1024`` and
        0.40 at ``block = 256``, against 0.012 for the tree.  (The existing
        block-independence test runs in float64, where neither shows.)  The
        Metal path has always composed its blocks this way; this makes the
        MLX path agree.
        """
        if self._held is not None:
            return self._evaluate_masked(v, y, r_ref, x_mean, idx, block,
                                         do_eval, resid)
        get_mat = self._matrices_fn(self.param_map.kernel_params(v), dt, uniq)
        roots: list[Element] = []
        for s in range(0, self.n_data, block):
            e = min(s + block, self.n_data)
            args = self.leaf_inputs(v, dt, y, r_ref, x_mean, idx, s, e, get_mat,
                                    resid=resid)
            roots.append(self._reduce_leaves(args, do_eval))
        if len(roots) == 1:
            return roots[0].ell
        return tree_reduce(_stack(roots), formal=self._formal).ell

    def _reduce_leaves(self, args, do_eval):
        """One block's leaves (`leaf_inputs`' tuple) reduced to its root."""
        fm = self._formal
        if self.blocked:
            root = chunked_reduce_blocked(leaf_parts(*args, formal=fm),
                                          sub_len=self.sub_block, formal=fm)
        else:
            root = chunked_reduce(*leaf_elements(*args, formal=fm),
                                  sub_len=self.sub_block, formal=fm)
        if do_eval:
            # bound peak memory: the block's leaf arrays die here, and
            # the root that survives is one element per chain.
            mx.eval(root)
        return root

    def _evaluate_masked(self, v, y, r_ref, x_mean, idx, block, do_eval,
                         resid=None):
        """`_evaluate` with points held out (`held_out`): ``log N(r_S; 0, C)
        + log N(r_M - P r_S; 0, W_M)`` -> (n_chains,), in ``v``'s dtype.

        Each S segment (`_resolve_held_out`) is reduced in blocks as
        `_evaluate` reduces the series, its first step at lag 0, so its
        element maps the state at its first point to the state at its
        last.  With ``start`` the stationary prior and ``G_j`` the true gap
        into segment ``j``:

        * the S term is the root of ``start, E_0, G_1, E_1, ...``, by the
          pairwise tree;
        * a prefix gives the filtered state at each segment's last point,
          ``(b, C)`` of ``start E_0 G_1 ... E_j``, and a suffix the
          information about the state at its first point from everything
          after, ``(eta, J)`` of ``E_j G_j+1 ... E_K``;
        * a held-out point predicts the left edge's state forward through
          its own lag, pulls the right edge's information back through its
          lag to the right edge, and fuses the two.  The fusion is a
          `combine` with an element that passes the state through (``A =
          I, C = 0``) carrying the information, so its output mean is the
          smoothed state; ``P r_S`` is ``h`` of it.

        That last step is the *information* form, and only a term with no
        time reversal (`Term.reversal_signs`: a convolved one) still takes
        it.  The suffix's ``(eta, J)`` grow with the signal-to-noise and
        their composition cancels: against an 80-digit reference the
        float64 value was 2e-3 off at sigma = 1e6 yerr and NaN at 1e9,
        where the float32 kernel held 4e-4, and in float32 on a four-SHO
        sum 7 of 96 draws inside two prior sd were more than a log-unit
        off (2026-11-10 review).  Every other term runs the kernel's
        two-filter form instead (`_held_out_mean`): S reversed is reduced
        by the same machinery -- time reversal is a sign flip of the
        state, so the same matrices serve -- its prefix is the *filtered
        state* at each segment's first point from everything after, and
        the two states are fused in covariance form.

        M's white noise is the noise model's variance there, without a
        convolution's zero-lag correction (part of the GP, not of the
        noise).  Its log-determinant is taken against ``r_ref`` like every
        other datum's, so `log_norm_const` is unchanged.
        """
        hd = self._held
        pm = self.param_map
        dtype = v.dtype
        fm = self._formal
        n, N = v.shape[0], self.n_data
        f64 = dtype == mx.float64
        kp = pm.kernel_params(v)
        if resid is not None:
            r = resid
        else:
            r = mx.broadcast_to(y, (n, N))
            if self.mean_fn is not None and pm.mean is not None:
                r = r - self.mean_fn(v[:, pm.mean], x_mean)
            off = pm.offsets(v, idx)
            if off is not None:
                r = r - off
        jit2 = (self._noise_extra(v, r_ref, 0, N) if self.noise_fn is not None
                else pm.jitter_var(v, idx))
        w = mx.broadcast_to(r_ref if jit2 is None else r_ref + jit2, (n, N))
        sp, mp = hd["s_pos"], hd["m_pos"]
        r_s, w_s = mx.take(r, sp, axis=1), mx.take(w, sp, axis=1)
        corr = self.term.diag_correction(kp)
        if corr is not None:
            w_s = w_s + corr
        rref_s = mx.take(r_ref, sp)
        floor_s = self.policy.s_floor_rel * rref_s
        get_mat = self._matrices_fn(kp, hd["dt64"] if f64 else hd["dt32"],
                                    hd["uniq64"] if f64 else hd["uniq32"])

        segs = []
        for s, e in hd["bounds"]:
            roots = []
            for a in range(s, e, block):
                b = min(a + block, e)
                phi, q, h = get_mat(a, b)
                roots.append(self._reduce_leaves(
                    (phi, q, h, r_s[:, a:b], w_s[:, a:b], rref_s[a:b],
                     floor_s[a:b]), do_eval))
            segs.append(roots[0] if len(roots) == 1
                        else tree_reduce(_stack(roots), formal=fm))

        m = self.term.n_state
        z0 = mx.zeros((n,), dtype=dtype)
        z1 = mx.zeros((n, m), dtype=dtype)
        z2 = mx.zeros((n, m, m), dtype=dtype)
        pin = self._p_inf(kp, dtype, dense=True) if self._has_p_inf else None
        p_inf = (mx.broadcast_to(mx.eye(m, dtype=dtype), (n, m, m))
                 if pin is None else pin)
        start = Element(A=z2, b=z1, C=p_inf, eta=z1, J=z2, ell=z0)
        k = len(segs)
        gaps = []
        if k > 1:
            phi_g, q_g, _ = self.term.matrices(
                kp, a64(hd["gaps"]) if f64 else hd["gaps32"])
            gaps = [None] + [Element(A=phi_g[:, j], b=z1, C=q_g[:, j],
                                     eta=z1, J=z2, ell=z0)
                             for j in range(k - 1)]
        seq = [start, segs[0]]
        for j in range(1, k):
            seq += [gaps[j], segs[j]]
        ell_s = tree_reduce(_stack(seq), formal=fm).ell

        fwd = [combine(start, segs[0], formal=fm)]
        for j in range(1, k):
            fwd.append(combine(combine(fwd[-1], gaps[j], formal=fm), segs[j],
                               formal=fm))
        # Index k is "no segment on this side": the stationary prior on the
        # left, no information on the right; both edges' lags are then 0.
        ip, inx = hd["prev"], hd["next"]
        b_a = mx.take(mx.stack([f.b for f in fwd] + [z1], 1), ip, axis=1)
        c_a = mx.take(mx.stack([f.C for f in fwd] + [p_inf], 1), ip, axis=1)
        phi_a, q_a, h = self.term.matrices(
            kp, a64(hd["lag_a"]) if f64 else hd["lag_a32"])
        phi_b, q_b, _ = self.term.matrices(
            kp, a64(hd["lag_b"]) if f64 else hd["lag_b32"])
        n_m = mp.size
        signs = None if fm else self.term.reversal_signs()
        if signs is not None:
            from .linalg import inv_logdet_fast, matmul, matvec
            rp = hd["rev_pos"]
            r_r, w_r = mx.take(r_s, rp, axis=1), mx.take(w_s, rp, axis=1)
            rref_r, floor_r = mx.take(rref_s, rp), mx.take(floor_s, rp)
            get_rev = self._matrices_fn(
                kp, hd["dtr64"] if f64 else hd["dtr32"],
                hd["uniqr64"] if f64 else hd["uniqr32"])
            n_s = int(rp.size)
            rsegs = []
            for s, e in hd["bounds"]:
                roots = []
                for a in range(n_s - e, n_s - s, block):
                    b = min(a + block, n_s - s)
                    phi, q, h_ = get_rev(a, b)
                    roots.append(self._reduce_leaves(
                        (phi, q, h_, r_r[:, a:b], w_r[:, a:b], rref_r[a:b],
                         floor_r[a:b]), do_eval))
                rsegs.append(roots[0] if len(roots) == 1
                             else tree_reduce(_stack(roots), formal=fm))
            # bwd[j]: the reversed filter's state at segment j's first
            # point, from segments j.. (in the sign-flipped state)
            bwd = [combine(start, rsegs[-1], formal=fm)]
            for j in range(k - 2, -1, -1):
                bwd.insert(0, combine(combine(bwd[0], gaps[j + 1],
                                              formal=fm), rsegs[j],
                                      formal=fm))
            b_b = mx.take(mx.stack([e.b for e in bwd] + [z1], 1), inx, axis=1)
            c_b = mx.take(mx.stack([e.C for e in bwd] + [p_inf], 1), inx,
                          axis=1)
            sg = mx.array(np.array(signs, dtype=np.float64), dtype=dtype)
            tr = lambda x: mx.swapaxes(x, -1, -2)               # noqa: E731
            big_a = matmul(matmul(phi_a, c_a), tr(phi_a)) + q_a
            big_b = ((matmul(matmul(phi_b, c_b), tr(phi_b)) + q_b)
                     * (sg[:, None] * sg[None, :]))
            a_m = matvec(phi_a, b_a)
            b_m = matvec(phi_b, b_b) * sg
            g_inv, _ = inv_logdet_fast(big_a + big_b - matmul(big_a, big_b))
            mean = (matvec(big_b, matvec(g_inv, a_m))
                    + matvec(big_a, matvec(tr(g_inv), b_m)))
        else:
            bwd = [segs[-1]]
            for j in range(k - 2, -1, -1):
                bwd.insert(0, combine(segs[j], combine(gaps[j + 1], bwd[0],
                                                       formal=fm), formal=fm))
            eta_b = mx.take(mx.stack([e.eta for e in bwd] + [z1], 1), inx,
                            axis=1)
            j_b = mx.take(mx.stack([e.J for e in bwd] + [z2], 1), inx, axis=1)
            y0 = mx.zeros((n, n_m), dtype=dtype)
            y1 = mx.zeros((n, n_m, m), dtype=dtype)
            y2 = mx.zeros((n, n_m, m, m), dtype=dtype)
            eye = mx.broadcast_to(mx.eye(m, dtype=dtype), (n, n_m, m, m))
            pre = combine(Element(A=y2, b=b_a, C=c_a, eta=y1, J=y2, ell=y0),
                          Element(A=phi_a, b=y1, C=q_a, eta=y1, J=y2, ell=y0),
                          formal=fm)
            fut = combine(Element(A=phi_b, b=y1, C=q_b, eta=y1, J=y2, ell=y0),
                          Element(A=eye, b=y1, C=y2, eta=eta_b, J=j_b,
                                  ell=y0), formal=fm)
            mean = combine(
                Element(A=y2, b=pre.b, C=pre.C, eta=y1, J=y2, ell=y0),
                Element(A=eye, b=y1, C=y2, eta=fut.eta, J=fut.J, ell=y0),
                formal=fm).b
        d = mx.take(r, mp, axis=1) - mx.sum(h[:, None, :] * mean, -1)
        w_m = mx.take(w, mp, axis=1)
        ell_m = -0.5 * mx.sum(d * d / w_m + mx.log(w_m / mx.take(r_ref, mp)),
                              -1)
        return ell_s + ell_m

    # -- the anvil LogDensity contract ------------------------------------

    def _build_guard(self):
        """Identity on the way in; zeroes non-finite gradients on the way out.

        The guard sits on the *input* rather than wrapping the likelihood,
        which makes it free.  An earlier version wrapped the whole call, and
        its VJP had to re-run the graph it was guarding: one extra forward
        pass on every gradient, measured at +21% of a value-and-gradient
        call at 1024 chains x N = 1e4 and +82% at 256 x 2000, where the
        forward is most of the call.

        It is equivalent because of what ``_sanitize`` already does.  On a
        failed lane ``mx.where`` routes an exactly-zero cotangent backwards,
        so by the time the cotangent reaches ``v`` that lane is either
        exactly zero or NaN -- the NaN arising upstream as ``0 * inf``.
        Selecting on ``isfinite`` here discards exactly those NaNs, and
        chains never interact (anvil's contract), so a failed lane cannot
        contaminate its neighbours.  Verified bit-identical to the
        wrap-everything version on every point in
        ``tests/test_likelihood.py::FAILURE_POINTS`` plus healthy lanes.
        """
        @mx.custom_function
        def guard_in(v):
            return v

        @guard_in.vjp
        def _guard_vjp(primals, cotangents, outputs):
            g = (cotangents[0] if isinstance(cotangents, (list, tuple))
                 else cotangents)
            # `mx.where` SELECTS; it never multiplies a cotangent by zero, so
            # an infinite derivative on a failed lane is discarded rather
            # than turned into NaN.
            return mx.where(mx.isfinite(g), g, mx.zeros_like(g))

        raw = self._raw_call
        return lambda v: raw(guard_in(v))

    def _check_v(self, v: mx.array) -> None:
        """``v`` is the whole model vector; a wrong width is silent otherwise.

        Too wide and the extra columns are ignored, so a mis-built parameter
        map fits the wrong thing; too narrow and MLX raises somewhere deep in
        a broadcast with no mention of the parameter map.
        """
        if not isinstance(v, mx.array):
            raise TypeError(
                f"v must be an mx.array of shape (n_chains, "
                f"{self.param_map.n_dim}), got {type(v).__name__}; wrap it "
                f"as mx.array(v, dtype=mx.float32)")
        if v.ndim != 2:
            raise ValueError(
                f"v must be (n_chains, n_dim); got shape {tuple(v.shape)}")
        want = self.param_map.n_dim
        if v.shape[1] != want:
            raise ValueError(
                f"v has {v.shape[1]} columns but the parameter map declares "
                f"n_dim = {want}")

    def _infeasible_pull(self, v: mx.array):
        """``log1p(mean v_ref**2)`` per chain, gradient-free, or ``None``.

        The distance of each chain from the reference point, over the columns
        in ``_pull_cols``.  Only ever *used* on lanes whose likelihood failed;
        see `_sanitize` for why it exists and why it carries no gradient.
        """
        if self._pull_cols is None:
            return None
        g = mx.take(v, self._pull_cols, axis=1)
        g = mx.where(mx.isfinite(g), mx.clip(g, -_PULL_CLIP, _PULL_CLIP),
                     mx.full(g.shape, _PULL_CLIP, dtype=g.dtype))
        return mx.stop_gradient(mx.log1p(mx.mean(g * g, axis=1)))

    def _init_kappa(self, inst) -> None:
        """Host constants for :meth:`kappa`, and a warning if the data alone
        say a posterior could sit past ``policy.kappa_max``."""
        lags = self._dt64[1:]
        lags = lags[lags > 0]
        self._kappa_dt = float(np.median(lags)) if lags.size else None
        # The median lag's row in the kernel's lag table, when it has one
        # (any regular or gapped-regular cadence): `kappa` can then read
        # h Q h^T from the forward's own table instead of rebuilding the
        # term's matrices, which cost ~1.1 ms a call eager.
        self._kappa_row = None
        if self._kappa_dt is not None:
            hit = np.flatnonzero(np.unique(self._dt64.astype(np.float32))
                                 == np.float32(self._kappa_dt))
            if hit.size:
                self._kappa_row = int(hit[0])
        n_jit = len(self.param_map.jitter)
        if n_jit > 1:
            lab = np.asarray(inst)
            r = [float(np.median(self._yerr64[lab == i] ** 2))
                 if np.any(lab == i) else np.inf for i in range(n_jit)]
        else:
            r = [float(np.median(self._yerr64 ** 2))]
        self._kappa_r = np.array(r)
        rms2 = float(np.mean((self._y64 - self._y64.mean()) ** 2))
        kmax = self.policy.kappa_max
        if kmax is None or self._kappa_dt is None:
            return
        # kappa <= sigma^2 / r for any timescale, and a fitted sigma is about
        # the data's rms, so this ratio bounds the kappa of a posterior.
        if rms2 / float(np.min(self._kappa_r)) > kmax:
            warnings.warn(
                f"the data's rms is {np.sqrt(rms2 / np.min(self._kappa_r)):.3g}"
                f" times the median error bar, so a GP posterior with a long "
                f"timescale could reach kappa > kappa_max = {kmax:.3g}, where "
                f"float32 is not accurate and chains are refused. Check "
                f"GPLogLike.kappa at your posterior draws; see docs/float32.md.",
                stacklevel=3)

    def kappa(self, v: mx.array, tables=None) -> mx.array:
        """Float32 conditioning number per chain, ``(n_chains,)``.

        ``k(0) / (h Q h^T + r)``: the process variance over the variance a
        single step adds, the GP's own process noise ``h Q h^T`` at the
        median cadence plus the white noise ``r`` (the median ``yerr^2`` plus
        the jitter, the smallest over instruments).  It measures how nearly
        deterministic the state is between samples, which is what float32
        cannot resolve: with ``eps ~ 1.2e-7`` the trouble starts where
        ``kappa * eps`` approaches 1.

        Measured on SHO kernels (docs/float32.md), the float32 error is a
        function of ``kappa`` alone to within the scatter, does not move with
        N from 2e3 to 1e5, and crosses about a log-unit near ``kappa = 1e6``
        when the data are drawn at those parameters.  Evaluated at the
        median cadence, so a dataset with much shorter gaps can be worse
        locally than ``kappa`` says.

        ``tables`` is the kernel path's ``(Q, h)`` lag table for these
        chains; with it, ``h Q h^T`` is read from the median lag's row
        rather than rebuilt (same value to float32 rounding).  Not for a
        convolved term, whose ``k(0)`` needs its own ``P_inf``.
        """
        n = v.shape[0]
        if self._kappa_dt is None:
            return mx.zeros((n,), dtype=v.dtype)
        w = self._kappa_w(v)
        row = self._kappa_row
        if tables is not None and len(tables) == 3:
            # another table than the whole series' (the held-out path's),
            # with the median cadence's row in it
            tables, row = tables[:2], tables[2]
        if (tables is not None and row is not None
                and not self._has_p_inf):
            q, h = (mx.stop_gradient(x) for x in tables)
            qm = q[:, row]
            if h.ndim == 3:     # a multi-output h table: per channel, largest
                hqh = mx.sum(h * (qm[:, None] @ h[..., None])[..., 0], -1)
                return mx.max(mx.sum(h * h, -1) / (
                    mx.maximum(hqh, 0.0) + mx.min(w, axis=-1, keepdims=True)),
                    -1)
            hqh = mx.sum(h * (qm @ h[..., None])[..., 0], -1)
            return mx.sum(h * h, -1) / (mx.maximum(hqh, 0.0)
                                        + mx.min(w, axis=-1))
        kp = self.param_map.kernel_params(v)
        dt = mx.full((n, 1), self._kappa_dt, dtype=kp.dtype)
        _, qs, h = self.term.matrices_blocks(kp, dt)
        p_inf = self.term.p_inf_blocks(kp)
        k0 = hqh = 0.0
        off = 0
        # A multi-output term's h is a table, one row per channel; each
        # channel gets its own kappa below and the largest is returned.
        table = h.ndim == 3
        for b, qb in enumerate(qs):
            mb = qb.shape[-1]
            hb = h[..., off:off + mb]
            off += mb
            qm = qb[:, 0][:, None] if table else qb[:, 0]
            hqh = hqh + mx.sum(hb * (qm @ hb[..., None])[..., 0], -1)
            pb = hb if p_inf is None else (p_inf[b] @ hb[..., None])[..., 0]
            k0 = k0 + mx.sum(hb * pb, -1)
        # A convolved term adds its zero-lag correction c to every
        # observation (`Term.diag_correction`; the likelihood passes it in
        # with the jitter).  It is white beyond the exposure, so it belongs
        # in both halves: the zero-lag variance is k0 + c -- the exact
        # convolved k(0), positive where the formal k0 = h P_inf h^T can be
        # negative (P_inf is indefinite; kappa came out as low as -1e8 for
        # an overdamped SHO and slipped past the refusal, which only refuses
        # *above* kappa_max) -- and the one-step part is h Q h^T + c.  c runs
        # from -2e5 r to +1e8 r over ordinary parameters, so omitting it was
        # no rounding matter.
        corr = self.term.diag_correction(kp)
        if corr is not None:
            k0 = k0 + corr[:, 0]
            hqh = hqh + corr[:, 0]
        # h Q h^T can come out slightly negative in float32 (see the clamp
        # in elements.py), and the formal one can be genuinely negative; the
        # one-step variance it stands for is not, so floor it at zero.
        if table:
            return mx.max(k0 / (mx.maximum(hqh, 0.0)
                                + mx.min(w, axis=-1, keepdims=True)), -1)
        return k0 / (mx.maximum(hqh, 0.0) + mx.min(w, axis=-1))

    def _kappa_w(self, v: mx.array) -> mx.array:
        """`kappa`'s white-noise variances, ``(n_chains, k)``: the median
        ``yerr^2`` plus the jitter, per instrument, or a noise model's
        geometric mean over the data."""
        n = v.shape[0]
        if self.noise_fn is not None:
            # A per-datum variance: its geometric mean over the data, the
            # analogue of the median error bar the jitter form uses.
            rr = (self._r_ref32 if v.dtype == mx.float32
                  else mx.array(self._yerr64 ** 2, dtype=v.dtype))
            var = self._noise_extra(v, rr, 0, self.n_data) + rr
            return mx.exp(mx.mean(mx.log(mx.maximum(var, 1e-38)), axis=-1,
                                  keepdims=True))
        r = mx.array(self._kappa_r, dtype=v.dtype)
        jit = self.param_map.jitter_var_per_instrument(v)
        return mx.broadcast_to(r if jit is None else r + jit,
                               (n, r.shape[0]))

    def _tie_kappa(self, v: mx.array) -> mx.array:
        """``max_c k0_c / r`` per chain: `kappa` at lag 0, where a tied
        sample's one-step variance is the white noise alone.  The MLX
        path's float32 error on a multi-output fit with tied samples
        follows it rather than `kappa` (docs/float32.md, section 6)."""
        kp = self.param_map.kernel_params(v)
        _, _, htab = self.term.matrices(kp, mx.zeros((1,), dtype=v.dtype))
        k0 = mx.max(mx.sum(htab * htab, -1), -1)
        return k0 / mx.min(self._kappa_w(v), axis=-1)

    def _refuse_ill_conditioned(self, v: mx.array, out: mx.array,
                                tables=None) -> mx.array:
        """NaN on chains past ``policy.kappa_max``, so ``_sanitize`` gives
        them the failure value.  ``mx.where`` selects, so a feasible lane's
        value passes through bit for bit.  Its gradient does too on the MLX
        path; on the kernel path, where ``kappa`` reads the forward's own
        lag table, it moves by up to 4e-6 relative.  Reading the table
        in-graph changes MLX's scheduling of the backward even with the
        gradient stopped (a host copy of the same numbers does not), and the
        two gradients are equally accurate: 5.1e-7 and 5.7e-7 median error
        against a float64 finite difference, the same maximum."""
        kmax = self.policy.kappa_max
        if kmax is None:
            return out
        k = mx.stop_gradient(self.kappa(v, tables))
        # `not <=` so that a NaN kappa (inf / inf) is refused too.
        bad = mx.logical_not(k <= kmax)
        if self._tied_mlx:
            # tied channels on the MLX path: its error follows lag-0 kappa
            kt = mx.stop_gradient(self._tie_kappa(v))
            bad = mx.logical_or(bad, mx.logical_not(
                kt <= min(kmax, _MLX_TIED_KAPPA_MAX)))
        return mx.where(bad, mx.array(float("nan"), dtype=out.dtype), out)

    def _refuse_outside_series(self, v: mx.array, out: mx.array) -> mx.array:
        """NaN on chains whose ``||F delta||`` leaves the convolution's
        validated range.

        The construction-time check only looks at the reference point, and a
        chain can walk anywhere: at ``rho = 2 dt``, ``Q = 0.05`` (inside the
        default prior box) ``||F delta|| = 63``, the 20-term series has not
        converged, and the value came back 432 log-units wrong in float64.
        Same norm as the construction check, per chain.  A no-op for every
        term but a convolved one.

        On the kernel with the square-root boundary the range is shorter,
        `_SQRT_CHAIN_FDELTA`: the boundary is chosen at the reference
        point and a chain keeps it wherever it walks.
        """
        if not self._formal:
            return out
        limit = (_SQRT_CHAIN_FDELTA
                 if self._metal_ok and self._metal_boundary == "sqrt"
                 else terms.MAX_FDELTA)
        kp = mx.stop_gradient(self.param_map.kernel_params(v))
        worst = None
        for g in self.term.term.generator(kp):
            nrm = mx.max(mx.abs(g), axis=(-2, -1)) * self.term.delta
            worst = nrm if worst is None else mx.maximum(worst, nrm)
        bad = mx.logical_not(worst <= limit)
        return mx.where(bad, mx.array(float("nan"), dtype=out.dtype), out)

    def _raw_call(self, v: mx.array) -> mx.array:
        """The float32 likelihood itself, sanitised but not gradient-guarded."""
        if self.linear_basis is not None:
            return self._marginal(v, self._raw_resid, self._y32,
                                  self._x_mean32, self._noise_x32,
                                  self._r_ref32,
                                  gram_fn=(self._gram_metal if self._metal_ok
                                           else None))[0]
        return self._raw_resid(v, None)

    def _gram_metal(self, v: mx.array, cols):
        """`_gram_polarised` on the kernel by one multi-column filter
        (:func:`anvilgp.metal.scan_gram`): ``1`` filter carrying ``k``
        means instead of ``1 + k(k+1)/2`` filters, forward and backward.
        Above `MAX_GRAM_COLS` columns `_marginal` polarises instead.

        ``cols`` is ``(n_chains, k, n_data)``, or the marginalisation's
        pair ``(rc (n_chains, n_data), phi)`` with ``phi`` ``(n_data, p)``
        shared or ``(n_chains, n_data, p)``: laid out time-major apart,
        never concatenated, and a shared basis never expanded per chain
        (`metal._col_layout`; its gradient is stopped).
        """
        from .metal import scan_gram
        if not isinstance(cols, tuple) and cols.shape[1] > MAX_GRAM_COLS:
            return self._gram_polarised(v, self._raw_resid, cols)
        pull = self._infeasible_pull(v)
        if self._held is not None:
            ld, g, tabs = self._gram_metal_masked(v, cols)
            ld = self._refuse_outside_series(v, ld)
            ld = _sanitize(self._refuse_ill_conditioned(v, ld, tabs), pull)
            return ld, g, ld
        if isinstance(cols, tuple):
            rc, phi = cols
            pt, qt, h, _, jit2, q = self._metal_inputs(v, need_resid=False)
            a = mx.contiguous(mx.swapaxes(rc, 0, 1))[..., None]
            b = (mx.stop_gradient(phi) if phi.ndim == 2
                 else mx.contiguous(mx.transpose(phi, (1, 0, 2))))
            r = (a, b)
        else:
            pt, qt, h, r, jit2, q = self._metal_inputs(v, cols)
        ld, g = scan_gram(pt, qt, self._metal_lag, self._metal_inst, h, r,
                          self._r_ref32, jit2, self.policy.s_floor_rel,
                          self.metal_block,
                          slots=(self._metal_slot_id, self._metal_slot_start,
                                 self.n_metal_slots, self._metal_fold_plan),
                          formal=self._formal,
                          boundary=self._metal_boundary,
                          ckpt=self.policy.forward_checkpoints)
        # `ld` is the plain likelihood of a zero residual, refused and
        # sanitised exactly as `_raw_resid` does it.
        ld = self._refuse_outside_series(v, ld)
        ld = _sanitize(self._refuse_ill_conditioned(
            v, ld, q if self._multi else (q, h)), pull)
        return ld, g, ld

    def _raw_resid(self, v: mx.array, resid: mx.array | None) -> mx.array:
        """`_raw_call` for the data's residual, or for ``resid``
        ``(n_chains, n_data)`` in its place."""
        pull = self._infeasible_pull(v)
        tables = None
        if self._metal_ok:
            out, tables = self._evaluate_metal(v, resid)
        else:
            out = self._evaluate(
                v, self._dt32, self._y32, self._r_ref32, self._x_mean32,
                self._inst32, _pow2(self.policy.block),
                self.policy.eval_blocks, uniq=self._uniq32, resid=resid)
        out = self._refuse_outside_series(v, out)
        return _sanitize(self._refuse_ill_conditioned(v, out, tables), pull)

    def _marginal(self, v, ev, y, x_mean, x_lin, r_ref, gram_fn=None):
        """The likelihood with the linear mean parameters integrated out.

        With ``r = y - m0 - offsets``, ``Phi = linear_basis(v_mean, x, m0)``
        and ``C = Phi^T K^-1 Phi``, a flat prior on beta gives the
        restricted (REML) form

            log L = -1/2 r^T P r - 1/2 log|K| - 1/2 log|C| - (N - p)/2 log 2 pi,
            P = K^-1 - K^-1 Phi C^-1 Phi^T K^-1,

        and a Gaussian prior N(mu, S) on beta gives the marginal density of
        ``r`` under covariance ``K + Phi S Phi^T`` about ``Phi mu``.  That is
        formed in the precision form, ``M = C + S^-1``,

            e^T (K + Phi S Phi^T)^-1 e = e^T K^-1 e - h^T M^-1 h,
            log|K + Phi S Phi^T| = log|K| + log|S| + log|M|,

        with ``e = r - Phi mu`` and ``h = Phi^T K^-1 e``, which never inverts
        ``C``: a basis that is rank-deficient (an all-zero column, a global
        level beside one offset per instrument) is a well-defined model
        under a proper prior, which an earlier ``(C^-1 + S)`` form gave the
        failure value or, for collinear columns, a finite wrong one (240
        log-units on the kernel).  Exactly collinear columns are still
        refused in float32, which cannot resolve their degenerate direction
        (see the refusal below); float64 evaluates them.  It is expanded about the centring fit below
        (``rc = r - Phi beta0``, ``m = mu - beta0``) as

            quad = a - b^T M^-1 b - 2 b^T w + w^T C m,   w = M^-1 S^-1 m,

        with ``a = rc^T K^-1 rc`` and ``b = Phi^T K^-1 rc``, so that no term
        is a difference of large numbers whether the prior is broad or
        tight (the plain ``m^T S^-1 m - ...`` form cancels ``S^-1`` against
        itself when the prior is much tighter than the data).

        Everything needed is the Gram matrix ``[r Phi]^T K^-1 [r Phi]`` and
        ``log|K|``, which come from the existing likelihood by polarisation:
        ``q(z) = z^T K^-1 z = -2 (ell(z) - ell(0))`` and ``2 a^T K^-1 b =
        q(a + b) - q(a) - q(b)``, all combinations evaluated at once as extra
        chains (``ev``, the plain likelihood of a supplied residual).  So
        every path and every gradient works as it is -- at ``1 + k(k+1)/2``
        evaluations for ``k = p + 1`` columns (7 at p = 2).  The
        log-determinant is bit-identical across combinations, so it cancels
        exactly.  ``gram_fn(v, cols)`` replaces the polarisation
        (`_gram_polarised`) where there is something faster -- on the kernel,
        one filter carrying all ``k`` columns (`_gram_metal`).

        Two steps keep float32 honest.  ``r`` is first centred on a
        white-noise least-squares fit of the basis, ``beta0`` -- the marginal
        is invariant to ``r -> r - Phi beta0``, so this is exact, but it
        removes the part of ``r`` the projection would otherwise cancel (a
        baseline of 200 sigma made ``r^T K^-1 r`` and its projection agree
        to ~1e-6 relative; measured 2.3e-2 log-units of error without, 7e-5
        with, against 3e-5 for the plain likelihood on the same data).  And
        the basis columns are scaled to the residual's size, which only
        moves ``log|C|`` by a constant.  ``beta0`` and the scales are under
        ``stop_gradient``: any value is exact, so the gradient is too.

        Returns ``(log L, mean, cov)``, the linear parameters' conditional
        posterior for :meth:`linear_posterior`: ``b = C^-1 Phi^T K^-1 r``
        and ``C^-1`` under the flat prior, ``beta0 + M^-1 (Phi^T K^-1 rc +
        S^-1 m)`` and ``M^-1`` under the Gaussian one.
        """
        from .linalg import inv_logdet_fast as inv_logdet
        from .metal import (MAX_NORMAL_EQ_COLS, metal_available,
                            normal_equations)
        pm = self.param_map
        n, N, dtype = v.shape[0], self.n_data, v.dtype
        vm = v[:, pm.mean] if pm.mean is not None else v[:, :0]
        if self.mean_fn is not None and pm.mean is not None:
            m0 = self.mean_fn(vm, x_mean)
        else:
            m0 = mx.zeros((n, N), dtype=dtype)
        r = mx.broadcast_to(y, (n, N)) - m0
        off = pm.offsets(v, self._inst32)
        if off is not None:
            r = r - off
        if self._basis_q64 is not None:  # shared, orthonormal, cached
            phi = (self._basis_q32 if dtype == mx.float32
                   else mx.array(self._basis_q64, dtype=dtype))
        else:
            phi = self.linear_basis(vm, x_lin, m0).astype(dtype)
        shared = phi.ndim == 2          # one basis for every chain: (N, p)
        phi_own = phi[None] if shared else phi
        p = phi.shape[-1]
        k = p + 1
        # On the kernel the residual and the basis go to the filter apart
        # (`_gram_metal`), unscaled; the column scale is applied to the
        # k x k Gram instead -- exact, and it saves a pass over the basis.
        split = gram_fn is not None and k <= MAX_GRAM_COLS

        w = (1.0 / r_ref)[None, :, None]
        if (dtype == mx.float32 and mx.default_device() == mx.gpu
                and p <= MAX_NORMAL_EQ_COLS and metal_available()):
            # The same fit by a reduction kernel: MLX's batched matmul is
            # slower than the whole likelihood here (`normal_equations`).
            # A basis shared by every chain is read once, not per chain.
            a_mat, a_r = normal_equations(
                mx.stop_gradient(mx.swapaxes(phi_own, 1, 2)),
                mx.stop_gradient(r), 1.0 / r_ref)
        else:
            phi_b = mx.broadcast_to(phi_own, (n, N, p))
            a_w = mx.stop_gradient(mx.swapaxes(phi_b * w, 1, 2))  # (n, p, N)
            a_mat = a_w @ mx.stop_gradient(phi_b)
            a_r = (a_w @ mx.stop_gradient(r)[..., None])[..., 0]
        # Any beta0 is exact, so the fit is ridged on the unit-diagonal
        # normal equations: a singular basis (a zero column, collinear
        # columns -- well defined under a Gaussian prior) still gets a
        # finite, sensible centre.  A zero column is centred at 0 and keeps
        # scale 1, and is no evidence of collinearity (`log_ra` below).
        phi_w2 = mx.diagonal(a_mat, axis1=1, axis2=2)
        live = phi_w2 > 0
        dn = mx.where(live, mx.sqrt(mx.maximum(phi_w2, 1e-30)), 1.0)
        f64 = dtype == mx.float64
        a_inv, log_ra = inv_logdet(
            a_mat / (dn[:, :, None] * dn[:, None, :])
            + (_RIDGE[f64] + mx.where(live, 0.0, 1.0))[:, None, :]
            * mx.eye(p, dtype=dtype))
        beta0 = mx.stop_gradient(
            (a_inv @ (a_r / dn)[..., None])[..., 0] / dn)
        # A shared basis is centred by one GEMM, (n, p) @ (p, N): the
        # batched (n, N, p) @ (n, p, 1) is MLX's slow shape (1.09 against
        # 0.64 ms at N = 1e4 x 1024).
        rc = r - (beta0 @ mx.swapaxes(phi, 0, 1) if shared
                  else (phi @ beta0[..., None])[..., 0])
        size = mx.maximum(mx.sum(rc * rc * w[..., 0], -1, keepdims=True),
                          float(N))
        # A dead column (zero, or a direction an orthonormalised basis does
        # not span) carries only the prior: under a Gaussian one it is
        # scaled so its prior precision is the residual's size too, which
        # keeps C + S^-1 well conditioned in float32 (any scale is exact).
        dead_c = (1.0 if self._linear_prior is None else mx.sqrt(
            size / mx.array(np.maximum(np.diag(self._prior_prec_eff), 1e-300),
                            dtype=dtype)))
        c = mx.stop_gradient(mx.where(
            live, mx.sqrt(size / mx.maximum(phi_w2, 1e-30)), dead_c))

        if split:
            ell0, gram, worst = gram_fn(v, (rc, phi))
            dc = mx.concatenate([mx.ones((n, 1), dtype=dtype), c], -1)
            gram = dc[:, :, None] * gram * dc[:, None, :]
        else:
            phi_b = mx.broadcast_to(phi_own, (n, N, p))
            cols = mx.concatenate([rc[:, None, :],
                                   mx.swapaxes(phi_b * c[:, None, :], 1, 2)],
                                  1)
            ell0, gram, worst = (self._gram_polarised(v, ev, cols)
                                 if gram_fn is None else gram_fn(v, cols))

        a, b, cs = gram[:, 0, 0], gram[:, 0, 1:], gram[:, 1:, 1:]
        log_c = mx.sum(mx.log(c), -1)

        def mv(m_, x_):
            return (m_ @ x_[..., None])[..., 0]
        if self._linear_prior is None:
            cs_inv, logdet_cs = inv_logdet(cs)
            cs_b = mv(cs_inv, b)
            rpr = a - mx.sum(b * cs_b, -1)
            beta = beta0 + c * cs_b                       # C^-1 Phi^T K^-1 r
            cov = c[:, :, None] * cs_inv * c[:, None, :]  # C^-1
            out = (ell0 - 0.5 * rpr - 0.5 * (logdet_cs - 2.0 * log_c)
                   + 0.5 * p * math.log(2.0 * math.pi)
                   + self._basis_logdet_a)   # 0 unless orthonormalised
        else:
            if self._linear_prior[0].shape != (p,):
                raise ValueError(
                    f"linear_prior has {self._linear_prior[0].size} "
                    f"parameters but the basis has p = {p} columns")
            # In the scaled columns (beta = beta0 + c * gamma): the prior on
            # gamma has mean ms = (mu - beta0) / c and precision
            # ps = c c^T * S^-1.
            mu = mx.array(self._prior_mu_eff, dtype=dtype)
            ps = (c[:, :, None] * mx.array(self._prior_prec_eff, dtype=dtype)
                  * c[:, None, :])
            ms = (mu - beta0) / c
            m_inv, logdet_m = inv_logdet(cs + ps)
            w = mv(m_inv, mv(ps, ms))
            m_b = mv(m_inv, b)
            quad = (a - mx.sum(b * m_b, -1) - 2.0 * mx.sum(b * w, -1)
                    + mx.sum(w * mv(cs, ms), -1))
            beta = beta0 + c * (m_b + w)                  # posterior mean
            cov = c[:, :, None] * m_inv * c[:, None, :]   # posterior cov
            out = (ell0 - 0.5 * quad
                   - 0.5 * (self._prior_logdet_eff - 2.0 * log_c + logdet_m))
        # A rank-deficient basis -- exactly collinear columns; a zero column
        # is excluded above -- is improper under the flat prior.  In
        # rounding its Gram can still invert to a finite, meaningless value
        # (exactly parallel columns: smallest unit-diagonal eigenvalue
        # 2.8e-4 by float32 polarisation), so it is refused by its own
        # structure, the white-noise normal equations' unit-diagonal
        # log-determinant, rather than by the K-weighted system (which a GP
        # makes ill-conditioned for perfectly good bases).  Under a Gaussian
        # prior the model is proper and float64 is exact, but float32
        # resolves the degenerate direction only to the Gram's rounding:
        # a global level beside per-instrument offsets was off by 4.6
        # log-units on the kernel, with the p x p system's own determinant
        # unable to tell.  So float32 refuses it under either prior.
        # (The centring fit used to fail on such a basis and make the old
        # code refuse it by accident.)  This now reaches only a per-chain
        # basis: a shared one is orthonormalised in float64 at construction
        # (`_cache_shared_basis`), so its log|R| is 0 and a direction it
        # does not span is an exactly zero column instead.
        if self._linear_prior is None or not f64:
            out = mx.where(log_ra < _COLLINEAR_LOG_R[f64],
                           mx.array(float("nan"), dtype), out)
        # Every combination shares the chain's hyperparameters, so a refused
        # chain is refused in all of them; under the flat prior a singular
        # basis (collinear columns) makes the value non-finite.  Both get
        # the failure value.  (Under a Gaussian prior it is finite.)
        out = mx.where(worst <= _FAILED, worst, out)
        return _sanitize(out, self._infeasible_pull(v)), beta, cov

    @staticmethod
    def _gram_polarised(v, ev, cols):
        """``(ell0, Z^T K^-1 Z, worst)`` for the columns ``Z`` = ``cols``
        ``(n_chains, k, n_data)``, by polarisation of the plain likelihood
        ``ev(v, resid)``: ``ell0`` is that of a zero residual, ``worst`` the
        lowest of every combination (the failure value, where one failed)."""
        n, k, N = cols.shape
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        combos = ([mx.zeros((n, 1, N), dtype=cols.dtype)]
                  + [cols[:, i:i + 1] for i in range(k)]
                  + [cols[:, i:i + 1] + cols[:, j:j + 1] for i, j in pairs])
        R = mx.concatenate(combos, axis=1)                       # (n, M, N)
        M = R.shape[1]
        ell = ev(mx.repeat(v, M, axis=0), R.reshape(n * M, N)).reshape(n, M)
        ell0 = ell[:, 0]
        q = -2.0 * (ell - ell0[:, None])
        g = [[None] * k for _ in range(k)]
        for i in range(k):
            g[i][i] = q[:, 1 + i]
        for t_, (i, j) in enumerate(pairs):
            g[i][j] = g[j][i] = 0.5 * (q[:, 1 + k + t_] - g[i][i] - g[j][j])
        gram = mx.stack([mx.stack(row, axis=-1) for row in g], axis=-2)
        return ell0, gram, mx.min(ell, axis=1)

    def gram(self, v: mx.array, Y) -> mx.array:
        """``Y^T K^-1 Y`` for each chain: ``(n_chains, k, k)``, differentiable
        in ``v`` and in ``Y``.

        ``K`` is the data's full covariance at ``v`` -- the GP plus the
        per-datum noise the likelihood uses (``yerr``, jitter or
        ``noise_fn``).  ``Y`` is ``(N,)``, ``(N, k)`` or ``(n_chains, N, k)``,
        in ``v``'s dtype.  float32 ``v`` runs where the likelihood runs: on
        the fused kernel by one filter carrying all ``k`` columns
        (`metal.scan_gram`, forward and backward), on the MLX path by
        polarisation of the likelihood (``1 + k(k+1)/2`` evaluations, whose
        off-diagonal entries are differences and so lose digits in float32
        when the columns are large or nearly parallel).  float64 ``v`` runs
        on the CPU stream, by polarisation of the float64 path.  A chain the
        likelihood refuses (``kappa_max``, a convolution's series range)
        gets NaN.  This is the primitive the linear marginalisation
        (``linear_basis``) is built on.  With points held out, ``K`` is
        the masked covariance ``Sigma`` (see the class docstring), the
        likelihood's own.
        """
        self._check_v(v)
        n, N = v.shape[0], self.n_data
        Y = Y if isinstance(Y, mx.array) else mx.array(np.asarray(Y),
                                                        dtype=v.dtype)
        Y = Y.astype(v.dtype)
        if Y.ndim == 1:
            Y = Y[:, None]
        if Y.ndim == 2:
            Y = mx.broadcast_to(Y, (n,) + tuple(Y.shape))
        if Y.ndim != 3 or tuple(Y.shape[:2]) != (n, N):
            raise ValueError(f"Y must be ({N},), ({N}, k) or ({n}, {N}, k); "
                             f"got {tuple(Y.shape)}")
        cols = mx.swapaxes(Y, 1, 2)                         # (n, k, N)
        if v.dtype == mx.float64:
            dt, y = a64(self._dt64), a64(self._y64)
            r_ref = a64(self._yerr64 ** 2)
            xm = None if self._x_mean64 is None else a64(self._x_mean64)
            blk = _pow2(self.policy.hi_block)

            def ev(vv, resid):                  # refused as `hi` refuses
                a_ = self._evaluate(vv, dt, y, r_ref, xm, self._inst32, blk,
                                    True, uniq=self._uniq64, resid=resid)
                return _sanitize(self._refuse_ill_conditioned(
                    vv, self._refuse_outside_series(vv, a_)),
                    self._infeasible_pull(vv))
            with mx.stream(mx.cpu):             # tiled over chains, as `hi`
                blk_c = self.policy.hi_chain_block
                parts = [self._gram_polarised(v[c:c + blk_c], ev,
                                              cols[c:c + blk_c])
                         for c in range(0, n, blk_c)]
                g = mx.concatenate([q[1] for q in parts])
                worst = mx.concatenate([q[2] for q in parts])
                bad = mx.logical_or(mx.logical_not(mx.isfinite(worst)),
                                    worst <= _FAILED)
        else:
            _, g, worst = (self._gram_metal(v, cols) if self._metal_ok
                           else self._gram_polarised(v, self._raw_resid, cols))
            bad = worst <= _FAILED
        return mx.where(bad[:, None, None],
                        mx.array(float("nan"), dtype=g.dtype), g)

    def apply_inverse(self, v, Y):
        """``K^-1 Y`` in float64 NumPy for model-space rows ``v``: ``K`` as
        in :meth:`gram`; ``Y`` ``(N,)`` gives ``(n_chains, N)``, ``(N, k)``
        or ``(n_chains, N, k)`` gives ``(n_chains, N, k)``.  O(N k), from
        the state-space smoother that :meth:`predict` uses, and value only:
        for a differentiable quadratic form use :meth:`gram`.  As in
        :meth:`predict`, no chain is refused.  Not implemented with points
        held out.  See `anvilgp.predict.apply_inverse`.
        """
        from .predict import apply_inverse
        return apply_inverse(self, v, Y)

    def predict(self, v, t_pred, return_var: bool = True, channel=None,
                component=None):
        """The GP component's posterior at new inputs: ``(mean, var)``, each
        float64 NumPy ``(n_chains, len(t_pred))``, for model-space rows
        ``v``; ``var`` is None with ``return_var=False``.

        A multi-output term needs ``channel`` (one label or one per point)
        and takes ``component`` (a latent index, ``"channel"``, or None for
        the whole channel); see `anvilgp.predict.predict`.

        ``t_pred`` is in the data's coordinate ``t``, in any order.  The
        mean model and the noise are not included -- evaluate ``mean_fn``
        on the covariates that go with ``t_pred``, and add the noise
        variance for an observation-level band.  With a ``linear_basis``
        the linear parameters are integrated over their posterior.  O(N +
        M) by the state-space smoother, in float64 on the host, and
        separate from the likelihood: see :mod:`anvilgp.predict`.  No
        chain is refused: a chain the likelihood refuses (``kappa_max``)
        still gets its exact float64 answer, unlike :meth:`gram`'s NaN.
        With points held out (``held_out``) the GP is conditioned on the
        rest alone, so at a held-out point the mean is ``P r_S``, the GP
        component the likelihood applies there.
        """
        from .predict import predict
        v = np.asarray(v, dtype=np.float64)
        return predict(self, v, t_pred, return_var=return_var,
                       channel=channel, component=component)

    def linear_posterior(self, v):
        """The linear mean parameters' conditional posterior given ``v``:
        ``(mean (n_chains, p), cov (n_chains, p, p))``, float64 NumPy.

        Under a flat prior the generalised least-squares estimate
        ``C^-1 Phi^T K^-1 r`` and ``C^-1``; under a Gaussian prior
        ``N(mu, S)``, ``(C + S^-1)^-1 (Phi^T K^-1 r + S^-1 mu)`` and
        ``(C + S^-1)^-1``, which exist even when ``C`` is singular (under the
        flat prior a singular basis gets NaN).  Draws of beta for
        reporting are one Gaussian draw per posterior sample of ``v``.
        From one forward pass of the float64 filter, chunked over chains;
        see `anvilgp.predict.linear_posterior`.  (Until 2026-10-27 by
        polarising the float64 likelihood, 3-5x slower.)
        """
        from .predict import linear_posterior
        return linear_posterior(self, np.asarray(v, dtype=np.float64))

    def __call__(self, v: mx.array) -> mx.array:
        """float32 GP log-likelihood, offset by :attr:`log_norm_const`.

        A chain in a float32-infeasible corner gets a large-negative finite
        value **and a zero gradient**, which is what the brief asks for and
        what an adapting sampler needs.

        Sanitising the value is not enough to get the gradient.  ``_sanitize``
        routes a zero cotangent to the failed lanes, but the graph upstream
        of it has already produced an infinite or NaN derivative there, and
        ``0 * inf`` is NaN however the zero arrives.  The only way to stop it
        is to cut the graph, so the guard is a ``custom_function`` whose VJP
        *selects* zero on failed lanes rather than multiplying by it.

        The guard is an identity on the *input* ``v`` rather than a wrapper
        on the output, so it re-runs nothing: an earlier version wrapped the
        whole evaluation and cost an extra forward pass (~20%) on every
        gradient.  Neither path pays anything measurable now.

        The contract is one-way.  A rejected lane has a zero gradient; a
        zero gradient does not prove the lane was rejected, since the guard
        also zeroes a NaN that the backward produced on a healthy value.
        Stage R found one such point on the kernel path and fixed its cause
        (the Joseph-form update in the replay); the converse is now pinned
        by ``tests/test_metal.py::test_a_healthy_value_never_comes_with_a_dead_gradient``.
        """
        self._check_v(v)
        return self._guard(v)

    def log_prob_absolute(self, v: mx.array) -> mx.array:
        """Absolute log-likelihood, with the host constant added in float64.

        For parity tests and reporting -- never inside a sampler's hot loop,
        where the constant cancels and only costs precision.
        """
        out = self(v)                      # on whatever stream the caller set
        return mx.add(out.astype(mx.float64, stream=mx.cpu),
                      mx.array(self.log_norm_const, dtype=mx.float64),
                      stream=mx.cpu)

    def hi(self, v: mx.array, refuse: bool = True) -> mx.array:
        """Full-float64 CPU evaluation, tiled over CHAINS.

        A GP factorisation is global-sequential over data, so unlike
        ``ChunkedGaussianLogLike.hi`` this cannot tile the data axis -- it
        streams it in recursion order and tiles chains instead.

        By default this is the float64 value of the *same target* as
        :meth:`__call__`: chains that the float32 path refuses (past
        ``kappa_max``, or outside a convolution's series range) and lanes
        whose value is not finite get the same finite failure value.  That
        matters because anvil's ``reanchor_every`` writes this value into
        each chain's stored ``log_prob``: unguarded, it handed a refused
        chain a real likelihood (undoing the inward ratchet ``_sanitize``
        exists for) and a float64 NaN went straight in.

        ``refuse=False`` returns the raw float64 likelihood everywhere, for
        measuring float32 error where the float32 path refuses.
        """
        self._check_v(v)
        pol = self.policy
        n_chains = v.shape[0]
        blk = _pow2(pol.hi_block)
        out = np.zeros(n_chains, dtype=np.float64)
        dt = a64(self._dt64)
        y = a64(self._y64)
        r_ref = a64(self._yerr64 ** 2)
        xm = None if self._x_mean64 is None else a64(self._x_mean64)
        with mx.stream(mx.cpu):
            v64 = v.astype(mx.float64)
            for c in range(0, n_chains, pol.hi_chain_block):
                vb = v64[c:c + pol.hi_chain_block]

                def ev(vv, resid):
                    a_ = self._evaluate(vv, dt, y, r_ref, xm, self._inst32,
                                        blk, True, uniq=self._uniq64,
                                        resid=resid)
                    if refuse:
                        a_ = _sanitize(self._refuse_ill_conditioned(
                            vv, self._refuse_outside_series(vv, a_)),
                            self._infeasible_pull(vv))
                    return a_
                def ev_held(vv, resid, cols=None):
                    # Held out, the float64 value comes from the host
                    # filter over S with M as prediction points
                    # (`predict._smooth`), not from `_evaluate_masked`:
                    # that reduces each segment by its own tree and chains
                    # them in Python, ~27 ms a window (11.7 s for 64
                    # chains at 400 windows, N = 20000, where this is
                    # flat in the window count).  -> (ell, Gram, ell at a
                    # zero residual), the Gram over ``cols`` or the
                    # residual alone.
                    from .predict import _gram_grid, _smooth
                    hd = self._held
                    sp, mp = hd["s_pos_np"], hd["m_pos_np"]
                    z = cols
                    if z is None and resid is not None:
                        z = np.array(resid)[:, None, :]
                    o = _smooth(self, np.array(vv), _gram_grid(self),
                                return_var=False, gram=True,
                                cols=None if z is None else z[:, :, sp])
                    z_m, w_m = o["held"]
                    if z is not None:
                        z_m = z[:, :, mp]
                    d = z_m - o["mean"]
                    g = o["gram"] + np.einsum("nkm,nlm->nkl",
                                              d / w_m[:, None, :], d)
                    rr = self._yerr64 ** 2
                    ell0 = -0.5 * (o["logdet"] - np.sum(np.log(rr[sp]))
                                   + np.sum(np.log(w_m / rr[mp]), -1))
                    ell0, ell = a64(ell0), a64(ell0 - 0.5 * g[:, 0, 0])
                    if refuse:
                        f = lambda a_: _sanitize(                # noqa: E731
                            self._refuse_ill_conditioned(
                                vv, self._refuse_outside_series(vv, a_)),
                            self._infeasible_pull(vv))
                        ell0, ell = f(ell0), f(ell)
                    return ell, a64(g), ell0
                def gram64(vv, cols):
                    # The Gram from one pass of the float64 filter carrying
                    # every column (`predict._smooth`, as `linear_posterior`
                    # takes it), not by polarising `ev`: that was 1 + k(k +
                    # 1)/2 evaluations per chain -- 448 lanes for 64 chains
                    # at p = 2, 4288 at p = 10, where this is 64 and a
                    # pass.  The two agree to ~1e-11.  `hi` is a value, so
                    # nothing needs to differentiate it.
                    from .predict import _gram_grid, _smooth
                    hd = self._held
                    if hd is None:
                        ell0 = ev(vv, mx.zeros((vv.shape[0], self.n_data),
                                               dtype=mx.float64))
                    if isinstance(cols, tuple):    # (rc, phi), unscaled
                        rc_, ph_ = (np.array(x) for x in cols)
                        if ph_.ndim == 2:
                            ph_ = np.broadcast_to(ph_, rc_.shape + ph_.shape[1:])
                        z = np.concatenate(
                            [rc_[:, None, :], np.swapaxes(ph_, 1, 2)], 1)
                    else:
                        z = np.array(cols)                     # (n, k, N)
                    if hd is not None:
                        _, g, ell0 = ev_held(vv, None, z)
                        return ell0, g, ell0
                    out_ = _smooth(self, np.array(vv), _gram_grid(self),
                                   return_var=False, gram=True, cols=z)
                    return ell0, a64(out_["gram"]), ell0
                if self.linear_basis is not None:
                    acc = self._marginal(
                        vb, ev, y, xm, mx.array(self._noise_x64,
                                                dtype=mx.float64), r_ref,
                        gram_fn=gram64)[0]
                elif self._held is not None:
                    acc = ev_held(vb, None)[0]
                else:
                    acc = ev(vb, None)
                mx.eval(acc)
                out[c:c + vb.shape[0]] = np.array(acc, dtype=np.float64)
        return a64(out)

    def hi_absolute(self, v: mx.array, refuse: bool = True) -> mx.array:
        """float64 absolute log-likelihood.  The addition is pinned to the CPU
        stream: float64 does not exist on Metal, and the default stream is
        the GPU in any normal session."""
        return mx.add(self.hi(v, refuse=refuse),
                      mx.array(self.log_norm_const, dtype=mx.float64),
                      stream=mx.cpu)


def _mm(a: mx.array, b: mx.array) -> mx.array:
    """``a @ b`` for small trailing matrices as unrolled multiply-adds,
    which `mx.compile` fuses: a batched matmul of 2 x 2 blocks at 1024
    chains is a kernel launch apiece, and the multi-output front end has
    several (`GPLogLike._channel_front_end`)."""
    return sum(a[..., :, k:k + 1] * b[..., k:k + 1, :]
               for k in range(a.shape[-1]))


def _stack(elements) -> Element:
    """A list of elements stacked along a new axis 1, for `tree_reduce`."""
    return Element(*(mx.stack([getattr(e, f) for e in elements], axis=1)
                     for f in Element._fields))


def _auto_sub_block(m: int) -> int:
    """Default chunked-scan sub-block length.

    Chosen for *accuracy* first, speed second, because the two agree here.
    The fold inside a sub-block is a cheap rank-one composition; the tree
    above it is the expensive general one, and the general one is also
    where float32 loses digits -- it cancels three terms of order ``g^2``
    against each other, and ``g = y/sqrt(S)`` reaches ~100 on-model when
    the GP amplitude is 100x the error bars.  So the residual error scales
    with the *number* of general compositions, ``N / sub_block``.

    Measured on-model at N = 1e5, sigma_GP/yerr = 30, and at
    1024 chains x N = 1e4 for the wall times (interleaved, same window):

        sub_block     error        forward     value+grad
            16        -0.63         1.00x         1.00x
            32        -0.17         0.92x         1.06x
            64        -0.09         0.99x         1.38x
           128        -0.043        1.49x         2.20x

    32 is the knee: essentially free on both paths and 3.7x more accurate
    than 16.  Past it accuracy is still bought, but with real time.  Raise
    it by hand for a large, high-amplitude problem -- ``validate_precision``
    on your own data is the thing to trust, and it will say so.

    That table is a single SHO (m = 2, rho = 100 cadences, Q = 3).  Sums of
    terms also suffered a separate cancellation in the general composition
    until 2026-10-24 (docs/float32.md, section 7), so the default was
    re-checked after that fix, same N and amplitude, worst of two draws:

        sub_block       8       16      32      64      128
        m = 2         -0.63   -0.64   -0.18   -0.08   -0.04   (as above)
        m = 4  before -0.33   +0.57   -0.18   -0.44   -0.21
               after  +0.18   +0.18   +0.05   +0.04   +0.06
        m = 6  before -1.81   +1.62   -0.95   +0.10   -0.25
               after  -0.10   +0.02   +0.04   -0.01   +0.02

    32 still stands; what remains at m = 2 is the composites' stored
    log-normaliser, not the composition's arithmetic.  m >= 7 (the 64) was
    not re-measured.
    """
    if m <= 6:
        return 32
    return 64


#: longest block we will hand one thread, by state dimension.  A thread
#: walks its whole block sequentially, and macOS kills a command buffer
#: whose work it cannot preempt for too long ("Impacting Interactivity").
#: What it responds to is per-thread length, stretched by how many threads
#: share the GPU -- not total GPU time (459 ms of backward kernels in one
#: evaluation survive, a whole second at short blocks survives) and not
#: command-buffer packing.  The limit is stricter while the display is in
#: use, so the caps are set with the display busy (docs/boundary-plan.md,
#: II and III).  Per-observation work grows like m^3, so the safe length
#: falls as m rises.  Measured 2026-10-25 under display load, value +
#: gradient: m = 2 at 8192 and m = 3 at 2048 survive up to 4096 chains at
#: N = 1e5; m = 4 at 1024 is killed from ~224 chains at N = 1e5 and at 4096
#: chains even at N = 1e4, at 512 from 4096 chains, and at 256 survives
#: every case measured (up to 4096 chains at N = 1e5, 3.6 s).  (The earlier
#: cap of 1024 was set on a quiet machine.)  m = 6 (rotation + SHO) at 256
#: and at 128 is killed from 512 chains at N = 1e5, forward included, and
#: at 64 survives up to 4096 chains, with 8 per-instrument jitters too;
#: m = 5 (SHO + Matern-5/2) at 256 is killed from 512 chains and at 128
#: survives 4096 chains.  Each cap is half the shortest block killed.
#: Shorter blocks cost accuracy where the boundary carries it: m = 5 at
#: 20 s, s/e 100 is 0.36 posterior sigma at 256, 0.67 at 64.
#: Most columns (``p + 1`` for ``p`` marginalised linear parameters) the
#: kernel's multi-column filter takes (`GPLogLike._gram_metal`); above it
#: `_marginal` polarises.  Only a bound on the kernel's size: the filter
#: measured faster than polarisation at every k tried -- 1.5-3.3x from 4 to
#: 26 columns at m = 2, 4-62x from 4 to 21 at m = 6 (N = 4096 x 128
#: chains, 2026-10-26) -- and polarising 26 columns at m = 6 tripped the
#: GPU watchdog.
MAX_GRAM_COLS = 32

_MAX_METAL_BLOCK = {1: 8192, 2: 8192, 3: 2048, 4: 256, 5: 128}
_MAX_METAL_BLOCK_HI_M = 64


def _held_mask(t: np.ndarray, held_out) -> np.ndarray:
    """The boolean ``(N,)`` mask a ``held_out`` argument denotes: itself,
    or the union of its ``(t_lo, t_hi)`` windows (inclusive), each of
    which must contain a point.  See `GPLogLike._resolve_held_out`."""
    arr = np.asarray(held_out)
    if arr.dtype == bool:
        if arr.shape != t.shape:
            raise ValueError(f"held_out mask has shape {arr.shape}, "
                             f"expected ({t.size},)")
        return arr.copy()
    if (arr.ndim == 2 and arr.shape[1] == 2
            and np.issubdtype(arr.dtype, np.number)):
        mask = np.zeros(t.size, dtype=bool)
        for lo, hi in arr.astype(np.float64):
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError(
                    f"held_out window ({lo:g}, {hi:g}) is not finite")
            if lo > hi:
                raise ValueError(
                    f"held_out window ({lo:g}, {hi:g}) is reversed: give "
                    f"(t_lo, t_hi) with t_lo <= t_hi")
            inside = (t >= lo) & (t <= hi)
            if not inside.any():
                raise ValueError(
                    f"held_out window ({lo:g}, {hi:g}) contains no data "
                    f"point; windows are in the units of t")
            mask |= inside
        return mask
    raise ValueError(
        "held_out must be a boolean mask of shape (N,) or a list of "
        f"(t_lo, t_hi) windows; got an array of shape {arr.shape} "
        f"and dtype {arr.dtype}")


def _slot_map(lag: np.ndarray, blk_len: int, starts=None):
    """Index map from observation to per-lag adjoint slot, and back to lag.

    The backward kernel accumulates the propagator adjoints ``dPhi``,
    ``dQ`` in registers and flushes when the lag changes.  It flushed into
    a buffer with one slot per ``(chain, block, lag)``, which is fine when
    the timestamps have one cadence plus a lag per gap and N-sized when
    every spacing is distinct -- 40 GiB at 1024 chains x N = 1e5, which is
    why :data:`anvilgp.metal.MAX_ADJOINT_BUFFER_BYTES` has to refuse.

    Most of that buffer is never written: a block of 8192 observations can
    touch at most 8192 lags, and usually touches one or two.  This maps
    each observation to a slot indexed by the ``(block, lag)`` pair it
    actually uses, so the buffer is one slot per pair that occurs, at most
    ``min(n_blocks x n_lags, N)``.

    Returns ``(slot_id, slot_start, slot_lag)``:

    * ``slot_id[t]`` -- the slot observation ``t`` flushes to.
    * ``slot_start[b] .. slot_start[b+1]`` -- the slots block ``b`` owns.
      A thread zeroes exactly this range, so it must be contiguous, which
      is why the slots are ordered by ``(block, lag)``.
    * ``slot_lag[s]`` -- the lag slot ``s`` belongs to, for folding the
      slots back into a per-lag table.

    ``blk_len`` must be the block length the kernel is launched with; a
    map built for a different one silently misattributes every adjoint,
    with the *value* still correct because the forward never reads it.
    ``starts`` (``(n_blocks + 1,)``) places the blocks instead, as the
    held-out likelihood's kernels do (`metal._starts_src`).
    """
    n = int(lag.size)
    if starts is None:
        n_blocks = -(-n // int(blk_len))
        blk = np.arange(n, dtype=np.int64) // int(blk_len)
    else:
        starts = np.asarray(starts)
        n_blocks = int(starts.size) - 1
        blk = np.searchsorted(starts, np.arange(n), side="right") - 1
    stride = int(lag.max()) + 1
    key = blk * stride + lag.astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)      # sorted: (block, lag)
    slot_lag = (uniq % stride).astype(np.int32)
    slot_blk = (uniq // stride).astype(np.int32)
    slot_start = np.searchsorted(
        slot_blk, np.arange(n_blocks + 1, dtype=np.int32)).astype(np.int32)
    return inv.astype(np.int32), slot_start, slot_lag


#: Above this many blocks sharing one lag, fold through a padded table and
#: one ``mx.sum`` rather than one scatter per rank.  Which way round is
#: cheaper depends on the shape, and the two costs pull opposite ways: the
#: padded gather materialises ``n_chains x n_lags x max_rank x m^2``
#: floats, so it is right when ``n_lags`` is small and ``max_rank`` large
#: (a regular cadence: 3 lags over 98 blocks, a few kilobytes), and wrong
#: when ``n_lags`` is N and ``max_rank`` is 3 -- measured 4.9 GiB of
#: gather against 0.8 GiB of buffer at 256 chains x N = 1e5.  Grouping by
#: rank has no such intermediate but costs a launch per rank, so it wins
#: exactly when the ranks are few.  Both are reproducible.
_MAX_FOLD_RANKS = 8


def _lag_fold_plan(slot_lag: np.ndarray, n_lags: int):
    """How to fold per-slot adjoints back into a per-lag table, *reproducibly*.

    The obvious fold is one scatter-add on ``slot_lag``, and **MLX's
    scatter-add is not reproducible when indices repeat**: the accumulation
    order across threads is not fixed, so two identical calls differ in the
    last float32 digit.  Measured directly -- 14 slots over 3 lags is
    already enough -- while ``mx.sum`` over an axis is reproducible.  The
    per-lag adjoints used to come from such a sum, so scattering naively
    would have quietly cost the gradient its bit-reproducibility, and on
    the regular cadences that are the common case rather than on the
    irregular ones this work is about.

    A slot is a ``(block, lag)`` pair, so within one block every lag is
    distinct and a lag repeats only across blocks.  Ranking each slot
    within its lag gives a dense ``(n_lags, max_rank)`` table of slot
    indices, padded with a sentinel row of zeros, which folds in one
    ``mx.sum`` -- reproducible, and one launch rather than ``max_rank``.

    Where every timestamp spacing is distinct, each lag occurs in one or
    two blocks, so there are one or two groups.  A regular cadence stacks
    every block on the same handful of lags, and the padded table is then
    a few kilobytes.

    Returns ``("hybrid", (tiers, groups))`` when the slots stack deeper
    than twice :data:`_MAX_FOLD_RANKS` without qualifying as dense (see
    the code); otherwise ``("dense", table)`` of shape ``(n_lags, max_rank)`` only when
    the slots stack deeper than :data:`_MAX_FOLD_RANKS` **and** the padded
    table stays within 4x the slots it holds; ``("groups", [(slots, lags),
    ...])`` otherwise, each group having distinct lags so each scatter is
    reproducible on its own.  Both conditions matter: a mostly-regular
    cadence has a deep stack *and* a huge table, and takes the groups
    branch.
    """
    n_slots = int(slot_lag.size)
    if n_slots == 0:
        return ("dense", np.zeros((n_lags, 1), dtype=np.int32))
    order = np.argsort(slot_lag, kind="stable")
    ordered = slot_lag[order]
    rank = np.arange(n_slots) - np.searchsorted(ordered, ordered, side="left")
    max_rank = int(rank.max()) + 1

    # Dense only when the ranks are many *and* the padded table is not
    # much larger than the slots it holds.  Deciding on `max_rank` alone
    # (as this first did) sent a mostly-regular cadence with thousands of
    # odd spacings -- dominant lag in every block, every other lag in one
    # -- to the dense path, whose gather is `n_lags x max_rank` against
    # `n_slots` of buffer: measured 1.61x peak at N = 2e4, and the same
    # 10x-the-buffer intermediate stage C removed, at production shape
    # (stage R2).  Ten grouped launches are the right trade there.
    if max_rank > _MAX_FOLD_RANKS and n_lags * max_rank <= 4 * n_slots:
        table = np.full((n_lags, max_rank), n_slots, dtype=np.int32)
        table[ordered, rank] = order            # sentinel stays where absent
        return ("dense", table)

    if max_rank <= 2 * _MAX_FOLD_RANKS:
        return ("groups", [(order[rank == r].astype(np.int32),
                            ordered[rank == r].astype(np.int32))
                           for r in range(max_rank)])

    # Deep and ragged: a few lags in most blocks and many lags in one or
    # two, which a held-out fit with hundreds of windows produces on any
    # cadence that is not perfectly regular (every window is a block).
    # One group per rank was then one scatter pair per *block*: 1604
    # functional scatters of the whole table per gradient at 200 windows,
    # 16,000 at 2000 (2026-11-10 review, E3).  So the deep lags fold
    # densely, in tiers of similar depth (each table padded by under 2x),
    # and only the shallow remainder goes by rank -- at most
    # `_MAX_FOLD_RANKS` groups.  Every scatter still has distinct lags.
    counts = np.bincount(slot_lag, minlength=n_lags)
    deep = counts[ordered] > _MAX_FOLD_RANKS
    tiers = []
    tier_of = np.ceil(np.log2(np.maximum(counts, 1))).astype(np.int64)
    for tr in np.unique(tier_of[ordered[deep]]):
        sel = deep & (tier_of[ordered] == tr)
        lags_t = np.unique(ordered[sel])
        width = int(counts[lags_t].max())
        table = np.full((lags_t.size, width), n_slots, dtype=np.int32)
        table[np.searchsorted(lags_t, ordered[sel]), rank[sel]] = order[sel]
        tiers.append((lags_t.astype(np.int32), table))
    shallow = ~deep
    groups = [(order[shallow & (rank == r)].astype(np.int32),
               ordered[shallow & (rank == r)].astype(np.int32))
              for r in range(_MAX_FOLD_RANKS)
              if np.any(shallow & (rank == r))]
    return ("hybrid", (tiers, groups))


def _fold_plan_mx(kind, plan):
    """A `_lag_fold_plan` with its index arrays on the device."""
    pairs = lambda ps: [(mx.array(x), mx.array(y)) for x, y in ps]  # noqa: E731
    if kind == "dense":
        return kind, mx.array(plan)
    if kind == "groups":
        return kind, pairs(plan)
    return kind, (pairs(plan[0]), pairs(plan[1]))


#: Peak bytes MLX's backward through :meth:`Term.matrices` costs per byte of
#: the ``(n_chains, n_lags, m, m)`` table it produces.  The term algebra's
#: ~20 intermediates are each of table size and all are retained, and the
#: measured ratio is 25-47x (higher at small tables, where a fixed overhead
#: shows).  48 is the conservative end: over-estimating splits the backward
#: into more chunks than strictly needed, which is cheap, while
#: under-estimating lets the peak through, which is what this exists to stop.
_FRONT_END_RETENTION = 48
#: fewest backward chunks at which the front end's forward is chunked too
#: (`GPLogLike._metal_matrices`)
_FRONT_END_FWD_MIN_CHUNKS = 16

#: Target peak for one chunk of that backward.  Chosen from a measured
#: sweep at N = 2e4, 64 chains, an all-distinct cadence: the unchunked
#: backward is 1.82 GiB and 41 ms; this budget picks 4 chunks, which is
#: 0.57 GiB and 28 ms -- *both* smaller and faster, because the unchunked
#: allocation costs more in bandwidth than the extra launches cost in
#: overhead.  Chunking harder keeps shrinking the peak and starts costing
#: real time (16 chunks: 0.18 GiB and 127 ms), so this is deliberately not
#: the smallest achievable peak.
_FRONT_END_BUDGET_BYTES = 512 << 20
#: Most chunks, whatever the budget asks for.  Every chunk's backward is a
#: few hundred to a thousand small MLX arrays, and Metal allows 499,000
#: live buffers: MLX releases them only as command buffers complete, so
#: one evaluation with too many chunks dies with "[metal::malloc] Resource
#: limit (499000) exceeded" -- measured (2026-11-11, value + gradient,
#: compiled) between 768 and 1024 chunks for SHO + SHO, 512 and 768 for
#: rotation + SHO, 448 and 512 for that sum convolved; the budget alone
#: asks for 1228 at SHO + SHO, N = 1e5 x 1024 chains.  256 leaves 1.75x
#: under the heaviest of those.  Past it the retained intermediates
#: exceed the budget in proportion (2.5 GiB there, on 13 GiB of tables).
#: Not lower: SHO at N = 1e5 x 1024 asks for 292, and capped at 128 or
#: 64 on a machine short of memory its value + gradient slowed from a
#: steady 6-9 s a call to 25 and 54 s by the fifth (same 15.0 GiB peak).
_FRONT_END_MAX_CHUNKS = 256

def _front_end_chunks(n_chains: int, n_lags: int, n_state: int) -> int:
    """How many lag-chunks to split the term front end's backward into.

    Returns 1 -- meaning "do not chunk" -- for every table small enough to
    backpropagate in one piece, which is every regular cadence: one cadence
    plus a lag per gap is a handful of rows whatever N is.  Chunking those
    would cost 1.8x on the front end to save memory that is already
    negligible (measured 0.009 GiB at 1024 chains x N = 1e5).

    It only bites on a cadence whose every spacing is distinct, where the
    lag table degenerates to one row per observation and its backward
    reaches 75 GiB at production size.
    """
    table = 2 * n_chains * n_lags * n_state * n_state * 4
    # Known limitation: `_core_vjp` holds c_phi and c_q -- one full table
    # each -- live across the whole chunk loop and slices them per chunk,
    # so ~`table` bytes are a floor on peak that no chunk count reduces.
    # The budget below covers only the *retained intermediates*, so the
    # achieved peak is roughly the budget plus that floor: small at
    # N = 2e4, where this was validated, and ~6 GiB at 1e5 x 1024 chains.
    # Subtracting the floor here would raise the chunk count, and the
    # docstring's own measurements show chunking harder costs real time
    # (16 chunks: 127 ms against 28 ms at 4), so it is documented rather
    # than "fixed" without a measurement to justify the trade.
    want = _FRONT_END_RETENTION * table
    if want <= _FRONT_END_BUDGET_BYTES:
        return 1
    # Bounded by one lag per chunk and nothing coarser.  A floor of 64
    # lags per chunk was here first, "so a chunk stays worth a launch";
    # it silently overrode the budget above ~1365 chains at m = 4 (a chunk
    # is n_chains x lags x m^2, so few lags is plenty of work at many
    # chains), returning 1 with the estimate 3x over budget (stage R2).
    n = -(-want // _FRONT_END_BUDGET_BYTES)
    return max(1, min(n, n_lags, _FRONT_END_MAX_CHUNKS))


def _flatten(out):
    """Arrays out of nested lists / tuples, and how to put them back."""
    if isinstance(out, (list, tuple)):
        parts = [_flatten(o) for o in out]
        flat = [a for f, _ in parts for a in f]
        kind = type(out)
        sizes = [len(f) for f, _ in parts]
        builders = [b for _, b in parts]

        def build(arrs):
            res, k = [], 0
            for n, b in zip(sizes, builders):
                res.append(b(arrs[k:k + n]))
                k += n
            return kind(res)
        return flat, build
    return [out], lambda arrs: arrs[0]


def _float64_bridge(fn):
    """``fn(p, *rest)`` evaluated in float64 on the host when ``p`` is
    float32, forward and VJP, then rounded back to float32; outputs may be
    nested lists of arrays.  ``rest`` (the lags) carries no gradient."""
    shape = {}

    @mx.custom_function
    def bridged(p, *rest):
        with mx.stream(mx.cpu):
            out = fn(p.astype(mx.float64),
                     *[x.astype(mx.float64) for x in rest])
            if out is None:             # e.g. no correction: nothing to carry
                shape["build"], shape["none"] = (lambda arrs: None), True
                return (mx.zeros((1,), dtype=mx.float32),)
            flat, build = _flatten(out)
            shape["build"], shape["none"] = build, False
            return tuple(o.astype(mx.float32) for o in flat)

    @bridged.vjp
    def bridged_vjp(primals, cotangents, outputs):
        # a single-argument custom_function gets its primal bare, not in a
        # tuple; normalise both
        prim = list(primals) if isinstance(primals, (list, tuple)) \
            else [primals]
        cots = list(cotangents) if isinstance(cotangents, (list, tuple)) \
            else [cotangents]
        p, rest = prim[0], prim[1:]
        with mx.stream(mx.cpu):
            r64 = [x.astype(mx.float64) for x in rest]

            if shape["none"]:
                dp = mx.zeros(p.shape, dtype=mx.float64)
            else:
                def f(pp):
                    return _flatten(fn(pp, *r64))[0]
                _, (dp,) = mx.vjp(f, [p.astype(mx.float64)],
                                  [c.astype(mx.float64) for c in cots])
            return (dp.astype(mx.float32),
                    *[mx.zeros_like(x) for x in rest])

    def call(p, *rest):
        flat = bridged(p, *rest)
        flat = list(flat) if isinstance(flat, (list, tuple)) else [flat]
        return shape["build"](flat)
    return call


class _Float64FrontEnd:
    """A convolved term whose lag-table functions run in float64.

    A :class:`~anvilgp.terms.TermConvolution`'s formal state-space form
    forms ``Q = P_inf - Phi P_inf Phi^T`` by subtraction (float32.md, rule
    1's documented exception), and in float32 that costs ~10x the
    unconvolved term's error on bright data: value sd 0.185 against 0.021
    across a posterior with the same tables computed in float64, and a
    gradient 1.3 posterior sigma off at one block against 0.07
    (docs/boundary-plan.md, VI).  So ``matrices`` and ``matrices_blocks``
    evaluate in float64 on the host when called with float32 parameters --
    one small table per chain and distinct lag -- and everything else is the
    wrapped term's.  Only those two: bridging ``p_inf_blocks`` and
    ``diag_correction`` as well changed nothing measurable (one block,
    0.08 -> 0.07 sigma) and costs as much again.  Float64 calls (the
    ``.hi`` path) go straight through.
    """

    _BRIDGED = ("matrices", "matrices_blocks")

    def __init__(self, term):
        self._term = term
        # looked up per call, not bound here, so a method replaced on the
        # term or its class afterwards is the one that runs
        self._bridges = {
            name: _float64_bridge(
                lambda p, *rest, _n=name: getattr(self._term, _n)(p, *rest))
            for name in self._BRIDGED}

    def __getattr__(self, name):
        attr = getattr(self._term, name)
        if name not in self._BRIDGED:
            return attr

        def call(p, *rest):
            if p.dtype != mx.float32:
                return attr(p, *rest)
            return self._bridges[name](p, *rest)
        return call


def _check_param_map(pm, term) -> None:
    """Refuse a parameter map that does not fit its term or its own
    ``n_dim``, at construction.  Each of these was accepted and either
    ignored (extra kernel entries), failed in a broadcast at the first
    call (too few; an index out of range gave "Shapes (2,0) and (1,120)")
    or made every chain the failure value (a zero or NaN reference)."""
    if len(pm.kernel) != term.n_params:
        raise ValueError(
            f"param_map.kernel has {len(pm.kernel)} entries but "
            f"{type(term).__name__} has {term.n_params} parameters "
            f"({', '.join(term.param_names)})")
    for what, entries in (("kernel", pm.kernel), ("jitter", pm.jitter),
                          ("offset", pm.offset)):
        for i, k in enumerate(entries):
            if k.link == "const":
                if not np.isfinite(k.value):
                    raise ValueError(
                        f"param_map.{what}[{i}] has a non-finite value")
                continue
            if (k.index is None or isinstance(k.index, bool)
                    or not isinstance(k.index, (int, np.integer))
                    or not 0 <= k.index < pm.n_dim):
                raise ValueError(
                    f"param_map.{what}[{i}] reads column {k.index!r} of v, "
                    f"which has n_dim = {pm.n_dim} columns (0 to "
                    f"{pm.n_dim - 1})")
            if not np.isfinite(k.ref) or not np.isfinite(k.scale):
                raise ValueError(
                    f"param_map.{what}[{i}] has a non-finite reference")
            if k.link == "log" and not k.ref > 0:
                raise ValueError(
                    f"param_map.{what}[{i}] has link 'log' and reference "
                    f"{k.ref!r}: it must be positive (the parameter is "
                    f"ref * exp(v))")


#: lag-0 kappa (`GPLogLike._tie_kappa`, ``max_c k0_c / r``) past which a
#: multi-output fit with tied samples is refused on the MLX path.  Its
#: dense information-form composition (docs/float32.md, section 7) loses
#: far more at the zero-lag steps ties make than the replayed kernel does:
#: data drawn at each setting, N = 4000 epochs, error against float64 was
#: <= 0.09 log-units at sigma/yerr = 10 (lag-0 kappa <= 1.4e2) with two or
#: five tied channels, up to 16 at 100 (1e4), up to 137 at 1e3 and up to
#: 6.6e3 at 1e4, where the kernel stayed within 0.09 throughout
#: (benchmarks/multi_output_kappa_map.py, 2026-12-01).
_MLX_TIED_KAPPA_MAX = 1e3


#: largest reference-point spectral ``||F delta||`` at which a convolved
#: term takes the square-root boundary.  Clamping Q's negative part skews
#: the entry states the value is replayed from as that part grows: value sd
#: across a posterior, s/e = 100, against one block's -- 0.002 vs 0.000 at
#: 0.25, 0.006 vs 0.000 at 0.41, 0.027 vs 0.000 at 0.99, 0.074 vs 0.001 at
#: 1.98 -- while the dense boundary measured 0.00 sigma / 0.001 at 0.41,
#: 0.99 and 1.98 (docs/boundary-plan.md, VI).  The dense boundary's own
#: failure is at small ||F delta|| and high s/e (10 sigma at 0.007).
_SQRT_FDELTA = 0.5


#: per-chain ``||F delta||`` (the series check's norm, largest generator
#: entry times the exposure) past which a convolved term on the
#: square-root boundary is refused.  `_SQRT_FDELTA` gates the *reference*
#: point; a chain that walked on kept the boundary and its float32 value
#: went wrong with no signal.  Convolved SHO, N = 2000, 256-point blocks,
#: Q from 0.05 to 3 at s/e 10 and 100, against float64 (2026-11-10): at
#: most 3.4e-3 log-units up to 3.2 for every Q, then 0.08 at 3.6, 0.2 to
#: 0.6 at 4 to 4.5, 2.7 at 5, and -110 at 7.3 (N = 1500, Q = 0.07); the
#: rotation term the same from 4.1.  The dense boundary stayed within
#: 3e-3 over the whole series range on the same draws, so a posterior
#: that lives out there wants ``GPPolicy(metal_boundary="dense")``.
_SQRT_CHAIN_FDELTA = 3.0


#: convolved member types that take the square-root boundary.  Inside the
#: ``_SQRT_FDELTA`` guard their leaf's white-noise part ``r + c`` stays
#: positive (``c >= 0``) and both the value and the gradient are measured.
#:
#: The Matern terms were here from 2026-10-25 to 2026-11-10, on a
#: *gradient* measurement (bright TESS 2-min data, s/e 100, per posterior
#: sigma: SHO + Matern-3/2 0.05 against the dense boundary's 2.06,
#: Matern-5/2 at rho = 1 d 0.04 against 1.38).  Nobody had mapped the
#: *value*.  Clamping ``Q``'s negative part costs a Matern far more of it
#: than an SHO: a convolved Matern-5/2 at N = 2000, cadence 0.03, exposure
#: 0.02, s/e 10 was 1.4e-2 log-units from float64 at the reference point
#: (``||F delta||`` = 0.07) and 7.5 at rho = 0.485 (0.28), where the dense
#: boundary held 1e-4; over rho/exposure 30 to 1000 and s/e 10 to 1000 it
#: was 1e-2 to 0.3 against 2e-4 to 6e-3, and Matern-3/2 9e-2 against 7e-4
#: at 0.42.  A wrong value corrupts every sampler and a coarse gradient
#: only slows the gradient ones, so they are back on the dense boundary,
#: and that gradient floor on bright data is the known cost.
#:
#: `RealTerm`'s ``c`` reaches -0.17 k(0), ``r + c`` goes negative and the
#: leaf has no real square root, so it keeps the dense boundary, which
#: measured fine on it.
_SQRT_CONVOLVED = (SHOTerm, RotationTerm)


def _convolution_takes_sqrt(inner: Term, ref_fdelta: float | None) -> bool:
    """Whether a convolved ``inner`` can use the kernel's square-root block
    boundary.  The boundary needs a factor of ``Q``; a convolved term's is
    formally indefinite, and `metal.q_factor` clamps the negative part.
    With the lag table in float64 (`_Float64FrontEnd`) that is measured
    within 1.2-2x of exact boundaries for SHO and rotation terms -- 0.47
    against 0.33 posterior sigma on a TESS 2-min convolved rotation at
    s/e = 100, where the dense boundary is 10 -- and their exposure
    correction is non-negative everywhere in the validated range.  A
    real-type member's correction is negative and can push the leaf
    variance below zero (`RealTerm`: NaN), and the Matern terms' *value*
    is wrong by up to several log-units under the clamp
    (`_SQRT_CONVOLVED`), so anything else keeps the dense boundary
    (docs/boundary-plan.md, VI).  And only while ``Q``'s negative part is
    small, which it is below ``_SQRT_FDELTA`` at the reference point.  A
    chain that walks well past it keeps the square-root boundary (the
    choice is fixed at construction) and is refused beyond
    ``_SQRT_CHAIN_FDELTA``."""
    members = inner.terms if isinstance(inner, TermSum) else (inner,)
    return (all(isinstance(t, _SQRT_CONVOLVED) for t in members)
            and ref_fdelta is not None and ref_fdelta <= _SQRT_FDELTA)


class MetalDefaultNotice(UserWarning):
    """Which likelihood path ``GPPolicy(metal=None)`` chose.  Issued once
    per process and per outcome; filter it to silence it."""


_METAL_NOTICES: set = set()


def _notice_metal_choice(ok: bool, why: str) -> None:
    """Say once per process what the default chose.  The default moved
    from the MLX path to the kernel on 2026-10-25, so float32 numbers and
    timings changed under scripts that never asked for either; this is
    the signal that they did."""
    key = "kernel" if ok else f"mlx: {why}"
    if key in _METAL_NOTICES:
        return
    _METAL_NOTICES.add(key)
    if ok:
        msg = ("anvilgp: using the fused Metal kernel, the default since "
               "2026-10-25 (GPPolicy(metal=None)); GPPolicy(metal=False) "
               "selects the MLX path.")
    else:
        msg = (f"anvilgp: using the MLX path because the fused kernel "
               f"cannot serve this problem ({why}); on bright, densely "
               f"sampled data its float32 value varies more across the "
               f"posterior (docs/float32.md, section 7).")
    warnings.warn(msg, MetalDefaultNotice, stacklevel=4)


#: Many distinct lags shorten the automatic block (`_auto_metal_block`):
#: past `_MANY_LAGS` it is at most `_MANY_LAGS_BLOCK`; past
#: `_SOME_LAGS`, the same wherever the regular rule would give more than
#: `_SOME_LAGS_KEEP`.
_MANY_LAGS = 4096
_MANY_LAGS_BLOCK = 256
_SOME_LAGS = 1024
_SOME_LAGS_KEEP = 2048


def _auto_metal_block(n_data: int, n_state: int = 2, n_lags: int = 0) -> int:
    """Default observations per kernel thread.

    Two costs pull against each other: a longer block means fewer, longer
    sequential walks in registers (good, the kernel's whole point), but also
    fewer threads to fill the GPU with (bad below a few thousand threads).
    Aim for a few dozen blocks per chain -- N/12 rounded to a power of two --
    then cap by state dimension so a single thread cannot run long enough
    for the GPU watchdog to kill the command buffer.

    Measured, whole compiled path at 1024 chains, interleaved in one window:

        N        512    1024    2048    4096    8192   16384    rule
        1e4      3.5     2.9     3.1                            1024
        3e4      6.7     6.2     4.9     5.7                    2048
        1e5     17.5    17.2    17.2    16.6    13.3    22.2     8192

    and at m = 4 (SHO + SHO, value + gradient, ms, 2026-10-25, display in
    use; the cap binds at every N):

        N = 1e4,  256 chains:  256:40.5   512:48.2   1024:74.6
        N = 1e4, 1024 chains:  256:113    512:115    1024:101
        N = 1e4, 4096 chains:  256:369    512:374    1024: KILLED
        N = 1e5, 1024 chains:  256:978    512:929    1024: KILLED
        N = 1e5, 4096 chains:  256:3557   512: KILLED

    and at m = 6 (rotation + SHO, 512 chains, N = 1e5, display in use):
    256 and 128 KILLED, value + gradient 5373 at 64 and 7285 at 32; m = 5
    at 256 KILLED.  The rule's floor is the cap itself, not 256, above
    m = 4.

    The uncapped rule picked 8192 at N = 1e5 for every m, which is a hard
    failure at m = 4 rather than a slow path; the cap was 1024 until
    2026-10-25, set on a quiet machine.

    Those caps were set on regular cadences, where a thread reads the
    same table row at every step and its backward flushes a lag's adjoint
    once a run.  With many distinct lags every step reads another row and
    flushes another slot, the walk is slower, and long blocks are killed.
    N = 1e5 x 1024 chains, m = 2, compiled calls back to back, display in
    use (2026-11-11), ``value calls / value + gradient calls`` survived or
    the call it was KILLED at:

        lags / block   8192            4096   2048        1024           512     256
          601          60/40
         1025          160/110 (4 runs)
         1281          K@26; 20/40 ok                                             20/40
         1538          K@0, K@17       K@0    K@10        5/20                    5/20
         2049          K@0, K@2        K@0    K@0         65/60          60/40    5/20
         3074          K@0             K@3    K@7         5/20                    5/20
         4096          K@0             K@4    K@5         5/20; K@1      60/40    5/20
         8194          value K@28
        16354          value 30 ok
        31270          value K@6
        99591 (all)    value K<5 (x7)         value K@4   value K@23     30/-     270/12

    (kills are of value + gradient unless marked; at 1024 and 2048 with
    all lags distinct, once in four runs of 30 and once in two of 8).

    The term front end alone survived 120 calls at 99591 lags, so it is
    the kernels.  At N = 20000 x 1024 the regular rule's 2048 ran clean at
    2001 and at 19980 lags, so thread count matters too.  Hence: past
    `_MANY_LAGS` lags at most `_MANY_LAGS_BLOCK`, which is free there (N =
    20000 x 1024, all distinct: value 121 / 122 / 120 ms and value +
    gradient 431 / 419 / 416 at 1024 / 512 / 256; the front end is most
    of the call); past `_SOME_LAGS`, the same where the regular rule
    gives more than `_SOME_LAGS_KEEP`.  In that middle range the short
    block is what runs at all, and it costs memory: the adjoint buffer is
    one slot per (block, lag) pair that occurs, so 1281 lags at N = 1e5
    x 1024 is 3.5 GiB of value + gradient at 8192 (when it survives) and
    14.6 at 256.
    """
    target = max(1.0, n_data / 12.0)
    p = 1
    while p * 2 <= target:            # largest power of two <= target
        p *= 2
    if target - p > 2 * p - target:   # round to the *nearest*, not up
        p *= 2
    cap = _MAX_METAL_BLOCK.get(n_state, _MAX_METAL_BLOCK_HI_M)
    blk = max(min(256, cap), min(cap, p))
    if n_lags > _MANY_LAGS or (n_lags > _SOME_LAGS and blk > _SOME_LAGS_KEEP):
        blk = min(blk, _MANY_LAGS_BLOCK)
    return blk


def _pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _sanitize(x: mx.array, pull: mx.array | None = None) -> mx.array:
    """Positive-definiteness failure is a defined, finite outcome.

    With 4096 chains, warmup *will* visit float32-infeasible corners --
    sigma_GP/yerr of 10-300 with a timescale far above the cadence makes the
    innovation-variance update a catastrophic cancellation, and ``phi``
    rounds to exactly 1.0 for ``c dt <~ 6e-8``.  A chain that lands there
    must get a large-negative *finite* log-likelihood and be rejected, not
    a NaN that poisons the whole ensemble's adaptation.

    This makes the **value** finite.  It does not on its own make the
    gradient finite: ``mx.where``'s VJP does route an exactly-zero
    cotangent to the failed lane, but the graph above has already produced
    an infinite derivative there, and ``0 * inf`` is NaN however the zero
    arrives.  Cutting that is the input-side guard's job; see
    :meth:`GPLogLike.__call__`.

    **The failure value slopes back towards the reference point** when
    ``pull`` is given: ``-1e30 * (1 + pull)``, with ``pull`` a chain's
    distance from ``v = 0`` over the GP's own columns.  A constant ``-1e30``
    made the infeasible region perfectly flat, and a flat region is not a
    rejection: a sampler accepts moves *within* it and drifts.  That was
    masked until anvil made its bounded log-Jacobian finite (it had been
    exactly ``-inf`` past ``|u| ~ 18``, an accidental wall); after that,
    stretch walkers started in the infeasible region diffused to
    ``|u| ~ 1e11`` and never came back -- 11 of 32 in
    `test_chains_started_in_the_infeasible_region_recover`, proven causal by
    restoring the old Jacobian in-process.

    Three constraints fix the form, and each rules out the obvious
    alternative:

    * **It must never beat a real likelihood**, so the magnitude stays at
      ``1e30`` and every ``<= -1e29`` test still means "failed".
    * **The slope must survive float32 at that magnitude**, which an additive
      one cannot -- ``-1e30 + (-120) == -1e30`` exactly, which is the bug.
      Hence relative: a change of ``1e-7`` in ``pull`` is resolvable.
    * **It must carry no gradient.**  The derivative of ``-1e30 * pull`` is
      of order ``1e30`` and would wreck an HMC trajectory, so ``pull`` is
      ``stop_gradient``-ed and a failed lane keeps the exactly-zero gradient
      it always had.  The slope acts through *values* alone.

    That last choice buys the property the change is verified against: a
    chain that never enters the infeasible region sees **bit-identical**
    values and gradients, so no posterior can move.  Only recovery changes --
    both samplers now ratchet inwards, accepting moves towards the reference
    (a gain of order ``1e30``) and rejecting moves away.
    """
    bad = mx.logical_not(mx.isfinite(x))
    safe = mx.where(bad, mx.zeros_like(x), x)
    if pull is None:
        sentinel = mx.full(x.shape, _LARGE_NEGATIVE, dtype=x.dtype)
    else:
        sentinel = _LARGE_NEGATIVE * (1.0 + pull.astype(x.dtype))
    return mx.where(bad, sentinel, safe)
