# Plan: multi-output (coregionalised) GPs

**Agreed 2026-11-30: phases 0-3, then pause and decide 4-6 on the
measurements.  4-6 agreed 2026-12-01; all phases done 2026-12-01.** Prompted by a feature proposal
for the linear model of coregionalisation (LMC) in state-space form.
Scoped as a general library feature: several channels (bands, wavelength
bins, instruments, RV + activity indicators) driven by shared processes,
each channel with its own scaling.

## The model

    f_c(t) = sum_q a_{c,q} g_q(t) + h_c(t)
    y_{c,i} = f_c(t_i) + mean_c + eps_{c,i}

    K_cc'(t,t') = sum_q a_{c,q} a_{c',q} k_q(t,t') + delta_cc' k_{h_c}(t,t')

`g_q` are latent processes shared by every channel, `a_{c,q}` the
loadings, `h_c` optional processes belonging to one channel.

## The construction

All channels are merged into one time-ordered stream; each datum carries
a channel index.  The state is the stack of every latent and every
channel process (block-diagonal `Phi`, `Q`, which `TermSum` already
builds).  The only new thing is the observation vector, which depends on
the datum's channel:

    h_i = [ a_{c,1} h_1, ..., a_{c,Q} h_Q, 0, ..., h_{h_c}, ..., 0 ],  c = channel(i)

So `h` becomes a table of one row per channel, `(n_chains, C, m)`, and a
fixed `(N,)` channel index.  Simultaneous samples are tied timestamps,
which are already legal everywhere (`dt = 0` gives `Phi = I`, `Q = 0`
exactly).  Cost is O(N m^3) with m the stacked state size.

Checked before any library code was touched (2026-11-29):

- **Exactness.**  A float64 host filter on the merged stream with a
  per-channel `h` matched the dense LMC likelihood to 1e-7 or better in
  seven cases: tied and untied sampling, 1-5 channels, 1-3 latents, with
  and without channel terms, m up to 16.
- **Cost**, by proxy (existing kernels, fixed `h`, tied timestamps, 1024
  chains, quiet GPU; Matern-3/2, SHO within a few percent):

  | 2 channels x 2000 points | m | value | value + gradient | vs 2 independent fits |
  |---|---|---|---|---|
  | one channel alone, N = 2000 | 2 | 1.25 ms | 2.48 ms | -- |
  | shared latent only | 2 | 1.75 ms | 3.88 ms | 0.70x / 0.78x |
  | latent + one 2-state process | 4 | 20.3 ms | 41.6 ms | 8.1x / 8.4x |
  | latent + a term per channel | 6 | 129 ms | 244 ms | 51x / 49x |

  At 20,000 points per channel: about 1x at m = 2, 10-13x at m = 4,
  75-97x at m = 6.  Five channels give the same ratios.

The consequence shapes the plan: **shared latents with per-channel
loadings cost nothing; channel-specific processes cost 8x to 100x**,
because they add states and the kernel's cost climbs faster than m^3
past m = 4.  The "Kronecker fast path" of the proposal (identical times,
one latent, no channel terms) is not a separate path: it is the general
route at the latent's own state size.

## API

    term = ag.MultiOutput(latent=[ag.SHOTerm()], n_channels=3)
    term = ag.MultiOutput(latent=[ag.Matern32Term()],
                          channel_terms=[ag.Matern32Term(), None])
    gt = make_target(term, t, y, yerr, channel=ch, ...)

- `MultiOutput` is a `Term`.  Its `n_state` is the stacked size, its
  `param_names` are the members' parameters and then the loadings, and it
  adds one method, `obs_table(p) -> (n_chains, C, m)`.  A `None` in
  `channel_terms` gives that channel no process of its own.
- `channel` is an `(N,)` integer array.  `t` stays sorted ascending over
  the merged stream; ties in any channel order.
- **Per-channel jitter, offsets and means need nothing new.**  `channel`
  doubles as `instrument` unless one is given, so `n_jitter = C`,
  `n_offset = C`, a `noise` model and a `linear_basis` all work per
  channel as they do per instrument today.
- `predict(v, t_pred, channel=c)` predicts channel `c` at any times,
  conditioned on every channel's data (cross-channel prediction is the
  same call).  `component=q` returns one latent alone.

### Parameterisation (agreed: loadings are channel ratios)

The latent amplitude and the loadings are degenerate, and so is the sign
of each latent.  Gauge: each latent keeps its own sampled amplitude
(`sigma`, as in the single-output term), its loading on channel 0 is
fixed at 1, and the other loadings are signed ratios to channel 0,
sampled linearly (`KernelParam` already has the `linear` link).  The
loadings then read directly as channel ratios, which is what a chromatic
comparison wants, and one channel reduces exactly to the single-output
term with no reparameterisation.  The sign of each latent is fixed by the
channel-0 loading being +1.  The limit of this gauge: a latent absent from
channel 0 has unbounded ratios elsewhere.  `MultiOutput(ref_channel=...)`
chooses which channel carries the fixed loading (default 0), and the
docstring says to pick one where every latent is present.  Same-type latents are ordered by
timescale through the existing `order_groups`.  Default bounds for the
loadings come from each channel's own rms, as `default_hypers` does for
`sigma` today.

### Refused at first, with a message that says why

- a `TermConvolution` inside or around a `MultiOutput` (channels may
  have different exposures, and `P_inf` is no longer the identity);
- `held_out` together with `MultiOutput` (agreed to stay refused until
  someone asks);
- on the kernel, a stacked m > 6: the MLX path takes it, with a notice.

## Phases

Each phase ends with the whole suite green, committed and pushed.  The
single-output paths are a gate throughout: values bit-identical, timings
within noise on a quiet GPU.

### 0. Term, oracle, float64 value

- `MultiOutput`, `channel=`, the parameter gauge, default hypers and
  priors, the refusals.
- `oracle.dense_lmc_covariance` / `dense_lmc_loglike` / `dense_lmc_predict`.
- `hi` (the float64 reference) through the host filter with a per-datum
  `h`.
- Tests: the dense oracle on random problems (unequal sampling per
  channel, ties, Q = 1..3, C = 2..5); one channel recovers the
  single-output likelihood bit for bit; zero loadings recover the sum of
  independent per-channel likelihoods.
- A third, independent check for Q = 1 with no channel terms: dividing
  each channel's residual and noise by its loading turns the problem into
  a single-output GP plus `-sum_c n_c log|a_c|`, which the existing code
  already computes.

### 1. MLX path, complete

- `leaf_elements` and the blocked leaves take `h` per datum (a gather of
  the table by the channel index); value and autodiff gradient in
  float32.
- `gram`, the linear marginalisation, `apply_inverse`,
  `linear_posterior`, `predict` with `channel=` and `component=`.
- Tests: gradients against finite differences of `hi`; predictions
  against the dense oracle, own-channel and cross-channel; a dead-gradient
  check on every loading (review class from 2026-09).

After this phase the feature is whole and correct, at MLX-path speed.

### 2. Fused kernel: value and gradient

- The scan kernel and its backward read `h` from the table by channel
  inside the loop instead of once per thread.
- **Single-output code generation must not change.**  The per-channel
  read is a compile-time variant, selected only when C > 1 (deleting dead
  code slowed this kernel once; adding live code can too).
- The backward accumulates the `h` cotangent per channel, which is C x m
  extra floats per thread.  Measure it; if it spills registers, write the
  cotangent per block to a buffer instead.
- Gate: two channels x 2000 points, one shared latent, 1024 chains,
  within 1.3x of the proxy above (1.75 ms value, 3.88 ms value +
  gradient); single-output bit-identical and untimed changes under 2%.

**Done 2026-12-01, by another route: no kernel source changed.**  Each
datum's state is expressed in its channel's frame ``x' = s_c M_c x``,
with ``M_c`` the rotation in the plane of ``h_ref`` and ``h_c`` that takes
one direction to the other and ``s_c`` a signed scale, so that ``h_ref
x' = h_c x``: every channel is then observed through the reference
channel's ``h`` and the kernel sees a single-output problem
(`GPLogLike._channel_frames`).  The frames go into the lag table, whose
rows become the distinct (lag, previous channel, channel) triples, row
``k`` holding ``(s_c / s_c') M_c Phi M_c'^T`` and ``s_c^2 M_c Q M_c^T``;
row 0 is the first datum's ``s^2 I`` (`_channel_front_end`).  Exact (an
invertible change of basis), and a rotation times a scalar costs float32
nothing: the kernel's float32 value sits on float64 at or below the MLX
path's, and kernel and MLX gradients agree to ~1e-6 relative (1e-5 with
a marginalised basis).  ``s_c`` is signed so the rotation's angle is at
most 90 degrees, away from the formula's pole; it is the identity on the
reference channel and on any positive multiple of ``h_ref``.  A channel
whose ``h`` vanishes (no process of its own, loading exactly 0) is
floored at 1e-12 of the reference norm.  Single-output kernel code is
untouched, so its values and gradients are bit-identical.

A first version divided each channel's residual and noise by ``s_c``
instead of scaling the state: exact too, but per-datum arrays and a log
correction cost 1.46x / 1.59x the proxy at the gate.  `kappa` reading the
front end's ``Q`` and ``h`` table rather than rebuilding the term's
matrices, and the front end's 2 x 2 products written as fused
multiply-adds, took the rest.

Measured (1024 chains, quiet GPU, probe 72.7-74.7 ms; Matern-3/2 latent,
tied samples, one jitter per channel, value / value + gradient, ms):

| points x channels | single-output, same jitters | multi-output | ratio |
|---|---|---|---|
| 2000 x 2 | 1.89 / 4.00 | 2.12 / 4.52 | 1.12 / 1.13 |
| 2000 x 5 | 4.46 / 8.70 | 4.97 / 10.87 | 1.12 / 1.25 |
| 20000 x 2 | 16.38 / 33.20 | 16.57 / 33.98 | 1.01 / 1.02 |
| 20000 x 5 | 37.97 / 76.33 | 40.76 / 90.40 | 1.07 / 1.18 |

Gate (2 x 2000, against the proxy's single jitter, 1.75 / 3.88): 2.25 /
4.76, 1.29x / 1.23x -- passed.  What remains at five channels is in the
backward kernel itself (61.6 -> 75.1 ms at 20000 x 5): it flushes its
per-row adjoint accumulator when the row changes, and rows keyed by the
channel pair change at every point of a five-channel cadence, against
two in five single-output.  The channel-term cases (m = 4, 6) are within
1.01-1.06x of the proxy: their cost is the stacked state, as measured
before any code.

### 3. Fused kernel: the rest of the family

**Done with phase 2**: forward checkpoints and the replays, the
square-root and dense boundaries, the multi-column filter (`scan_gram`,
marginalised bases, shared or per chain), noise models and per-channel
jitters and offsets all run unchanged on the rotated tables, each pinned
against float64 and the MLX path in `tests/test_multi_output.py`.

Original plan:

- Forward checkpoints and the replay kernels, the square-root boundary,
  the multi-column filter (`scan_gram`, marginalised bases).
- Until each lands, that combination with `MultiOutput` takes the MLX
  path with a notice, never a silent wrong answer.

### 4. Float32 map, and held-out points

- `kappa` generalises per channel (`|h_c|^2 / r`); the refusal uses the
  largest.
- **A new hazard to measure, not assume:** tied samples.  After one
  channel's datum, a second at the same instant sees a state already
  pinned by the first, which is the same cancellation that limits float32
  at high kappa, now present at every epoch.  Map the float32 error
  against the float64 reference over loadings, noise ratios and C, as
  `docs/float32.md` does for kappa, and set the refusal from the map.
- (`held_out` with `MultiOutput`: dropped, 2026-11-30.)

**Done 2026-12-01** (docs/float32.md, section 6, "Several channels: tied
samples"; `benchmarks/multi_output_kappa_map.py`):

- *Fused kernel: no new hazard.*  Shared latents, tied or alternating,
  two channels or five, stay within 0.09 log-units of float64 up to
  kappa 8e7 -- a few times the single-channel error.  Channel terms
  follow the state size (a single-output m = 4 control was worse than a
  tied two-channel m = 4 fit at the same kappa).  `kappa` per channel at
  the median cadence, largest refused, stands.
- *MLX path: ties are fatal*, invisible to `kappa`: error follows the
  lag-0 kappa ``max_c k0_c / r`` (<= 0.09 at sigma/yerr = 10, up to 16 at
  100, thousands beyond).  A multi-output fit with tied samples there now
  warns at construction and refuses chains past lag-0 kappa 1e3
  (`_MLX_TIED_KAPPA_MAX`), float32 and `hi` alike.  It reaches the MLX
  path only past m = 6 or when forced.

### 5. Channel-specific terms: measure, then decide

Channel terms work from phase 0; this phase is about their speed.

- Measure the real feature at m = 4 and m = 6 against the proxy.
- Prototype block-diagonal propagation in the kernel (it loads a dense
  `Phi` today; the MLX path already uses the blocks).  Go on only if the
  prototype recovers a worthwhile part of the 8x and 50x.
- No work on m > 6 in the kernel under this plan.

**Done 2026-12-01: measured, and decided against new kernel work.**

- *The real feature at m = 4 and 6* runs within 1.01-1.06x of the proxy
  measured before any code (docs/benchmarks.md, "Several channels"):
  20.5 / 42.7 ms and 129 / 244 ms at 2 x 2000, against 2.36 / 5.26 for a
  shared latent.  Channel terms cost what their state size costs.
- *Block-diagonal propagation would not pay.*  Each composition step in
  the kernel does three dense m^3 products (``A2 GA``, ``A2 Mm``, ``tmp
  A2^T``, with ``A2 = Phi - k (h Phi)^T``).  With ``Phi`` block-diagonal
  each becomes a block product plus a rank-one correction: at m = 6 in
  three 2 x 2 blocks, 72 + 72 multiply-adds against 216, so at most 1.5x
  on those products and less on the step.  The registers do not shrink
  -- the running element ``A, C, J`` stays dense, and holding it is what
  makes m = 6 cost 2.7x its arithmetic (``metal.MAX_STATE``) -- and the
  channel frames mix the blocks (a rotation in the plane of ``h_ref`` and
  ``h_c`` spans the latent's block and the channel's), so it would also
  need the per-datum-``h`` kernel the frames avoided.  At most 1.5x on a
  cost of 55-75x is not worth a new kernel family.
- *What would move m = 5-6* is the element in threadgroup memory instead
  of registers, noted in `metal.MAX_STATE` since 2026-10: a kernel
  project of its own that would speed single-output m = 5-6 too
  (rotation + granulation), not a multi-output feature.
- *The five-channel backward flush* (1.18-1.25x against single-output at
  five channels) needs a kernel source change too -- the accumulator is
  flushed per row change, and rows keyed by channel pair change at every
  point.  Left as it is.

### 6. Documentation and reply

- `docs/kernels.md` (the model, the gauge), `docs/benchmarks.md` (the
  measured table), `docs/float32.md` (the tied-sample map), a tutorial
  section on two-band photometry, the README feature list.
- A reply to the proposer for sign-off: what shipped, the cost of channel
  terms, why the Kronecker case needs no special path, and that the
  benchmark they named (m = 6) is the slow corner.

**Done 2026-12-01**: `docs/kernels.md` ("Several channels --
`MultiOutput`", and the one-input section now says a discrete channel is
not a second input), `docs/benchmarks.md` ("Several channels"),
`docs/float32.md` (section 6, tied samples), a tutorial section
("Several channels", pinned by `tests/test_docs.py`), the README, and a
draft reply in `docs/multi-output-reply.md` -- **not sent**, awaiting
sign-off.

## Rough size

Phases 0-1 about three days, 2-3 about four to five, 4 about two, 5 one
to two for the measurement and prototype, 6 one.  The kernel phases are
the uncertain ones.

## Out of scope

As the proposal says: derivative couplings (RV-style dF/dt), channel
time lags and warps, non-stationary couplings.  Also here: per-channel
exposure-time convolution, and a kernel for m > 6.

## Decisions (2026-11-30)

1. **Scope:** phases 0-3, then pause; 4-6 decided on the measurements.
2. **Gauge:** each latent's amplitude sampled, channel-0 loading fixed at
   1, the others signed ratios.
3. **Held-out points with multi-output:** left refused until someone asks.
