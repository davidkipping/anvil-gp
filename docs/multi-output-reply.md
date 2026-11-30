# Reply: multi-output (coregionalised) GPs

**Draft, not sent: awaiting sign-off.** To the author of the feature
proposal "multi-output (coregionalized) GPs in state-space form".

---

Thank you for the proposal. It fits the library's rule (general, and
`O(N)`), and it has shipped close to the design you sketched. Below: what
landed, what it costs, and where it differs from the proposal.

## What landed

The linear model of coregionalisation,

    f_c(t) = sum_q a_{c,q} g_q(t) + h_c(t),   y_{c,i} = f_c(t_i) + mean_c + eps_{c,i},

as a term, with the data of every channel in one time-ordered stream:

```python
import anvilgp as ag
from anvilgp.anvil import make_target

term = ag.MultiOutput(latent=[ag.Matern32Term()],
                      channel_terms=[ag.Matern32Term(), ag.Matern32Term()])
gt = make_target(term, t, y, yerr, channel=ch, n_offset=2)
# or GPLogLike(mean_fn, t, x, y, yerr, term, param_map, channel=ch)
```

- **Latents** `g_q` are any existing term or sum (Matern-3/2 and 5/2, SHO,
  rotation, ...), shared by every channel, with per-channel loadings as
  free parameters. **Channel terms** `h_c` are optional, one entry per
  channel (`None` for none), each with its own hyperparameters.
- **Ties are allowed**: simultaneous channels are equal times in the
  merged stream (`dt = 0` propagates as the identity).
- **Per channel, as today:** jitter (one per channel by default; `channel`
  serves as the instrument label), offsets (`n_offset`), noise models,
  mean models, and marginalised linear bases (e.g. one offset per
  channel, integrated out).
- **Parity with single-output:**
  - batched over chains, with gradients;
  - float32 and float64 (`hi`);
  - the fused Metal kernel;
  - `predict(v, t, channel=c)`, which conditions on every channel, so
    cross-channel prediction is the same call; `component=q` gives latent
    `q`'s part of a channel;
  - `apply_inverse`, `gram` and `linear_posterior`.
- **Parameters:** loadings and channel-term parameters are columns of the
  `ParamMap` and get default `priors.Hyper`s from `make_target`.

**One choice to know about: the loadings are ratios.** A latent's
amplitude and its loadings are degenerate, and so is its sign. So the
reference channel's loading (`ref_channel`, default 0) is fixed at 1, the
latent keeps its own amplitude, and every other loading is a signed
ratio to the reference channel. For a chromatic comparison that is the
number you want. Choose a reference channel that every latent is present
in.

## Validation (what you asked for)

- **Dense oracle.** `oracle.dense_lmc_covariance` builds `K` from each
  member's own covariance function, with no state-space algebra. It
  matches:
  - the float64 log-likelihood to 1e-10, for 1-5 channels, 1-3 latents,
    unequal and simultaneous sampling, with and without channel terms;
  - predictions (mean and variance; own channel, cross channel and per
    component) and `apply_inverse`, both to 1e-9;
  - the restricted likelihood with per-channel offsets marginalised, to
    1e-7;
  - float32 gradients, which match finite differences of float64.
- **Reductions.**
  - One channel gives the single-output likelihood bit for bit.
  - Zero loadings give independent channels.
  - One latent with no channel terms equals the rescaled single-output GP.
- **Precision.** The table below is the error against float64 in
  log-units, measured on data drawn at each setting
  (`docs/float32.md`, section 6):

  | | Fused kernel | MLX path |
  |---|---|---|
  | Shared latents (2 or 5 channels, simultaneous or not) | ≤ 0.09 over the whole map, a few times the single-channel figure | far worse with simultaneous samples (up to 16 at signal/error 100, thousands beyond) |
  | Channel terms | follow the state size, like any single-output fit of that size | — |

  The MLX path's error follows the zero-lag `k(0)/r`, so there it now
  warns at construction and refuses chains past 1e3. It serves a
  multi-output fit only beyond the kernel's state limit (m > 6).

## Performance, including your benchmark

1024 chains, M2 Max, quiet machine. Time per batch for value / value +
gradient: two channels x 2000 points, Matern-3/2 latent, one jitter per
channel:

| | state size m | value | value + gradient |
|---|---|---|---|
| shared latent only | 2 | 2.36 ms | 5.26 ms |
| + a term on one channel | 4 | 20.5 ms | 42.7 ms |
| + a term on each channel (**your benchmark**) | 6 | 129 ms | 244 ms |

Gradient overhead is 1.9-2.2x the value.

- **Shared latents cost nothing extra.** Against a single-output fit of
  the merged data with the same jitters, they run at 1.01-1.13x for two
  channels and 1.07-1.25x for five.
- **Channel terms are the expensive part.** Each adds its states to one
  shared filter, because the latent couples them. The kernel's cost
  climbs faster than m^3 past m = 4 (registers spill), so your benchmark
  at m = 6 is about 50x the shared-latent fit. Fitting each channel
  separately would cost about the m = 2 row for all channels together.
- **This is the kernel's limit, not a multi-output one.** We looked at
  exploiting the block-diagonal transition: at most 1.5x, not worth a
  new kernel. What would move m = 5-6 is a kernel project of its own,
  and it would speed up single-output fits of that size too.

So channel terms are worth their cost where each channel's own process
matters to the answer. Where the channels differ by scaling plus white
noise, shared latents alone are about as cheap as one channel.

## Where it differs from the proposal

- **The Kronecker fast path is not a separate path.** With one latent,
  no channel terms and simultaneous sampling, the state stays at the
  latent's size and the channels are tied observations with different
  loadings. That is the general route at m = 2, and it is the fast case
  above.
- **"Shared hyperparameters with per-channel amplitudes" for the channel
  terms is not built.** Each channel term has its own hyperparameters. A
  latent with per-channel loadings covers the "one process, different
  amplitudes" case.
- **Not supported:**
  - a convolved (exposure-time) term inside a multi-output fit, since
    channels may have different exposures;
  - held-out points with a multi-output term;
  - your out-of-scope items (derivative couplings, channel time lags or
    warps).

Docs: `docs/kernels.md` ("Several channels"), the tutorial ("Several
channels"), `docs/benchmarks.md` ("Several channels"), `docs/float32.md`
(section 6), and the full record in `docs/multi-output-plan.md`.
