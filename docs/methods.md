# SFH to event-delay distributions

For one history, let `m_c` be the formed mass in native age cell
`[a_c, b_c]`. The within-cell SFR is constant. For a power-law DTD with
floor `t_min`, the unnormalized contribution to output bin `j` is

$$
w_j=\sum_c \frac{m_c}{b_c-a_c}
\int_{\max(a_c,e_j,t_{\min})}^{\min(b_c,e_{j+1})}t^{-p}\,dt.
$$

An empty overlap contributes zero. The integral is analytic: a logarithm for
`p=1` and a stable `expm1` expression otherwise. Integrating at age-cell centres
would change the model near a DTD floor or an output-bin boundary.

Define `R=sum_j w_j` and `Q_j=w_j/R`. `Q` is a **bin probability mass**.
Division by bin width is required to plot a density per Gyr; division by
log-bin width is required for a density per log age. DTD amplitudes are
arbitrary here, so `R` is a relative event measure within each declared DTD.
Different DTD powers do not share an absolute SN-rate normalization.

## Two posterior averages

The caller must specify `conditioning`:

| Choice | Quantity | Interpretation |
|---|---|---|
| `host` | `sum_s posterior_weight_s * Q_s` | Delay distribution averaged under the supplied host posterior |
| `event` | `sum_s posterior_weight_s * R_s * Q_s / sum_s posterior_weight_s * R_s` | Host histories additionally weighted by their relative in-grid event measure |

The second expression is conditional on an event within the declared delay
grid. It equals convolution of the posterior mean formed mass followed by
normalization. The first generally does not. Choose the convention to match
the downstream generative model; do not silently replace one by the other or
apply an event-rate factor twice if it already conditioned the host posterior.

The examples use two DTD alternatives, `(p=1, floor=0.04 Gyr)` and
`(p=1.34, floor=0.10 Gyr)`. The public core accepts any explicitly supplied
finite powers and positive floors. These choices are model assumptions.

## Support and spatial meaning

`outside_grid_fraction` reports the portion of the relative event measure
outside the chosen output grid. A normalized kernel can therefore still have
inadequate support. A positive-weight zero-event history causes `host`
averaging to fail explicitly. It contributes zero under `event` averaging;
an entirely unsupported population fails in either case.

For disjoint inner/outer populations, sum formed masses draw by draw before
computing the global kernel. Preserve their posterior covariance. Averaging
their normalized kernels with equal weights is generally incorrect. A
central population does not become the SN-site population merely because a
spectrum measured it well.

## Held-out predictions

The Gaussian measurement adapter conditions a held block on the fitted block
through the full covariance (Schur complement). The posterior predictive
density is the weighted **mixture of conditional densities**, evaluated over
all original posterior rows. A Gaussian evaluated at the mixture's moments
does not give the same log score. Predictive covariance contains both
within-history measurement covariance and between-history uncertainty.

Joint held-block scores are counted once per host/family/seed. Two seeds
measure numerical reproducibility; they do not double the validation sample.
An empty held block is not evidence of predictive success. Comparisons after
inspecting development data remain development diagnostics.
