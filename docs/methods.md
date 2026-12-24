# Methods

## Age and delay

Age is counted back from the epoch at which the galaxy is observed, which is also the epoch of
the supernova. So the age of a star is its delay time. For a galaxy at redshift 0.5 the oldest
stars are 8.4 Gyr old, not 13.5: pass `max_age_gyr` (for example
`hostsfh.universe_age_gyr(0.5)`) and impossible ages are refused.

All masses are **formed** masses. The stars of an old galaxy that are still alive
hold only about half of it, and with white dwarfs and other remnants, as many catalogues count, about
60 to 70 per cent. Used by mistake such a mass lowers the supernova rate and makes the delays look
shorter.

## The integral

Let $m_c$ be the mass formed in age cell $c$, from $a_c$ to $b_c$, and $\Psi(t)$ the delay-time
distribution. The rate of supernovae with delays between $e_j$ and $e_{j+1}$ is

$$
w_j=\sum_c \frac{m_c}{b_c-a_c}\int_{\max(a_c,e_j)}^{\min(b_c,e_{j+1})}\Psi(t)\thinspace\mathrm{d}t .
$$

The star-formation rate is constant inside a cell, and $\Psi$ is a power law in pieces, so every
integral is a closed formula. Integrals taken at the cell centres would be wrong near the onset of
the DTD, where it is steepest.

$R=\sum_j w_j$ is the event rate inside the grid, and $Q_j=w_j/R$ the probability of bin $j$. $Q$
is a probability per bin; divide by the bin width before you plot it as a density.

`summary()` does not use the bins at all. Medians, means, quantiles and the fraction below
0.5 Gyr are computed over all delays from the same pieces.

## Two averages

A fit gives many histories $s$ with weights $p_s$. There are two ways to average their delay
distributions, and `conditioning` must name one:

| `conditioning` | Average | Use it when |
|---|---|---|
| `"event"` | $\sum p_s R_s Q_s / \sum p_s R_s$ | the galaxy is in the sample because a supernova was seen in it, and its history was fitted with an ordinary galaxy prior |
| `"host"` | $\sum p_s Q_s$ | the galaxy was chosen without regard to supernovae, or the posterior already contains the supernova rate |

**Why.** Let $D$ be the photometry and $H$ the history. For a galaxy that hosted a supernova,

$$
P(H\mid D,\mathrm{SN})\propto P(D\mid H)\thinspace\pi(H)\thinspace R(H).
$$

An ordinary fit contains $P(D\mid H)\thinspace\pi(H)$ and lacks $R(H)$; `"event"` puts it in. A
test in the suite enumerates a small world exactly: the event average gives the true delay
distribution of the supernovae to rounding, and the host average misses it by more than 0.05 in
probability.

**For a sample of supernovae**, average the `"event"` results with equal weight for every
supernova. Weighting the hosts by their rates again would count the rates twice.

**Selection.** A selection that depends only on the observed galaxy or on redshift cancels. If a
survey misses supernovae depending on their delay (for example because slow and fast decliners
differ in brightness), multiply the DTD by that efficiency, see
[Delay-time distributions](dtds.md#survey-efficiency).

## What the galaxy can and cannot tell

Output bins finer than the age cells of the history show the assumed DTD, not the galaxy. Take 1
per cent of the mass of an old galaxy and form it 50 to 100 Myr ago: with fine cells the fraction
of supernovae below 0.5 Gyr is large; stored in a single cell from 0 to 1 Gyr, the same burst gives
the same answer as one 0.8 Gyr ago. Use a first cell edge at or below 0.1 Gyr and another near
0.3 to 0.5 Gyr. `summary()` lists the bins that share one cell in `bins_sharing_one_age_cell`.

`outside_grid_fraction` is the fraction of supernovae outside your delay grid. `mean()` describes
only those inside and warns above 5 per cent.

The spread over the draws (`..._draws`) is the uncertainty of the history at a fixed DTD. The
uncertainty of the DTD is separate; see `marginalize_dtd` in
[Delay-time distributions](dtds.md#an-uncertain-dtd).

## Zones

If the history has disjoint zones, such as an inner and an outer part, keep both in the same draw.
`with_global()` adds their masses before the integral. The delay distribution of the whole is the
rate-weighted sum of the parts, not their mean. `zone_probability()` gives the share of supernovae
that each zone makes. It does not use the position of the supernova; if you know the position, that
is better evidence.

## Predictions for data left out of a fit

If a band was held out, the fitter predicts it from the fitted bands through the full covariance.
The score is the log of the weighted mixture of the predictions of all draws, not of a Gaussian
with the same mean and variance. A block with several bands has one score.
