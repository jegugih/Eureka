# Joint priors in Stage 5: `KDE` and `MN`

A joint prior puts one prior on several free parameters at once, so
covariances between them are kept (unlike independent `N` priors). Two types
are supported:

| Prior type | Distribution | You provide | Use when |
|---|---|---|---|
| `MN` | Multivariate normal | `mu` and `cov` in an `.npz` file | The old posterior looks Gaussian: elliptical contours, symmetric marginals |
| `KDE` | Gaussian KDE of old posterior samples | A pickled `scipy.stats.gaussian_kde` | The old posterior is curved, skewed, truncated at a boundary, or has several peaks |

You build and save these yourself, typically from an earlier, separate fit.
Eureka! only loads them and evaluates them. Supported fitters: `lsq`, `emcee`,
`dynesty`. Both types can be used in the same run, on different parameters.

## 1. Build and save the prior

Both files need their dimensions in the **same order as the matching rows in
your EPF** (see step 3). Start from the old fit's samples:

```python
import numpy as np
from astraeus import xarrayIO as xrio

# Samples saved by the earlier fit (emcee chains and dynesty samples are
# both saved with equal weights)
ds = xrio.readXR('old_run/S5_emcee_samples_ch0.h5')

# Order must match the order of the matching rows in the new EPF
names = ['rp', 'fp']
samples = np.column_stack([ds[name].values for name in names])
```

**`MN`:** save the mean and covariance as `mu` and `cov`:

```python
np.savez('mn_prior_rp_fp.npz', mu=samples.mean(axis=0),
         cov=np.cov(samples.T))
```

**`KDE`:** pickle a `gaussian_kde`, thinning to a few thousand samples first
(see "Speed" below):

```python
import pickle
from scipy.stats import gaussian_kde

rng = np.random.default_rng(0)
samples = samples[rng.choice(len(samples), 3000, replace=False)]
kde = gaussian_kde(samples.T)  # shape (ndim, nsamples)
with open('kde_prior_rp_fp.pkl', 'wb') as f:
    pickle.dump(kde, f)
```

Any `gaussian_kde` works, including one built from another code's posterior,
one with sample weights (`weights=`), or one with a custom bandwidth
(`bw_method=`).

## 2. Point the ECF at them

Add whichever you use to the Stage 5 ECF:

```
kde_prior_file   /full/path/to/kde_prior_rp_fp.pkl   # pickled scipy gaussian_kde for 'KDE' priors (None to disable)
mn_prior_file    /full/path/to/mn_prior_a_inc.npz    # .npz with 'mu' and 'cov' for 'MN' priors (None to disable)
```

The paths are opened as given, so use absolute paths, or paths relative to
the directory you run Eureka! from. Unlike `old_fitparams`, they are **not**
relative to `topdir`. Both default to `None`.

## 3. Mark the parameters in the EPF

Set the prior type to `KDE` or `MN` for each parameter covered by that
prior. The two prior columns are ignored for these rows but must be present:

```
rp           0.148          'free'         0            0            KDE
per          4.055259       'free'         4.055259     1e-5         N
a            10.9           'free'         0            0            MN
fp           500e-6         'free'         0            0            KDE
inc          87.83          'free'         0            0            MN
t0           57394.524      'free'         57394.524    0.05         N
```

**Order:** for each type, only its own rows count, read from the top of the
EPF; rows of other types in between are skipped. In the example above:

- the KDE must be built as `[rp, fp]`;
- `mu` and `cov` must be built as `[a, inc]`.

(More precisely, the order is that of the fitted parameters, which follows
the EPF.) Only one file per type is used per run, so all `KDE` rows share one
joint prior, and all `MN` rows share another.

## How it is used

- **`lsq` and `emcee`**: the log-density at the current parameter values
  (`kde.logpdf` / `multivariate_normal.logpdf`) is added to the log-prior.
- **`dynesty`**: dynesty proposes points in the unit cube, and the prior
  transform maps them to parameter units:
  - `MN`: `mu + L @ ndtri(u)`, where `cov = L Lᵀ` (Cholesky factor). This is
    exact.
  - `KDE`: each parameter is drawn in turn from its conditional distribution
    given the ones before it. This is exact for a `gaussian_kde` and keeps the
    covariances.

The code is in `src/eureka/S5_lightcurve_fitting/likelihood.py`
(`transform_kde`, `transform_mn`, `load_joint_priors`, `lnprior`, `ptform`).

## Things to watch

- **Order.** If the number of rows of a type doesn't match that prior's
  dimensions, SciPy raises an error. If only the order is wrong, nothing warns
  you: the wrong prior is silently applied. Double-check `names` in step 1
  against the EPF.
- **Missing file.** Using `KDE` or `MN` in the EPF without setting the
  matching ECF key raises `KeyError: 'KDE'` (or `'MN'`).
- **What `MN` loses.** A mean and covariance capture only straight-line
  correlation. Curved degeneracies get flattened into an ellipse, skewed or
  bounded posteriors (e.g. `fp` near 0, `ecc ≥ 0`) become symmetric and spill
  past the boundary, and separate peaks merge into one. Check the old corner
  plot. Refitting in a transformed parameter (e.g. `log` of a positive
  quantity) can sometimes make the posterior Gaussian enough for `MN`.
- **What `KDE` costs.** The smoothing makes the prior slightly broader than
  the old posterior. With SciPy's default bandwidth, 3000 samples in 3
  dimensions inflate the variance by about 10%.
- **Speed (dynesty).** The `MN` transform takes about 1 µs per call. The
  `KDE` transform scales with the number of samples and parameters: about
  0.7 ms for 1000 samples and 1.6 ms for 3000 samples in 3 dimensions. It runs
  once per likelihood call, so with a fast light-curve model (about 1 ms) a
  `KDE` prior can roughly double a dynesty run. Thin to ~1000–3000 samples.
  For `lsq` and `emcee` the cost of either type is small.
- **emcee starting walkers.** If `lsq_first` is off, or the least-squares fit
  returns no covariance matrix, walkers for `KDE` and `MN` parameters start
  with a step size of 1. Choose sensible starting values in the EPF, and check
  the start of the chain.
- **Multi-channel fits.** In a fit with several channels, each channel's copy
  of a parameter is a separate free parameter. The prior needs one dimension
  for every flagged copy, in the fitted parameter order.
- **Pickle files.** Only load KDE pickles you made yourself, since unpickling
  can run code. A KDE pickled with one SciPy version may not load under a very
  different one; rebuild it if so. (The `MN` `.npz` has neither issue.)
