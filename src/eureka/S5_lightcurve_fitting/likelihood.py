import numpy as np
import copy
import pickle
from scipy.stats import multivariate_normal
from scipy.special import logsumexp, ndtr, ndtri
from scipy.optimize import brentq

from ..lib.split_channels import get_trim


def update_uncertainty(theta, nints, unc, freenames, nchannel_fitted):
    """Compute updated uncertainty array when inflating errors during fitting.

    Parameters
    ----------
    theta : np.array
        The
    nints : list
        The number of integrations for each channel being fit at once.
    unc : np.array
        The initial guessed uncertainty array.
    freenames : list
        The names of the fitted parameters.
    nchannel_fitted : int
        The total number of fitted channels.

    Returns
    -------
    unc_fit : np.array
        The updated values for the uncertainty array.
    """
    # Make a copy so we don't edit in place
    unc_fit = copy.deepcopy(unc)

    param_type = None
    if "scatter_mult" in freenames:
        param_type = "scatter_mult"
    elif "scatter_ppm" in freenames:
        param_type = "scatter_ppm"

    if param_type in ("scatter_mult", "scatter_ppm"):
        for chan in range(nchannel_fitted):
            trim1, trim2 = get_trim(nints, chan)
            param_name = f"{param_type}_ch{chan}" if chan > 0 else param_type
            loc = np.flatnonzero(np.array(freenames) == param_name)
            param_val = theta[loc]

            if param_type == "scatter_mult":
                unc_fit[trim1:trim2] *= param_val
            elif param_type == "scatter_ppm":
                unc_fit[trim1:trim2] = param_val * 1e-6

    return unc_fit


def ln_like(theta, lc, model, freenames):
    """Compute the log-likelihood.

    Parameters
    ----------
    theta : ndarray
        The current estimate of the fitted parameters.
    lc : eureka.S5_lightcurve_fitting.lightcurve.LightCurve
        The lightcurve data object.
    model : eureka.S5_lightcurve_fitting.models.CompositeModel
        The composite model to fit.
    freenames : iterable
        The names of the fitted parameters.

    Returns
    -------
    ln_like_val : ndarray
        The log-likelihood value at the position theta.
    """
    model.update(theta)
    model_lc = model.eval()
    lc.unc_fit = update_uncertainty(theta, lc.nints, lc.unc, freenames,
                                    lc.nchannel_fitted)

    if model.GP:
        ln_like_val = 0
        for m in model.components:
            if m.modeltype == 'GP':
                ln_like_val += m.loglikelihood(model_lc)
    else:
        residuals = (lc.flux - model_lc)
        ln_like_val = (-0.5*(np.ma.sum((residuals/lc.unc_fit)**2
                       + np.ma.log(2.0 * np.pi * (lc.unc_fit) ** 2))))
    return ln_like_val


def lnprior(theta, prior1, prior2, priortype, freenames,
            joint_priors=None):
    """Compute the log-prior.

    Parameters
    ----------
    theta : ndarray
        The current estimate of the fitted parameters.
    prior1 : ndarray
        The lower-bound for uniform/log uniform priors, or mean for
        normal priors.
    prior2 : ndarray
        The upper-bound for uniform/log uniform priors, or std. dev. for
        normal priors.
    priortype : ndarray
        Keywords indicating the type of prior for each free parameter.
    freenames : iterable
        The names of the fitted parameters.
    joint_priors : dict; optional
        The joint priors from load_joint_priors, keyed by priortype ('KDE'
        and/or 'MN'). Defaults to None.

    Returns
    -------
    lnprior_prob : ndarray
        The log-prior probability value at the position theta.
    """
    lnprior_prob = 0.
    for i in range(len(theta)):
        if (priortype[i] == 'U' and np.logical_or(theta[i] < prior1[i],
                                                  theta[i] > prior2[i])):
            return -np.inf
        elif (priortype[i] == 'LU' and
              np.logical_or(np.log(theta[i]) < prior1[i],
                            np.log(theta[i]) > prior2[i])):
            return -np.inf
        elif priortype[i] == 'N':
            lnprior_prob -= (0.5*(np.sum(((theta[i]-prior1[i])/prior2[i])**2
                             + np.log(2.0*np.pi*(prior2[i])**2))))
        elif priortype[i] not in ['U', 'LU', 'N', 'KDE', 'MN']:
            raise ValueError("PriorType must be 'U', 'LU', 'N', 'KDE', or "
                             "'MN'")

        # Force scatter_ppm and scatter_mult to be positive
        if "scatter_ppm" in freenames:
            ind = [i for i in np.arange(len(freenames))
                   if freenames[i][0:11] == "scatter_ppm"]
            for chan in range(len(ind)):
                if theta[ind[chan]] <= 0:
                    # Force scatter_ppm to be > 0
                    return -np.inf
        elif "scatter_mult" in freenames:
            ind = [i for i in np.arange(len(freenames))
                   if freenames[i][0:12] == "scatter_mult"]
            for chan in range(len(ind)):
                if theta[ind[chan]] <= 0:
                    # Force scatter_ppm to be > 0
                    return -np.inf

    kde_idx = priortype == 'KDE'
    if np.any(kde_idx):
        lnprior_prob += joint_priors['KDE'].logpdf(theta[kde_idx])[0]
    mn_idx = priortype == 'MN'
    if np.any(mn_idx):
        lnprior_prob += joint_priors['MN'].logpdf(theta[mn_idx])

    return lnprior_prob


def lnprob(theta, lc, model, prior1, prior2, priortype, freenames,
           joint_priors=None):
    """Compute the log-probability.

    Parameters
    ----------
    theta : ndarray
        The current estimate of the fitted parameters.
    lc : eureka.S5_lightcurve_fitting.lightcurve.LightCurve
        The lightcurve data object.
    model : eureka.S5_lightcurve_fitting.models.CompositeModel
        The composite model to fit.
    prior1 : ndarray
        The lower-bound for uniform/log uniform priors, or mean for
        normal priors.
    prior2 : ndarray
        The upper-bound for uniform/log uniform priors, or std. dev. for
        normal priors.
    priortype : ndarray
        Keywords indicating the type of prior for each free parameter.
    freenames : iterable
        The names of the fitted parameters.
    joint_priors : dict; optional
        The joint priors from load_joint_priors, keyed by priortype ('KDE'
        and/or 'MN'). Defaults to None.

    Returns
    -------
    ln_prob_val : ndarray
        The log-probability value at the position theta.
    """
    lp = lnprior(theta, prior1, prior2, priortype, freenames, joint_priors)
    if not np.isfinite(lp):
        return -np.inf
    ln_like_val = ln_like(theta, lc, model, freenames)
    lnprob = ln_like_val + lp
    if not np.isfinite(lnprob):
        return -np.inf
    else:
        return lnprob


def transform_uniform(x, a, b):
    """The uniform prior transform function needed for dynesty.

    Parameters
    ----------
    x : float or ndarray
        The position at which to calculate the prior.
    a : float or ndarray
        The lower limit.
    b : float or ndarray
        The upper limit.

    Returns
    -------
    float or ndarray
        The uniform prior transform.
    """
    return a + (b - a) * x


def transform_log_uniform(x, a, b):
    """The log-uniform prior transform function needed for dynesty.

    Parameters
    ----------
    x : float or ndarray
        The position at which to calculate the prior.
    a : float or ndarray
        The log lower limit.
    b : float or ndarray
        The log upper limit.

    Returns
    -------
    float or ndarray
        The log-uniform prior transform.
    """
    return a*(b/a)**x


def transform_normal(x, mu, sigma):
    """The normal prior transform function needed for dynesty.

    Same as scipy.stats.norm.ppf(x, loc=mu, scale=sigma), which also uses
    ndtri, but without the overhead of scipy.stats.

    Parameters
    ----------
    x : float or ndarray
        The position at which to calculate the prior.
    mu : float or ndarray
        The prior mean.
    sigma : float or ndarray
        The prior standard deviation.

    Returns
    -------
    float or ndarray
        The normal prior transform.
    """
    return mu + sigma*ndtri(x)


def transform_kde(x_joint, kde):
    """The joint KDE prior transform function needed for dynesty.

    A gaussian_kde is a mixture of Gaussians that share one covariance
    matrix, one on each of the old posterior samples. Each parameter is
    drawn in turn from its conditional CDF given the ones before it, so
    covariances between the parameters are kept.

    Parameters
    ----------
    x_joint : ndarray
        The positions in the unit cube of the parameters with priortype
        'KDE'.
    kde : scipy.stats.gaussian_kde
        The joint prior, with dimensions in the same order as x_joint.

    Returns
    -------
    p : ndarray
        The joint KDE prior transform.
    """
    L = np.linalg.cholesky(kde.covariance)
    centers = kde.dataset.T
    logw = np.log(kde.weights)
    # Whitened offset of p from each kernel centre: p = centre + L @ z
    z = np.zeros_like(centers)
    p = np.zeros_like(x_joint)
    for j, u in enumerate(np.clip(x_joint, 1e-15, 1-1e-15)):
        # Kernel weights, means, and std. dev. conditioned on p[:j]
        w = np.exp(logw - logsumexp(logw))
        mean = centers[:, j] + z[:, :j] @ L[j, :j]
        sigma = L[j, j]

        # Solve CDF(p[j]) = u (or SF = 1-u in the upper tail for precision)
        def resid(xj):
            if u <= 0.5:
                return np.dot(w, ndtr((xj-mean)/sigma)) - u
            return (1-u) - np.dot(w, ndtr((mean-xj)/sigma))
        # Each kernel's own u-quantile brackets the mixture's
        lo = mean.min() + sigma*ndtri(u)
        hi = mean.max() + sigma*ndtri(u)
        if resid(lo) >= 0:
            p[j] = lo
        elif resid(hi) <= 0:
            p[j] = hi
        else:
            p[j] = brentq(resid, lo, hi, xtol=1e-10*sigma)

        z[:, j] = (p[j] - mean)/sigma
        logw -= 0.5*z[:, j]**2
    return p


def transform_mn(x_joint, mn):
    """The multivariate normal prior transform function needed for dynesty.

    Parameters
    ----------
    x_joint : ndarray
        The positions in the unit cube of the parameters with priortype
        'MN'.
    mn : scipy.stats.multivariate_normal
        The joint prior, with dimensions in the same order as x_joint.

    Returns
    -------
    ndarray
        The multivariate normal prior transform.
    """
    return mn.mean + np.linalg.cholesky(mn.cov) @ ndtri(x_joint)


def load_joint_priors(kde_file=None, mn_file=None):
    """Load the joint priors used by the 'KDE' and 'MN' priortypes.

    Parameters
    ----------
    kde_file : str; optional
        The path to a pickled scipy.stats.gaussian_kde. Defaults to None.
    mn_file : str; optional
        The path to a .npz file with arrays 'mu' (mean vector) and 'cov'
        (covariance matrix). Defaults to None.

    Returns
    -------
    joint_priors : dict
        The joint priors, keyed by priortype.
    """
    joint_priors = {}
    if kde_file is not None:
        with open(kde_file, 'rb') as f:
            joint_priors['KDE'] = pickle.load(f)
    if mn_file is not None:
        mn = np.load(mn_file)
        joint_priors['MN'] = multivariate_normal(mn['mu'], mn['cov'])
    return joint_priors


def ptform(theta, prior1, prior2, priortype, joint_priors=None):
    """Compute the prior transform for nested sampling.

    Parameters
    ----------
    theta : ndarray
        The current estimate of the fitted parameters.
    prior1 : ndarray
        The lower-bound for uniform/log uniform priors, or mean for
        normal priors.
    prior2 : ndarray
        The upper-bound for uniform/log uniform priors, or std. dev. for
        normal priors.
    priortype : ndarray
        Keywords indicating the type of prior for each free parameter.
    joint_priors : dict; optional
        The joint priors from load_joint_priors, keyed by priortype ('KDE'
        and/or 'MN'). Defaults to None.

    Returns
    -------
    p : ndarray
        The prior transform.
    """
    u_idx = priortype == 'U'
    lu_idx = priortype == 'LU'
    n_idx = priortype == 'N'
    kde_idx = priortype == 'KDE'
    mn_idx = priortype == 'MN'
    if not np.all(u_idx | lu_idx | n_idx | kde_idx | mn_idx):
        raise ValueError("PriorType must be 'U', 'LU', 'N', 'KDE', or 'MN'")

    # Transform all parameters of each prior type at once
    p = np.zeros_like(theta)
    p[u_idx] = transform_uniform(theta[u_idx], prior1[u_idx], prior2[u_idx])
    p[lu_idx] = transform_log_uniform(theta[lu_idx], prior1[lu_idx],
                                      prior2[lu_idx])
    p[n_idx] = transform_normal(theta[n_idx], prior1[n_idx], prior2[n_idx])
    if np.any(kde_idx):
        p[kde_idx] = transform_kde(theta[kde_idx], joint_priors['KDE'])
    if np.any(mn_idx):
        p[mn_idx] = transform_mn(theta[mn_idx], joint_priors['MN'])

    return p


def computeRedChiSq(lc, log, model, meta, freenames):
    """Compute the reduced chi-squared value.

    Parameters
    ----------
    lc : eureka.S5_lightcurve_fitting.lightcurve.LightCurve
        The lightcurve data object
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    model : eureka.S5_lightcurve_fitting.models.CompositeModel
        The composite model to fit
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    freenames : iterable
        The names of the fitted parameters.

    Returns
    -------
    chi2red : float
        The reduced chi-squared value.
    """
    model_lc = model.eval(incl_GP=True)
    residuals = (lc.flux - model_lc)
    chi2 = np.ma.sum((residuals / lc.unc_fit) ** 2)
    chi2red = chi2 / (np.sum(~np.ma.getmaskarray(lc.flux)) - len(freenames))

    log.writelog(f'Reduced Chi-squared: {chi2red}', mute=(not meta.verbose))

    return chi2red


def computeRMS(data, maxnbins=None, binstep=1, isrmserr=False):
    """Compute the root-mean-squared and standard error for various bin sizes.

    Parameters
    ----------
    data : ndarray
        The residuals after fitting.
    maxnbins : int; optional
        The maximum number of bins. Use None to default to 10 points per bin.
    binstep : int; optional
        Bin step size. Defaults to 1.
    isrmserr : bool
        True if return rmserr, else False. Defaults to False.

    Returns
    -------
    rms : ndarray
        The RMS for each bin size.
    stderr : ndarray
        The standard error for each bin size.
    binsz : ndarray
        The different bin sizes.
    rmserr : ndarray; optional
        The uncertainty in the RMS. Only returned if isrmserr==True.
    """
    data = np.ma.masked_invalid(np.ma.copy(data))

    # bin data into multiple bin sizes
    npts = data.size
    if maxnbins is None:
        maxnbins = npts / 10.
    binsz = np.arange(1, maxnbins + binstep, step=binstep, dtype=int)
    nbins = np.zeros(binsz.size, dtype=int)
    rms = np.ma.zeros(binsz.size)
    rmserr = np.ma.zeros(binsz.size)
    for i in range(binsz.size):
        nbins[i] = int(np.floor(data.size / binsz[i]))
        bindata = np.ma.zeros(nbins[i], dtype=float)
        # bin data
        # ADDED INTEGER CONVERSION, mh 01/21/12
        for j in range(nbins[i]):
            bindata[j] = np.ma.mean(data[j * binsz[i]:(j + 1) * binsz[i]])
        # get rms
        rms[i] = np.ma.sqrt(np.ma.mean(bindata ** 2))
        rmserr[i] = rms[i] / np.sqrt(2. * nbins[i])
    # expected for white noise (WINN 2008, PONT 2006)
    stderr = (np.ma.std(data) / np.sqrt(binsz)) * np.sqrt(nbins / (nbins - 1.))
    if isrmserr is True:
        return rms, stderr, binsz, rmserr
    else:
        return rms, stderr, binsz
