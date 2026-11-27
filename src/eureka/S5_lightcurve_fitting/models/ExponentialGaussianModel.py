import numpy as np
from scipy.special import erfc, erfcx
from .Model import Model
from ...lib.split_channels import split


def _emg_term(D, C, ut):
    """Return exp(-ut**2) * erfcx(ut + D*C/2) without overflow.

    With z = ut + D*C/2: for z >= 0 the expression is evaluated as written
    (erfcx(z) <= 1). For z < 0, erfcx(z) = exp(z**2) erfc(z) overflows once
    z < -26.6 while exp(-ut**2) underflows to 0, which gives 0*inf = NaN
    (late times after the flare). There the identical form
    exp(z**2 - ut**2) * erfc(z), with z**2 - ut**2 = (D*C/2)*(2*ut + D*C/2)
    < 0, is used instead.

    Parameters
    ----------
    D : float
        The decay rate.
    C : float
        The width.
    ut : ndarray
        The normalized time, (midpoint - time)/width.

    Returns
    -------
    ndarray
        exp(-ut**2) * erfcx(ut + D*C/2).
    """
    ut = np.asarray(ut, dtype=float)
    h = 0.5*D*C
    z = ut + h
    pos = z >= 0
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        a = np.exp(-ut**2)*erfcx(np.where(pos, z, 0.))
        b = np.exp(np.minimum(h*(2*ut + h), 0.))*erfc(np.where(pos, 0., z))
    return np.where(pos, a, b)


class Params():
    """
    Define analytical model parameters as given in Holmberg+25, based on https://iopscience.iop.org/article/10.3847/1538-3881/ac6fe6. 
    Note the slightly different form compared to Tovar Mendoza+22. 
    """
    def __init__(self, model):
        """
        Set attributes to Params object.

        Parameters
        ----------
        model : object
            The model.eval object that contains a dictionary of parameter names
            and their current values.
        """
        # Set parameters
        self.eg_flux = None
        self.eg_midpoint = None
        self.eg_width = None
        self.eg_decay_rate1 = None
        self.eg_decay_rate2 = None
        self.eg_frac2 = None

        for item in self.__dict__.keys():
            try:
                setattr(self, item, model.parameters.dict[item][0])
            except KeyError:
                pass


class ExponentialGaussianModel(Model):
    """Tovar Mendoza+22 model, using parameterization of Holmberg+25"""
    def __init__(self, **kwargs):
        """Initialize the model.

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
            Can pass in the parameters, longparamlist, nchan, and
            paramtitles arguments here.
        """
        # Inherit from Model class
        super().__init__(**kwargs)
        self.name = 'exponential gaussian'

        # Define model type (physical, systematic, other)
        self.modeltype = 'physical'

    def eval(self, channel=None, **kwargs):
        """Evaluate the function with the given values.

        Parameters
        ----------
        channel : int; optional
            If not None, only consider one of the channels. Defaults to None.
        **kwargs : dict
            Must pass in the time array here if not already set.

        Returns
        -------
        lcfinal : ndarray
            The value of the model at the times self.time.
        """
        if channel is None:
            nchan = self.nchannel_fitted
            channels = self.fitted_channels
        else:
            nchan = 1
            channels = [channel, ]

        # Get the time
        if self.time is None:
            self.time = kwargs.get('time')

        # Set all parameters
        lcfinal = np.ma.masked_array([])
        for c in range(nchan):
            if self.nchannel_fitted > 1:
                chan = channels[c]
            else:
                chan = 0

            time = self.time
            if self.multwhite:
                # Split the arrays that have lengths of the original time axis
                time = split([time, ], self.nints, chan)[0]

            # Initialize model
            params = Params(self)
            A = params.eg_flux
            B = params.eg_midpoint
            C = params.eg_width
            D1 = params.eg_decay_rate1
            D2 = params.eg_decay_rate2
            F2 = params.eg_frac2

            ut = (B - time)/C  # normalized time
            mask = np.ma.getmaskarray(ut)
            ut = np.ma.getdata(ut)
            term1 = 0.5 * A * D1 * _emg_term(D1, C, ut)

            if (D2 is None) or (F2 is None):
                flare = 1 + term1
            else:
                term2 = 0.5 * A * D2 * _emg_term(D2, C, ut)
                flare = 1 + (1 - F2) * term1 + F2 * term2
            flare = np.ma.masked_array(flare, mask=mask)

            lcfinal = np.ma.append(lcfinal, flare)

        return lcfinal
