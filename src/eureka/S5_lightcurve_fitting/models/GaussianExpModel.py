import numpy as np
from scipy.special import erfc
from .Model import Model
from ...lib.split_channels import split


class Params():
    """
    Define analytical model parameters as given in Holmberg+25, based on https://iopscience.iop.org/article/10.3847/1538-3881/ac6fe6. 
    Note the slightly different prefactors. 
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
        self.le_flux = None
        self.le_midpoint = None
        self.le_width = None
        self.le_decay_rate1 = None
        self.le_decay_rate2 = None
        self.le_frac2 = None

        for item in self.__dict__.keys():
            try:
                setattr(self, item, model.parameters.dict[item][0])
            except KeyError:
                pass


class LEModel(Model):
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
        self.name = 'le'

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

            A = params.le_flux
            B = params.le_midpoint
            C = params.le_width
            D1 = parmas.le_decay_rate1
            D2 = params.le_decay_rate2
            F2 = params.le_frac2

            # le = np.ma.zeros(time.shape)

            term1 = 0.5 * A * D1 * np.exp(D1 * (B - time) + (0.5 * C * D1)**2) * erfc((B - time) / C + 0.5 * D1 * C)

            if (D2 is None) or (F2 is None):
                le = term1
            else:
                term2 = 0.5 * A * D2 * np.exp(D2 * (B - time) + (0.5 * C * D2)**2) * erfc((B - time) / C + 0.5 * D2 * C)
                le = (1 - F2) * term1 + F2 * term2

            lcfinal = np.ma.append(lcfinal, le)

        return lcfinal
