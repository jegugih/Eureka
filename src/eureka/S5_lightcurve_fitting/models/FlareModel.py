import numpy as np

from .Model import Model
from ...lib.split_channels import split


class Params():
    """
    Define flare parameters.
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
        # Set parameters (missing ones fall back to "no flare")
        self.flare_t0 = 0.
        self.flare_amp = 0.
        self.flare_lntau = 0.
        self.flare_step = 0.

        for item in self.__dict__.keys():
            try:
                setattr(self, item, model.parameters.dict[item][0])
            except KeyError:
                pass


class FlareModel(Model):
    """Fast-rise, exponential-decay flare with an optional permanent offset.

    The flux is multiplied by 1 before flare_t0 and, from flare_t0 on, by
        1 + flare_amp * exp(-(t - flare_t0) / tau) + flare_step,
    with tau = exp(flare_lntau) in the time units of the light curve (days).
    flare_step = 0 gives a flare that returns to the baseline. The parameters
    are shared by all fitted channels.
    """
    def __init__(self, **kwargs):
        """Initialize the flare model.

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
        self.name = 'flare'

        # Define model type (physical, systematic, other); kept out of the
        # astrophysical (planet) model
        self.modeltype = 'systematic'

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

        params = Params(self)
        tau = np.exp(params.flare_lntau)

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

            lcpiece = np.ma.ones(len(time))
            after = np.ma.filled(time >= params.flare_t0, False)
            lcpiece[after] += (params.flare_amp
                               * np.exp(-(time[after] - params.flare_t0) / tau)
                               + params.flare_step)
            lcfinal = np.ma.append(lcfinal, lcpiece)

        return lcfinal
