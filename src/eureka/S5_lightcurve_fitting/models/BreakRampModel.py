import numpy as np

from .Model import Model
from ...lib.split_channels import split, get_trim


class BreakRampModel(Model):
    """Exponential ramps that start at given times (e.g. exposure breaks).

    For each ramp ``n`` (parameters ``brkamp{n}``, ``brkrate{n}`` and
    ``brktime{n}``, resolved per channel with the same rules as ``step``):

        model = 1 + sum_n brkamp{n} * exp(-brkrate{n} * (t - brktime{n}))

    where each term applies only for ``t >= brktime{n}``.  As for
    ``steptime`` in Eureka >= 1.4, ``t`` is measured from the first
    integration of the channel, and ``brkrate`` is in inverse time units.
    Combine with ``step`` (same ``steptime``) for a ramp that settles to a
    new level.
    """
    def __init__(self, **kwargs):
        """Initialize the break-ramp model.

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
        """
        super().__init__(**kwargs)
        self.name = 'break ramp'
        self.modeltype = 'systematic'

    @property
    def time(self):
        """A getter for the time."""
        return self._time

    @time.setter
    def time(self, time_array):
        """A setter for the time (also sets the local time)."""
        if time_array is None:
            self._time = None
            self.time_local = None
            return

        self._time = np.ma.masked_invalid(time_array)
        if self.multwhite:
            self.time_local = np.ma.zeros(self._time.shape)
            for chan in self.fitted_channels:
                trim1, trim2 = get_trim(self.nints, chan)
                piece = self._time[trim1:trim2]
                self.time_local[trim1:trim2] = piece - piece.data[0]
        else:
            self.time_local = self._time - self._time.data[0]

    def _indices(self):
        """Integer indices n that appear in any brkamp/brkrate/brktime key."""
        if getattr(self, 'parameters', None) is None:
            return []
        cand = set()
        for key in self.parameters.dict.keys():
            for stem in ('brkamp', 'brkrate', 'brktime'):
                if key.startswith(stem):
                    digits = ''
                    for ch_ in key[len(stem):]:
                        if not ch_.isdigit():
                            break
                        digits += ch_
                    if digits:
                        cand.add(int(digits))
        return sorted(cand)

    def _read_ramps_for_chan(self, chan):
        """(time, amplitude, rate) of every ramp defined for a channel.

        Values are read at evaluation time with ``_get_param_value``, so
        they follow the parameters during a fit (Eureka >= 1.4 no longer
        calls ``_parse_coeffs`` from ``Model.update``).
        """
        out = []
        for n in self._indices():
            amp = self._get_param_value(f'brkamp{n}', default=None, chan=chan)
            rate = self._get_param_value(f'brkrate{n}', default=None,
                                         chan=chan)
            tbrk = self._get_param_value(f'brktime{n}', default=None,
                                         chan=chan)
            if amp is None or rate is None or tbrk is None or amp == 0.0:
                continue
            out.append((tbrk, amp, rate))
        return out

    def eval(self, channel=None, **kwargs):
        """Evaluate the break-ramp model.

        Parameters
        ----------
        channel : int; optional
            If not None, only consider one channel. Defaults to None.
        **kwargs : dict
            Must pass in the time array here if not already set.

        Returns
        -------
        lcfinal : np.ma.MaskedArray
            The model values at self.time.
        """
        nchan, channels = self._channels(channel)

        if self.time is None:
            self.time = kwargs.get('time')

        pieces = []
        for chan in channels:
            t = self.time_local
            if self.multwhite:
                t = split([t], self.nints, chan)[0]
            tt = np.ma.getdata(t).astype(float)
            lcpiece = np.ones(tt.shape)
            for tbrk, amp, rate in self._read_ramps_for_chan(chan):
                dt = tt - tbrk
                after = dt >= 0
                lcpiece[after] += amp*np.exp(-rate*dt[after])
            pieces.append(np.ma.masked_array(lcpiece,
                                             mask=np.ma.getmaskarray(t)))

        if len(pieces) == 1:
            return pieces[0]
        return np.ma.concatenate(pieces)
