#
# This file is part of the PyMeasure package.
#
# Copyright (c) 2013-2026 PyMeasure Developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#

import logging
from time import monotonic, sleep

from pymeasure.instruments import Instrument, SCPIMixin
from pymeasure.instruments.validators import strict_discrete_set, strict_range

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


def _sensor_info(values):
    """Turn the SYST:SENS:IDN? response into a dict."""
    keys = ("name", "serial", "calibration", "type", "subtype", "flags")
    info = dict(zip(keys, values))
    info["flags"] = int(float(info.get("flags", 0)))
    return info


class ThorlabsPM400(SCPIMixin, Instrument):
    """Represent the Thorlabs PM400 optical power and energy meter console.

    The console has to be in NI-VISA (USBTMC) mode to be found by VISA; consoles set up by the
    Optical Power Monitor software are in TLPM mode and do not appear in ``list_resources()``.
    Use the Power Meter Driver Switcher to change the mode.

    .. code-block:: python

        pm = ThorlabsPM400("USB0::0x1313::0x80xx::P50xxxxx::INSTR")
        pm.wavelength = 852
        pm.power_auto_range_enabled = True
        pm.averaging_count = 100
        print(pm.power)

    :param adapter: VISA resource name or adapter instance.
    :param str name: Name of the instrument.
    :param \\**kwargs: Keyword arguments passed to the adapter.
    """

    def __init__(self, adapter, name="Thorlabs PM400", **kwargs):
        super().__init__(adapter, name, **kwargs)

    sensor = Instrument.measurement(
        "SYST:SENS:IDN?",
        """Get information on the connected sensor (dict with name, serial, calibration,
        type, subtype and flags).""",
        cast=str,
        get_process_list=_sensor_info,
    )

    wavelength = Instrument.control(
        "SENS:CORR:WAV?",
        "SENS:CORR:WAV %g",
        """Control the wavelength used for the sensor's responsivity correction in nm (float).

        The allowed range depends on the sensor, see :attr:`wavelength_min` and
        :attr:`wavelength_max`.
        """,
        check_set_errors=True,
    )

    wavelength_min = Instrument.measurement(
        "SENS:CORR:WAV? MIN",
        """Get the minimum correction wavelength of the sensor in nm (float).""",
    )

    wavelength_max = Instrument.measurement(
        "SENS:CORR:WAV? MAX",
        """Get the maximum correction wavelength of the sensor in nm (float).""",
    )

    beam_diameter = Instrument.control(
        "SENS:CORR:BEAM?",
        "SENS:CORR:BEAM %g",
        """Control the beam diameter in mm used for power density readings (float).""",
        check_set_errors=True,
    )

    averaging_count = Instrument.control(
        "SENS:AVER:COUN?",
        "SENS:AVER:COUN %d",
        """Control the number of samples averaged per reading (int strictly from 1 to 100000).

        One sample takes roughly 0.3 ms.
        """,
        validator=strict_range,
        values=[1, 100000],
        cast=int,
        check_set_errors=True,
    )

    power_auto_range_enabled = Instrument.control(
        "SENS:POW:RANG:AUTO?",
        "SENS:POW:RANG:AUTO %d",
        """Control whether the power range is selected automatically (boolean).""",
        validator=strict_discrete_set,
        map_values=True,
        values={True: 1, False: 0},
        cast=int,
        check_set_errors=True,
    )

    power = Instrument.measurement(
        "MEAS:POW?",
        """Measure the optical power in W (float).""",
    )

    energy = Instrument.measurement(
        "MEAS:ENER?",
        """Measure the pulse energy in J, for energy sensors (float).""",
    )

    # Zero adjustment commands not yet confirmed on a PM400.
    zeroing = Instrument.measurement(
        "SENS:CORR:COLL:ZERO:STAT?",
        """Get whether a zero adjustment is running (boolean).""",
        cast=int,
        map_values=True,
        values={True: 1, False: 0},
    )

    zero_offset = Instrument.measurement(
        "SENS:CORR:COLL:ZERO:MAGN?",
        """Get the zero offset subtracted from readings, in W or J (float).""",
    )

    def zero(self, timeout=10, poll=0.2):
        """Run a dark zero adjustment and wait until it has finished.

        Block the light to the sensor before calling this.

        :param float timeout: Maximum waiting time in s.
        :param float poll: Interval between status checks in s.
        :raises TimeoutError: If the adjustment does not finish within `timeout`.
        """
        self.write("SENS:CORR:COLL:ZERO:INIT")
        self.check_set_errors()
        start = monotonic()
        while self.zeroing:
            if monotonic() - start > timeout:
                raise TimeoutError(f"Zero adjustment did not finish within {timeout} s.")
            sleep(poll)

    def measure_power(self, n=10, delay=0):
        """Take `n` power readings and return their mean and standard deviation in W.

        :param int n: Number of readings.
        :param float delay: Waiting time between readings in s.
        :return: (mean, standard deviation)
        """
        readings = []
        for _ in range(n):
            readings.append(self.power)
            if delay:
                sleep(delay)
        mean = sum(readings) / n
        std = (sum((r - mean) ** 2 for r in readings) / (n - 1)) ** 0.5 if n > 1 else 0.0
        return mean, std
