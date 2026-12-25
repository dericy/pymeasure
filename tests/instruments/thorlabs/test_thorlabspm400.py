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

import pytest

from pymeasure.instruments.thorlabs.thorlabspm400 import ThorlabsPM400
from pymeasure.test import expected_protocol

NO_ERROR = ("SYST:ERR?", '0,"No error"')


def test_init():
    with expected_protocol(ThorlabsPM400, []):
        pass  # Verify that no communication happens at initialization.


def test_sensor():
    with expected_protocol(
        ThorlabsPM400,
        [("SYST:SENS:IDN?", "S120C,15031201,07-Apr-2025,1,18,289")],
    ) as inst:
        assert inst.sensor == {
            "name": "S120C", "serial": "15031201", "calibration": "07-Apr-2025",
            "type": "1", "subtype": "18", "flags": 289,
        }


@pytest.mark.parametrize("prop, command, value", [
    ("wavelength", "SENS:CORR:WAV", 852),
    ("beam_diameter", "SENS:CORR:BEAM", 2.5),
])
def test_control(prop, command, value):
    with expected_protocol(
        ThorlabsPM400,
        [(f"{command} {value:g}", None), NO_ERROR, (f"{command}?", f"{value:E}")],
    ) as inst:
        setattr(inst, prop, value)
        assert getattr(inst, prop) == pytest.approx(value)


def test_averaging_count():
    with expected_protocol(
        ThorlabsPM400,
        [("SENS:AVER:COUN 100", None), NO_ERROR, ("SENS:AVER:COUN?", "100")],
    ) as inst:
        inst.averaging_count = 100
        assert inst.averaging_count == 100


def test_averaging_count_out_of_range():
    with expected_protocol(ThorlabsPM400, []) as inst, pytest.raises(ValueError):
        inst.averaging_count = 0


@pytest.mark.parametrize("state, mapping", [(True, 1), (False, 0)])
def test_power_auto_range_enabled(state, mapping):
    with expected_protocol(
        ThorlabsPM400,
        [(f"SENS:POW:RANG:AUTO {mapping}", None), NO_ERROR, ("SENS:POW:RANG:AUTO?", mapping)],
    ) as inst:
        inst.power_auto_range_enabled = state
        assert inst.power_auto_range_enabled == state


@pytest.mark.parametrize("prop, command, response, value", [
    ("power", "MEAS:POW?", "4.530000E-04", 4.53e-4),
    ("energy", "MEAS:ENER?", "1.200000E-06", 1.2e-6),
    ("wavelength_min", "SENS:CORR:WAV? MIN", "4.000000E+02", 400),
    ("wavelength_max", "SENS:CORR:WAV? MAX", "1.100000E+03", 1100),
    ("zero_offset", "SENS:CORR:COLL:ZERO:MAGN?", "3.100000E-09", 3.1e-9),
])
def test_measurement(prop, command, response, value):
    with expected_protocol(ThorlabsPM400, [(command, response)]) as inst:
        assert getattr(inst, prop) == pytest.approx(value)


def test_zero(monkeypatch):
    monkeypatch.setattr("pymeasure.instruments.thorlabs.thorlabspm400.sleep", lambda t: None)
    with expected_protocol(
        ThorlabsPM400,
        [("SENS:CORR:COLL:ZERO:INIT", None), NO_ERROR,
         ("SENS:CORR:COLL:ZERO:STAT?", "1"),
         ("SENS:CORR:COLL:ZERO:STAT?", "0")],
    ) as inst:
        inst.zero()


def test_measure_power():
    with expected_protocol(
        ThorlabsPM400,
        [("MEAS:POW?", "1.0E-03"), ("MEAS:POW?", "3.0E-03")],
    ) as inst:
        mean, std = inst.measure_power(n=2)
        assert mean == pytest.approx(2e-3)
        assert std == pytest.approx(2 ** 0.5 * 1e-3)
