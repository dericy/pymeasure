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

# Device tests for the Thorlabs PM400.
#
# Setup: connect the PM400 by USB with a sensor attached, console in NI-VISA mode
# (Power Meter Driver Switcher). The tests only read values and change no setting.
#
# Run with
#     pytest -k pm400 --device-address "USB0::0x1313::0x80xx::P50xxxxx::INSTR"

import pytest

from pymeasure.instruments.thorlabs.thorlabspm400 import ThorlabsPM400

READ_ONLY = ["sensor", "wavelength", "wavelength_min", "wavelength_max", "beam_diameter",
             "averaging_count", "power_auto_range_enabled", "power", "zeroing", "zero_offset"]


@pytest.fixture(scope="module")
def pm400(connected_device_address):
    pm400 = ThorlabsPM400(connected_device_address)
    pm400.clear()
    return pm400


@pytest.fixture
def cleared_pm400(pm400):
    pm400.clear()
    return pm400


def test_id(pm400):
    assert "PM400" in pm400.id.upper()


def test_sensor_connected(cleared_pm400):
    assert cleared_pm400.sensor["name"].lower() != "no sensor"


@pytest.mark.parametrize("name", READ_ONLY)
def test_query(cleared_pm400, name):
    assert getattr(cleared_pm400, name) is not None
    assert cleared_pm400.check_errors() == []


def test_wavelength_in_sensor_range(cleared_pm400):
    pm = cleared_pm400
    assert pm.wavelength_min <= pm.wavelength <= pm.wavelength_max
