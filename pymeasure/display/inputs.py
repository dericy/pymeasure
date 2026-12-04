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
import re
from collections.abc import Callable
from typing import Any, Generic, Literal, TypeVar, cast

from pyqtgraph import SpinBox

from pymeasure.experiment.parameters import (
    BooleanParameter,
    FloatParameter,
    IntegerParameter,
    ListParameter,
    Parameter,
    PhysicalParameter,
)

from .Qt import QtCore, QtGui, QtWidgets

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


class TrailingButton(QtWidgets.QPushButton):
    WIDTH: int = 20

    def __init__(self, glyph: str, slot: Callable, tooltip: str, *args, **kwargs) -> None:
        super().__init__(glyph, *args, **kwargs)
        self.setStyleSheet(
            """
            QPushButton {
            background: transparent;
            border: none;
            color: lightgray;
            }

            QPushButton:hover {
            color: black;
            }
            """
        )
        self.setFixedWidth(self.WIDTH)
        self.setToolTip(tooltip)
        self.clicked.connect(slot)


P = TypeVar("P", bound=Parameter)
Q = TypeVar("Q", bound=QtWidgets.QWidget)


class Input(QtWidgets.QWidget, Generic[P, Q]):
    """
    Generic class that defines and input QWidget and connects a :mod:`Parameter <.parameters>`
    object to a GUI input box.

    :param parameter: The parameter to connect to this input box.
    :attr parameter: Read-only property to access the associated parameter.
    """

    def __init__(self, widget: Q, parameter: P, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)

        self._layout = QtWidgets.QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        self._layout.setSpacing(0)

        self.widget = widget
        self.widget.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                                  QtWidgets.QSizePolicy.Policy.Preferred)
        self._layout.addWidget(self.widget)

        self._trailing_layout = QtWidgets.QHBoxLayout()
        self._trailing_layout.setContentsMargins(0, 0, 0, 0)
        self._trailing_layout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self._trailing_widget = QtWidgets.QWidget()
        self._trailing_widget.setLayout(self._trailing_layout)
        self.current_width = 0
        self._trailing_layout.setSpacing(0)
        self._layout.addWidget(self._trailing_widget)

        self._parameter = None
        self.set_parameter(parameter)

        self.reset_button = TrailingButton("⟳", self.reset, "Reset to default")
        self.add_trailing_button(self.reset_button)

        self.set_trailing_buttons_visibility(False)

    def set_parameter(self, parameter: P) -> None:
        """
        Connects a new parameter to the input, and initializes the input
        value.

        :param parameter: parameter to connect.
        """
        self._parameter = parameter

        if parameter.is_set():
            self.set_value(parameter.value)

        units = getattr(parameter, 'units', None)
        if units:
            self.set_units(f" {units}")

        self.setToolTip(parameter._cli_help_fields())

    def set_value(self, value) -> None:
        return None

    def set_units(self, units: str) -> None:
        return None

    def get_value(self) -> Any:
        return None

    def update_parameter(self) -> None:
        """
        Update the parameter value with the Input GUI element's current value.
        """
        self._parameter.value = self.get_value()

    def reset(self) -> None:
        if self._parameter.default is not None:
            self.set_value(self._parameter.default)

    def add_trailing_button(self, button: TrailingButton) -> None:
        self._trailing_layout.addWidget(button)
        self.current_width += TrailingButton.WIDTH
        self._trailing_widget.setFixedWidth(self.current_width)

    def set_trailing_buttons_visibility(self, value: bool) -> None:
        for i in range(self._trailing_layout.count()):
            if (item := self._trailing_layout.itemAt(i).widget()):
                item.setVisible(value)

    def event(self, e: QtCore.QEvent):
        if e.type() == QtCore.QEvent.Type.HoverEnter:
            self.set_trailing_buttons_visibility(True)
        elif e.type() == QtCore.QEvent.Type.HoverLeave:
            self.set_trailing_buttons_visibility(False)
        return super().event(e)

    @property
    def parameter(self) -> Parameter | None:
        """
        The connected parameter object. Read-only property; see
        :meth:`set_parameter`.

        Note that reading this property will have the side-effect of updating
        its value from the GUI input box.
        """
        self.update_parameter()
        return self._parameter


class StringInput(Input[Parameter, QtWidgets.QLineEdit]):
    """
    String input box connected to a :class:`Parameter`. Parameter subclasses
    that are string-based may also use this input, but non-string parameters
    should use more specialised input classes.
    """

    def __init__(self, parameter, parent=None, **kwargs):
        super().__init__(widget=QtWidgets.QLineEdit(), parameter=parameter, parent=parent, **kwargs)

    def set_value(self, value: str) -> None:
        return self.widget.setText(value)

    def get_value(self) -> Any:
        return self.widget.text()


class IntegerInput(Input[IntegerParameter, QtWidgets.QSpinBox]):
    """
    Spin input box for integer values, connected to a :class:`IntegerParameter`.
    """

    def __init__(self, parameter, parent=None, **kwargs):
        super().__init__(widget=QtWidgets.QSpinBox(), parameter=parameter, parent=parent,
                         **kwargs)
        if parameter.step:
            self.widget.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.UpDownArrows)
            self.widget.setSingleStep(parameter.step)
            self.widget.setEnabled(True)
        else:
            self.widget.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)

    def set_parameter(self, parameter):
        # Override from :class:`Input`
        self.widget.setMinimum(parameter.minimum)
        self.widget.setMaximum(parameter.maximum)
        super().set_parameter(parameter)  # default gets set here, after min/max

    def stepEnabled(self):
        if self.parameter.step:
            return QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepUpEnabled | \
                QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        else:
            return QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepNone

    def set_value(self, value):
        self.widget.setValue(value)

    def set_units(self, units: str) -> None:
        self.widget.setSuffix(units)

    def get_value(self) -> int:
        return self.widget.value()


class BooleanInput(Input[BooleanParameter, QtWidgets.QCheckBox]):
    """
    Checkbox for boolean values, connected to a :class:`BooleanParameter`.
    """

    def __init__(self, parameter, parent=None, **kwargs):
        super().__init__(widget=QtWidgets.QCheckBox(), parameter=parameter, parent=parent, **kwargs)

    def set_parameter(self, parameter):
        # Override from :class:`Input`
        self.widget.setText(parameter.name)
        super().set_parameter(parameter)

    def set_value(self, value) -> None:
        self.widget.setChecked(value)

    def get_value(self) -> Any:
        return self.widget.isChecked()


class ListInput(Input[ListParameter, QtWidgets.QComboBox]):
    """
    Dropdown for list values, connected to a :class:`ListParameter`.
    """

    def __init__(self, parameter: ListParameter, parent=None, **kwargs):
        super().__init__(widget=QtWidgets.QComboBox(), parameter=parameter, parent=parent, **kwargs)
        self._stringChoices = None
        self.widget.setEditable(False)

    def set_parameter(self, parameter):
        # Override from :class:`Input`
        if hasattr(parameter, 'units') and parameter.units:
            suffix = f" {parameter.units}"
        else:
            suffix = ""

        choices = parameter.choices
        self._stringChoices = (
            tuple((str(choice) + suffix) for choice in choices) if choices is not None else ()
        )
        self.widget.clear()
        self.widget.addItems(self._stringChoices)
        super().set_parameter(parameter)

    def set_value(self, value: Any) -> None:
        choices = self._parameter.choices if self._parameter is not None else None
        if choices is None:
            raise ValueError("Cannot set the value: the parameter has no choices.")
        try:
            index = choices.index(value)
        except ValueError as e:  # choice invalid
            raise ValueError(f"Invalid choice for parameter. Must be one of {choices!s}") from e
        self.widget.setCurrentIndex(index)

    # TODO: This class does not cleanly separate
    # between value and units, setting units in set_parameter

    def set_units(self, units: str) -> None:
        pass

    def get_value(self) -> Any:
        choices = self._parameter.choices if self._parameter is not None else None
        if choices is None:
            raise ValueError("Cannot determine the value: the parameter has no choices.")
        return choices[self.widget.currentIndex()]


class ScientificSpinBox(QtWidgets.QDoubleSpinBox):
    """
    :class:`QtWidgets.QDoubleSpinBox` that displays and accepts values in scientific notation when
    appropriate, adds the units of its :class:`FloatParameter` to the text, and can step
    logarithmically (:code:`step_type="log"`). Connect the parameter with :meth:`set_parameter`.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._parameter: FloatParameter | None = None
        self.validator: QtGui.QDoubleValidator | None = None

    def set_parameter(self, parameter: FloatParameter) -> None:
        self._parameter = parameter  # required before setDecimals, which calls self.validate
        self.validator = QtGui.QDoubleValidator(
            parameter.minimum,
            parameter.maximum,
            parameter.decimals,
            self)
        self.setDecimals(parameter.decimals)
        self.setMinimum(parameter.minimum)
        self.setMaximum(parameter.maximum)
        self.validator.setNotation(QtGui.QDoubleValidator.Notation.ScientificNotation)

    def validate(self, input: str | None, pos: int) -> tuple[QtGui.QValidator.State, str, int]:
        if self.validator is None or self._parameter is None:
            return super().validate(input, pos)
        if input is not None and self._parameter.units:
            input = input[:-(len(self._parameter.units) + 1)]
            result = self.validator.validate(input, pos)
            return result[0], result[1] + f" {self._parameter.units}", result[2]
        else:
            return self.validator.validate(input, pos)

    def fixCase(self, text: str) -> None:
        line_edit = self.lineEdit()
        if line_edit is None:
            return
        line_edit.setText(text.lower())

    def toDouble(self, string: str) -> float:
        value, success = self.validator.locale().toDouble(string)
        if not success:
            raise ValueError('String could not be converted to a double')
        else:
            return value

    def toString(self, value: float, format: str = 'g', precision: int = 6) -> str:
        return self.validator.locale().toString(value, format, precision)

    def valueFromText(self, text: str | None) -> float:
        text = str(text)
        if self._parameter.units:
            text = text[:-(len(self._parameter.units) + 1)]
        try:
            val = self.toDouble(text)
        except ValueError:
            val = self._parameter.default
        if val is None:
            val = 0.0
        return val

    def textFromValue(self, v: float) -> str:
        string = self.toString(v).replace("e+", "e")
        string = re.sub(r"e(-?)0*(\d+)", r"e\1\2", string)
        return string

    def stepBy(self, steps: int) -> None:
        value = self.value()
        if self._parameter.step_type == "log":
            sign = 1 if value >= 0 else -1
            self.setValue(value * cast(float, self._parameter.step) ** (sign * steps))
        else:
            super().stepBy(steps)

    def stepEnabled(self):
        if self._parameter is not None and self._parameter.step:
            return QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepUpEnabled | \
                QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        else:
            return QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepNone


class ScientificInput(Input[FloatParameter, ScientificSpinBox]):
    """
    Spinner input box for floating-point values, connected to a
    :class:`FloatParameter`. This box will display and accept values in
    scientific notation when appropriate.

    .. seealso::
        Class :class:`~.FloatInput`
            For a non-scientific floating-point input box.
    """

    def __init__(self, parameter: FloatParameter, parent=None, **kwargs):
        super().__init__(widget=ScientificSpinBox(), parameter=parameter, parent=parent, **kwargs)
        if parameter.step:
            self.widget.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.UpDownArrows)
            self.widget.setSingleStep(parameter.step)
            self.widget.setEnabled(True)
        else:
            self.widget.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)

    def set_parameter(self, parameter: FloatParameter) -> None:
        # Override from :class:`Input`
        self.widget.set_parameter(parameter)  # min/max/decimals first, then the default value
        super().set_parameter(parameter)

    def set_value(self, value) -> None:
        self.widget.setValue(value)

    def set_units(self, units: str) -> None:
        self.widget.setSuffix(units)

    def get_value(self) -> Any:
        return self.widget.value()


class VectorInput(StringInput):
    """
    String input box connected to a :class:`VectorParameter`. This box will
    display and accept lists.
    """
    # TODO: Turn this into an editable list with item delegates

    def set_value(self, value):  # override the method from StringInput
        value = "[" + ", ".join(map(str, value)) + "]"
        # QtWidgets.QLineEdit has a setText() method instead of setValue()
        self.widget.setText(value)


class UncertaintyWidget(QtWidgets.QWidget):
    _uncertainty_type: Literal["absolute", "relative", "percentage"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.h_layout = QtWidgets.QHBoxLayout(self)
        self.h_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.h_layout.setContentsMargins(0, 0, 0, 0)

        self._uncertainty_type = "absolute"
        self._units = ""

        self.quant_spin_box = SpinBox()
        self.quant_spin_box.setFixedHeight(23)
        self.h_layout.addWidget(self.quant_spin_box)

        self.pm_label = QtWidgets.QLabel("±")
        self.h_layout.addWidget(self.pm_label)

        self.uncert_spin_box = SpinBox()
        self.uncert_spin_box.setFixedHeight(23)
        self.h_layout.addWidget(self.uncert_spin_box)

    @property
    def uncertainty_type(self) -> Literal["absolute", "relative", "percentage"]:
        return self._uncertainty_type

    @uncertainty_type.setter
    def uncertainty_type(self, value: Literal["absolute", "relative", "percentage"]):
        if value == "absolute":
            self.uncert_spin_box.setSuffix(self._units)
        elif value == "percentage":
            self.uncert_spin_box.setSuffix("%")
        elif value == "relative":
            self.uncert_spin_box.setSuffix("")
        else:
            raise ValueError("Uncertainty type must be absolute, relative, or percentage!")

        self._uncertainty_type = value

    def set_value(self, value: list):
        self.quant_spin_box.setValue(value[0])
        self.uncert_spin_box.setValue(value[1])

    def get_value(self) -> list:
        return [self.quant_spin_box.value(), self.uncert_spin_box.value()]

    def set_units(self, units: str):
        self._units = units
        self.quant_spin_box.setSuffix(units)


class UncertQuantInput(Input[PhysicalParameter, UncertaintyWidget]):
    _default_uncert: Literal["absolute", "relative", "percentage"]

    def __init__(self, parameter: PhysicalParameter, *args, **kwargs):
        super().__init__(UncertaintyWidget(), parameter, *args, **kwargs)
        self.pm_button = TrailingButton("±", self._change_uncert_type, "Change uncertainty type")
        self.add_trailing_button(self.pm_button)
        self.widget.setMinimumHeight(22)

    def set_value(self, value: list):
        self.widget.set_value(value)

    def set_parameter(self, parameter: PhysicalParameter) -> None:
        parameter.uncertainty_type = self.widget.uncertainty_type
        self._default_uncert = parameter.uncertainty_type
        super().set_parameter(parameter)

    def reset(self) -> None:
        self.widget.uncertainty_type = self._default_uncert
        super().reset()

    def set_units(self, units: str) -> None:
        self.widget.set_units(units)

    def get_value(self) -> Any:
        return self.widget.get_value()

    def _change_uncert_type(self) -> None:
        if self.widget.uncertainty_type == "absolute":
            self.widget.uncertainty_type = "percentage"
            curr_val = self.widget.get_value()
            self.widget.set_value([curr_val[0], curr_val[1] / curr_val[0] * 100])
        else:
            self.widget.uncertainty_type = "absolute"
            curr_val = self.widget.get_value()
            self.widget.set_value([curr_val[0], curr_val[0] * curr_val[1] / 100])

