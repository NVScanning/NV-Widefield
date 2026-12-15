import pyvisa
import numpy as np

_SMU_STATE: dict[int, dict[str, float | str | None]] = {}


def _state_for(smu) -> dict[str, float | str | None]:
    key = id(smu)
    if key not in _SMU_STATE:
        _SMU_STATE[key] = {
            "mode": None,
            "i_set": None,
            "v_set": None,
            "v_meas": None,
            "i_meas": None,
        }
    return _SMU_STATE[key]


def connect_keithley_2450(resource_name: str | None = None, timeout_ms: int = 5000, backend: str | None = None):
    rm = pyvisa.ResourceManager(backend) if backend else pyvisa.ResourceManager()
    if resource_name is None:
        resources = rm.list_resources()
        matches = [r for r in resources if "0x2450" in r or ("USB" in r and "0x05e6" in r)]
        if not matches:
            raise RuntimeError(f"No Keithley 2450 USB resource found in: {resources}")
        resource_name = matches[0]

    smu = rm.open_resource(resource_name)
    smu.timeout = timeout_ms
    smu.write("*RST")
    smu.write("*CLS")
    _state_for(smu).update({"mode": None, "i_set": None, "v_set": None, "v_meas": None, "i_meas": None})
    return smu


def apply_current_bias(smu, i_applied: float, v_range: float, v_limit: float | None = None):
    i_val = float(i_applied)
    limit = float(v_range if v_limit is None else v_limit)
    smu.write(":SOUR:FUNC CURR")
    smu.write(f":SOUR:CURR:RANG {abs(i_val) if i_val != 0.0 else 1e-6}")
    smu.write(f":SOUR:CURR:VLIM {limit}")
    smu.write(f":SOUR:CURR:LEV {i_val}")
    smu.write(':SENS:FUNC "VOLT"')
    smu.write(f":SENS:VOLT:RANG {float(v_range)}")
    smu.write(":OUTP ON")
    _state_for(smu).update({"mode": "CURR", "i_set": i_val, "v_set": None})


def apply_voltage_bias(smu, v_applied: float, i_range: float, i_limit: float | None = None):
    v_val = float(v_applied)
    limit = float(i_range if i_limit is None else i_limit)
    smu.write(":SOUR:FUNC VOLT")
    smu.write(f":SOUR:VOLT:RANG {abs(v_val) if v_val != 0.0 else 20e-3}")
    smu.write(f":SOUR:VOLT:ILIM {limit}")
    smu.write(f":SOUR:VOLT:LEV {v_val}")
    smu.write(':SENS:FUNC "CURR"')
    smu.write(f":SENS:CURR:RANG {float(i_range)}")
    smu.write(":OUTP ON")
    _state_for(smu).update({"mode": "VOLT", "v_set": v_val, "i_set": None})


def read_voltage(smu) -> float:
    st = _state_for(smu)
    if st["mode"] == "CURR":
        v = float(smu.query(":READ?").strip().split(",")[-1])
    else:
        v = float(smu.query(":MEAS:VOLT?").strip().split(",")[-1])
    st["v_meas"] = v
    return v


def read_current(smu) -> float:
    st = _state_for(smu)
    if st["mode"] == "VOLT":
        i = float(smu.query(":READ?").strip().split(",")[-1])
    elif st["mode"] == "CURR" and st["i_set"] is not None:
        i = float(st["i_set"])
    else:
        i = float(smu.query(":MEAS:CURR?").strip().split(",")[-1])
    st["i_meas"] = i
    return i


def read_resistance(smu) -> float:
    st = _state_for(smu)
    if st["mode"] == "CURR":
        v = read_voltage(smu)
        i = float(st["i_set"]) if st["i_set"] is not None else read_current(smu)
        if i == 0.0:
            return np.inf
            # raise ZeroDivisionError("Cannot compute resistance from voltage when sourced current is 0.")
        return v / i
    if st["mode"] == "VOLT":
        i = read_current(smu)
        v = float(st["v_set"]) if st["v_set"] is not None else read_voltage(smu)
        if i == 0.0:
            raise ZeroDivisionError("Cannot compute resistance when measured current is 0.")
        return v / i
    return float(smu.query(":MEAS:RES?").strip().split(",")[-1])


def read_power(smu) -> float:
    st = _state_for(smu)
    if st["mode"] == "CURR":
        v = read_voltage(smu)
        i = float(st["i_set"]) if st["i_set"] is not None else read_current(smu)
        return v * i
    if st["mode"] == "VOLT":
        i = read_current(smu)
        v = float(st["v_set"]) if st["v_set"] is not None else read_voltage(smu)
        return v * i
    return float(smu.query(":MEAS:POW?").strip().split(",")[-1])