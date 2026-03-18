"""
工程常數與單位倍率表
"""

import math

PI = math.pi
GRAVITY = 9.80665  # m/s²

# 單位倍率 → SI
LENGTH_TO_M = {
    "m": 1.0,
    "mm": 1e-3,
    "cm": 1e-2,
    "in": 0.0254,
    "ft": 0.3048,
}

FORCE_TO_N = {
    "N": 1.0,
    "kN": 1e3,
    "lbf": 4.44822,
}

STRESS_TO_PA = {
    "Pa": 1.0,
    "kPa": 1e3,
    "MPa": 1e6,
    "GPa": 1e9,
    "psi": 6894.76,
}

TORQUE_TO_NM = {
    "N·m": 1.0,
    "Nm": 1.0,
    "N·mm": 1e-3,
    "kN·m": 1e3,
}

ANGLE_TO_RAD = {
    "rad": 1.0,
    "deg": math.pi / 180.0,
}
