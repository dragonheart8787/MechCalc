from __future__ import annotations

import numpy as np


def _to_stress_tensor(stress_vector: np.ndarray) -> np.ndarray:
    s = np.asarray(stress_vector, dtype=float)
    if s.shape == (6,):
        return np.array([
            [s[0], s[3], s[5]],
            [s[3], s[1], s[4]],
            [s[5], s[4], s[2]],
        ])
    if s.shape == (3,):
        return np.array([
            [s[0], s[2], 0.0],
            [s[2], s[1], 0.0],
            [0.0, 0.0, 0.0],
        ])
    raise ValueError(f"Stress vector must be length 3 or 6, got {s.shape}")


def principal_stresses(stress_vector: np.ndarray) -> np.ndarray:
    """Return principal stresses sorted descending: σ1 >= σ2 >= σ3."""
    tensor = _to_stress_tensor(stress_vector)
    eigvals = np.linalg.eigvalsh(tensor)
    return np.sort(eigvals)[::-1]


def stress_invariants(stress_vector: np.ndarray) -> tuple[float, float, float]:
    """Return stress invariants (I1, J2, J3).

    I1 = tr(σ),  J2 = 0.5 * s_ij * s_ij,  J3 = det(s)
    where s is the deviatoric stress tensor.
    """
    tensor = _to_stress_tensor(stress_vector)
    I1 = float(np.trace(tensor))
    dev = tensor - (I1 / 3.0) * np.eye(3)
    J2 = float(0.5 * np.tensordot(dev, dev, axes=2))
    J3 = float(np.linalg.det(dev))
    return I1, J2, J3


def von_mises_criterion(
    stress: np.ndarray, yield_strength: float
) -> tuple[float, float, bool]:
    """Von Mises failure criterion.

    Returns (equivalent_stress, safety_factor, passed).
    passed=True means the material has NOT yielded.
    """
    _, J2, _ = stress_invariants(stress)
    sigma_eq = float(np.sqrt(3.0 * J2))
    sf = yield_strength / sigma_eq if sigma_eq > 0 else float("inf")
    return sigma_eq, sf, sf >= 1.0


def tresca_criterion(
    stress: np.ndarray, yield_strength: float
) -> tuple[float, float, bool]:
    """Tresca failure criterion.

    Returns (max_shear_stress, safety_factor, passed).
    """
    principals = principal_stresses(stress)
    max_shear = float(0.5 * (principals[0] - principals[2]))
    allowable = yield_strength / 2.0
    sf = allowable / max_shear if max_shear > 0 else float("inf")
    return max_shear, sf, sf >= 1.0


def mohr_coulomb_criterion(
    stress: np.ndarray, cohesion: float, friction_angle_deg: float
) -> tuple[float, bool]:
    """Mohr-Coulomb failure criterion.

    Returns (f_value, passed).  f_value <= 0 means safe.
    f = σ1 - σ3 - (σ1 + σ3)*sin(φ) - 2c*cos(φ)
    """
    principals = principal_stresses(stress)
    s1, s3 = principals[0], principals[2]
    phi = np.radians(friction_angle_deg)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    f = (s1 - s3) - (s1 + s3) * sin_phi - 2.0 * cohesion * cos_phi
    return float(f), f <= 0.0


def max_principal_stress_criterion(
    stress: np.ndarray, ultimate_tensile: float, ultimate_compressive: float
) -> tuple[float, float, float, bool]:
    """Maximum principal stress criterion.

    Returns (max_principal, min_principal, safety_factor, passed).
    """
    principals = principal_stresses(stress)
    s1, s3 = float(principals[0]), float(principals[2])

    sf_tensile = ultimate_tensile / s1 if s1 > 0 else float("inf")
    sf_compressive = ultimate_compressive / abs(s3) if s3 < 0 else float("inf")
    sf = min(sf_tensile, sf_compressive)

    passed = s1 <= ultimate_tensile and abs(s3) <= ultimate_compressive
    return s1, s3, sf, passed


def tsai_wu_criterion(
    stress: np.ndarray, strengths: dict[str, float]
) -> tuple[float, bool]:
    """Tsai-Wu failure criterion for composite materials.

    stress: [σ1, σ2, τ12] in material coordinates (length-3 vector).
    strengths: dict with keys 'Xt', 'Xc', 'Yt', 'Yc', 'S12'.
      Xt/Xc = tensile/compressive strength in fibre direction
      Yt/Yc = tensile/compressive strength in transverse direction
      S12   = in-plane shear strength

    Returns (failure_index, passed).  index < 1 means safe.
    """
    s = np.asarray(stress, dtype=float)
    if s.shape != (3,):
        raise ValueError("Tsai-Wu expects stress vector of length 3: [σ1, σ2, τ12]")

    Xt = strengths["Xt"]
    Xc = strengths["Xc"]
    Yt = strengths["Yt"]
    Yc = strengths["Yc"]
    S12 = strengths["S12"]

    F1 = 1.0 / Xt - 1.0 / Xc
    F2 = 1.0 / Yt - 1.0 / Yc
    F11 = 1.0 / (Xt * Xc)
    F22 = 1.0 / (Yt * Yc)
    F66 = 1.0 / (S12 * S12)
    F12 = -0.5 * np.sqrt(F11 * F22)

    s1, s2, t12 = s
    index = (
        F1 * s1 + F2 * s2
        + F11 * s1 * s1 + F22 * s2 * s2 + F66 * t12 * t12
        + 2.0 * F12 * s1 * s2
    )

    return float(index), index < 1.0
