"""
庫倫摩擦模型 (Coulomb Friction)

滑動接觸面上的摩擦力，使用罰則正則化 (penalty regularization)
實現黏滯-滑動 (stick-slip) 行為。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from solver.contact.detection import ContactPair


@dataclass
class FrictionState:
    is_sliding: bool
    normal_force: float
    friction_force: float
    slip_distance: float


def _tangent_vector(normal: np.ndarray) -> np.ndarray:
    """Return the unit tangent (perpendicular to *normal* in 2-D)."""
    return np.array([-normal[1], normal[0]])


def coulomb_friction_force(
    contacts: list[ContactPair],
    k_penalty: float,
    mu: float,
    tangential_slip: dict[int, np.ndarray],
    ndof_per_node: int = 2,
    n_nodes: int | None = None,
) -> tuple[np.ndarray, list[FrictionState]]:
    """Compute global friction force vector and per-contact state.

    Parameters
    ----------
    contacts : active contact pairs (from detection).
    k_penalty : normal penalty stiffness (also used for tangential penalty).
    mu : Coulomb friction coefficient.
    tangential_slip : ``{slave_node_id: displacement_vector}`` — the
        relative tangential displacement accumulated at the contact point.
    n_nodes : total nodes in the mesh (for sizing the force vector).
        Inferred from *tangential_slip* keys if not given.
    ndof_per_node : DOFs per node (2 for 2-D).

    Returns
    -------
    F_friction : global friction force vector (n_dof,).
    states : per-contact :class:`FrictionState` list.
    """
    if n_nodes is None:
        max_id = 0
        for cp in contacts:
            max_id = max(max_id, cp.slave_node,
                         cp.master_segment[0], cp.master_segment[1])
        n_nodes = max_id + 1

    n_dof = n_nodes * ndof_per_node
    F_friction = np.zeros(n_dof)
    states: list[FrictionState] = []

    k_t = k_penalty

    for cp in contacts:
        if cp.gap >= 0.0:
            states.append(FrictionState(False, 0.0, 0.0, 0.0))
            continue

        f_n = k_penalty * abs(cp.gap)
        slip = tangential_slip.get(cp.slave_node)

        if slip is None or np.linalg.norm(slip) < 1e-30:
            states.append(FrictionState(False, f_n, 0.0, 0.0))
            continue

        t = _tangent_vector(cp.normal)
        slip_t = float(np.dot(slip, t))
        slip_dist = abs(slip_t)

        f_t_trial = k_t * slip_dist
        f_t_limit = mu * f_n

        if f_t_trial <= f_t_limit:
            # Stick
            is_sliding = False
            f_t_mag = f_t_trial
        else:
            # Slip — cap at Coulomb limit
            is_sliding = True
            f_t_mag = f_t_limit

        sign = 1.0 if slip_t >= 0.0 else -1.0
        f_vec = f_t_mag * sign * t

        s = cp.slave_node
        n1, n2 = cp.master_segment
        xi = cp.xi

        sd = s * ndof_per_node
        F_friction[sd: sd + ndof_per_node] += f_vec

        n1d = n1 * ndof_per_node
        F_friction[n1d: n1d + ndof_per_node] -= (1.0 - xi) * f_vec

        n2d = n2 * ndof_per_node
        F_friction[n2d: n2d + ndof_per_node] -= xi * f_vec

        states.append(FrictionState(is_sliding, f_n, f_t_mag, slip_dist))

    return F_friction, states
