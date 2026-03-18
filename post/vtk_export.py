"""
VTK 檔案匯出

產生 Legacy VTK 格式 (.vtk) 的非結構化網格檔案，
可用 ParaView 開啟做進階後處理。
"""
from __future__ import annotations

import os

import numpy as np

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
import config

VTK_CELL_TYPES: dict[ElementType, int] = {
    ElementType.TRI3: 5,
    ElementType.QUAD4: 9,
    ElementType.TET4: 10,
    ElementType.HEX8: 12,
}


def write_vtk(
    mesh: FEMesh,
    filename: str = "result.vtk",
    point_data: dict[str, np.ndarray] | None = None,
    cell_data: dict[str, dict[ElementType, np.ndarray]] | None = None,
) -> str:
    """Write a Legacy VTK unstructured grid file (ASCII).

    Parameters
    ----------
    point_data : ``{"name": ndarray (n_nodes,) or (n_nodes, 3)}``
    cell_data  : ``{"name": {ElementType: ndarray (n_elem, n_comp)}}``

    Returns
    -------
    Saved file path.
    """
    filepath = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    n_nodes = mesh.n_nodes
    ndim = mesh.ndim
    nodes = mesh.nodes

    ordered_etypes: list[ElementType] = []
    for etype in mesh.elements:
        if etype in VTK_CELL_TYPES:
            ordered_etypes.append(etype)

    total_cells = sum(mesh.elements[et].shape[0] for et in ordered_etypes)
    total_conn_ints = sum(
        mesh.elements[et].shape[0] * (mesh.elements[et].shape[1] + 1)
        for et in ordered_etypes
    )

    with open(filepath, "w", newline="\n") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("MechCalc FEM result\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")

        f.write(f"POINTS {n_nodes} double\n")
        for i in range(n_nodes):
            coords = nodes[i]
            if ndim == 2:
                f.write(f"{coords[0]:.10e} {coords[1]:.10e} 0.0\n")
            else:
                f.write(
                    f"{coords[0]:.10e} {coords[1]:.10e} {coords[2]:.10e}\n"
                )

        f.write(f"CELLS {total_cells} {total_conn_ints}\n")
        for etype in ordered_etypes:
            conn = mesh.elements[etype]
            n_per = conn.shape[1]
            for e in range(conn.shape[0]):
                nids = " ".join(str(int(n)) for n in conn[e])
                f.write(f"{n_per} {nids}\n")

        f.write(f"CELL_TYPES {total_cells}\n")
        for etype in ordered_etypes:
            vtk_type = VTK_CELL_TYPES[etype]
            n_elem = mesh.elements[etype].shape[0]
            for _ in range(n_elem):
                f.write(f"{vtk_type}\n")

        if point_data:
            f.write(f"POINT_DATA {n_nodes}\n")
            for name, arr in point_data.items():
                arr = np.asarray(arr)
                if arr.ndim == 1:
                    f.write(f"SCALARS {name} double 1\n")
                    f.write("LOOKUP_TABLE default\n")
                    for v in arr:
                        f.write(f"{float(v):.10e}\n")
                else:
                    n_comp = arr.shape[1]
                    if n_comp == 3:
                        f.write(f"VECTORS {name} double\n")
                        for row in arr:
                            f.write(
                                f"{row[0]:.10e} {row[1]:.10e} {row[2]:.10e}\n"
                            )
                    elif n_comp == 2:
                        f.write(f"VECTORS {name} double\n")
                        for row in arr:
                            f.write(
                                f"{row[0]:.10e} {row[1]:.10e} 0.0\n"
                            )
                    else:
                        f.write(f"SCALARS {name} double {n_comp}\n")
                        f.write("LOOKUP_TABLE default\n")
                        for row in arr:
                            f.write(
                                " ".join(f"{float(v):.10e}" for v in row)
                                + "\n"
                            )

        if cell_data:
            f.write(f"CELL_DATA {total_cells}\n")
            for name, etype_arrays in cell_data.items():
                first_arr = next(iter(etype_arrays.values()))
                first_arr = np.atleast_2d(first_arr)
                n_comp = first_arr.shape[1]

                if n_comp == 1:
                    f.write(f"SCALARS {name} double 1\n")
                    f.write("LOOKUP_TABLE default\n")
                elif n_comp == 3:
                    f.write(f"VECTORS {name} double\n")
                else:
                    f.write(f"SCALARS {name} double {n_comp}\n")
                    f.write("LOOKUP_TABLE default\n")

                for etype in ordered_etypes:
                    if etype not in etype_arrays:
                        n_elem = mesh.elements[etype].shape[0]
                        for _ in range(n_elem):
                            f.write(
                                " ".join(["0.0"] * max(n_comp, 3 if n_comp == 3 else n_comp))
                                + "\n"
                            )
                        continue
                    arr = np.atleast_2d(etype_arrays[etype])
                    for row in arr:
                        if n_comp == 3:
                            f.write(
                                f"{row[0]:.10e} {row[1]:.10e} {row[2]:.10e}\n"
                            )
                        else:
                            f.write(
                                " ".join(f"{float(v):.10e}" for v in row)
                                + "\n"
                            )

    return filepath


def export_static_result(
    mesh: FEMesh,
    result: object,
    filename: str = "static_result.vtk",
    include_stress_components: bool = True,
) -> str:
    """Export a ``StaticResult`` to VTK with displacement, von Mises, 應力分量。"""
    from post.field import (
        element_to_node_average,
        compute_nodal_von_mises_2d,
        compute_nodal_von_mises_3d,
        compute_principal_stresses_2d,
    )

    disp = np.asarray(result.displacements)  # type: ignore[union-attr]
    ndof = disp.shape[1]

    point_data: dict[str, np.ndarray] = {}
    if ndof == 2:
        disp3 = np.zeros((disp.shape[0], 3), dtype=np.float64)
        disp3[:, :2] = disp
        point_data["displacement"] = disp3
    else:
        point_data["displacement"] = disp
    point_data["displacement_magnitude"] = np.linalg.norm(disp, axis=1)

    stresses = result.element_stresses  # type: ignore[union-attr]
    if stresses:
        nodal_stress = element_to_node_average(mesh, stresses)
        n_comp = nodal_stress.shape[1]
        if n_comp == 3:
            vm = compute_nodal_von_mises_2d(nodal_stress)
            point_data["von_mises"] = vm
            if include_stress_components:
                point_data["sigma_x"] = nodal_stress[:, 0]
                point_data["sigma_y"] = nodal_stress[:, 1]
                point_data["tau_xy"] = nodal_stress[:, 2]
                s1, s2, _ = compute_principal_stresses_2d(nodal_stress)
                point_data["sigma_1"] = s1
                point_data["sigma_2"] = s2
        else:
            vm = compute_nodal_von_mises_3d(nodal_stress)
            point_data["von_mises"] = vm
            if include_stress_components:
                for i, name in enumerate(["sigma_x", "sigma_y", "sigma_z", "tau_xy", "tau_yz", "tau_xz"]):
                    point_data[name] = nodal_stress[:, i]

    cell_data: dict[str, dict[ElementType, np.ndarray]] = {}
    if stresses:
        cell_data["stress"] = stresses

    return write_vtk(mesh, filename, point_data=point_data, cell_data=cell_data)


def export_modal_result(
    mesh: FEMesh,
    modal_result: object,
    filename_prefix: str = "mode",
) -> list[str]:
    """Export each mode shape as a separate VTK file.

    Returns a list of saved file paths.
    """
    freq = np.asarray(modal_result.frequencies_hz)  # type: ignore[union-attr]
    shapes = np.asarray(modal_result.mode_shapes)    # type: ignore[union-attr]
    n_modes = shapes.shape[0]
    ndof_per_node = 2 if mesh.ndim == 2 else 3
    paths: list[str] = []

    for i in range(n_modes):
        disp = shapes[i].reshape(-1, ndof_per_node)
        if ndof_per_node == 2:
            disp3 = np.zeros((disp.shape[0], 3), dtype=np.float64)
            disp3[:, :2] = disp
        else:
            disp3 = disp

        point_data = {
            "mode_shape": disp3,
            "displacement_magnitude": np.linalg.norm(disp, axis=1),
        }
        fname = f"{filename_prefix}_{i + 1}_f{freq[i]:.2f}Hz.vtk"
        paths.append(write_vtk(mesh, fname, point_data=point_data))

    return paths


def export_thermal_result(
    mesh: FEMesh,
    thermal_result: object,
    filename: str = "thermal_result.vtk",
) -> str:
    """Export temperature field and heat flux to VTK."""
    temps = np.asarray(thermal_result.temperatures)  # type: ignore[union-attr]
    point_data: dict[str, np.ndarray] = {"temperature": temps}

    cell_data: dict[str, dict[ElementType, np.ndarray]] = {}
    heat_flux = thermal_result.heat_flux  # type: ignore[union-attr]
    if heat_flux:
        cell_data["heat_flux"] = heat_flux

    return write_vtk(mesh, filename, point_data=point_data, cell_data=cell_data)
