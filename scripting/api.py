"""
MechCalc 高階 Python API

提供簡潔的介面進行完整的 FEM 分析流程：
建模 → 設定 → 求解 → 後處理 → 輸出
"""

import sys
import os
import copy

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from geometry import generators
from geometry.mesh_quality import check_mesh_quality
from materials.elastic import IsotropicElastic
from materials.base import MaterialModel
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.assembly import assemble_stiffness, assemble_mass
from solver.structural.static import solve_static, StaticResult
from solver.structural.modal import solve_modal, ModalResult
from solver.thermal.steady_state import solve_thermal_steady, ThermalResult
from post import field as post_field
from post import contour as post_contour
from post import vtk_export
from post import report as post_report
import config


class Model:
    """
    MechCalc 分析模型

    用法::

        model = Model("My Analysis")
        model.create_rectangle_mesh(1.0, 0.5, 20, 10)
        model.set_material("steel", E=200e9, nu=0.3)
        model.fix_boundary("left")
        model.apply_force("right", [1000, 0])
        result = model.solve_static()
        model.plot_von_mises()
        model.export_vtk()
        model.generate_report()
    """

    def __init__(self, name: str = "MechCalc Model"):
        self.name = name
        self.mesh: FEMesh | None = None
        self.material: MaterialModel | None = None
        self.bc_set = BCSet()
        self.load_set = LoadSet()
        self.analysis_type: str = "plane_stress"
        self.thickness: float = 1.0
        self._static_result: StaticResult | None = None
        self._modal_result: ModalResult | None = None
        self._thermal_result: ThermalResult | None = None

    # ────────────────────────────
    #  Meshing
    # ────────────────────────────

    def create_rectangle_mesh(self, width: float, height: float,
                              nx: int, ny: int, element_type: str = "tri3") -> "Model":
        if element_type == "tri3":
            self.mesh = generators.rectangle_tri3((0, width), (0, height), nx, ny, self.thickness)
        else:
            self.mesh = generators.rectangle_quad4((0, width), (0, height), nx, ny, self.thickness)
        return self

    def create_box_mesh(self, lx: float, ly: float, lz: float,
                        nx: int, ny: int, nz: int) -> "Model":
        self.mesh = generators.box_tet4((0, lx), (0, ly), (0, lz), nx, ny, nz)
        self.analysis_type = "3d"
        return self

    def create_circle_mesh(self, radius: float, n_radial: int = 8,
                           n_circum: int = 24) -> "Model":
        self.mesh = generators.circle_tri3((0, 0), radius, n_radial, n_circum)
        return self

    def load_mesh(self, mesh: FEMesh) -> "Model":
        self.mesh = mesh
        return self

    def mesh_info(self) -> str:
        if self.mesh is None:
            return "No mesh loaded."
        lines = [f"Nodes: {self.mesh.n_nodes}"]
        for etype, conn in self.mesh.elements.items():
            lines.append(f"  {etype.name}: {len(conn)} elements")
        lines.append(f"Node sets: {list(self.mesh.node_sets.keys())}")
        bb = self.mesh.bounding_box()
        lines.append(f"Bounding box: {bb[0]} → {bb[1]}")
        return "\n".join(lines)

    def check_mesh_quality(self) -> dict:
        return check_mesh_quality(self.mesh)

    # ────────────────────────────
    #  Material
    # ────────────────────────────

    def set_material(self, name: str = "custom", E: float = 200e9,
                     nu: float = 0.3, density: float = 7850.0,
                     conductivity: float = 50.0) -> "Model":
        self.material = IsotropicElastic(name, E, nu, density, conductivity)
        return self

    def set_material_from_library(self, name: str) -> "Model":
        from materials.library import get_material
        self.material = get_material(name)
        return self

    # ────────────────────────────
    #  Boundary Conditions
    # ────────────────────────────

    def _get_nodes(self, name_or_ids):
        if isinstance(name_or_ids, str):
            if self.mesh is None:
                raise RuntimeError("Mesh not loaded.")
            return self.mesh.node_sets[name_or_ids]
        return np.asarray(name_or_ids, dtype=int)

    @property
    def _ndof_per_node(self) -> int:
        return 3 if self.analysis_type == "3d" else 2

    def fix_boundary(self, node_set_name: str) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_fixed(nids, self._ndof_per_node, name=f"fix_{node_set_name}")
        return self

    def pin_boundary(self, node_set_name: str) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_pinned(nids, self._ndof_per_node, name=f"pin_{node_set_name}")
        return self

    def roller_x(self, node_set_name: str) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_roller_x(nids, name=f"roller_x_{node_set_name}")
        return self

    def roller_y(self, node_set_name: str) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_roller_y(nids, name=f"roller_y_{node_set_name}")
        return self

    def prescribe_displacement(self, node_set_name: str, dof: int,
                               value: float) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_prescribed(nids, dof, value, name=f"prescribe_{node_set_name}")
        return self

    def add_spring_support(self, node_set_name: str, dof: int,
                           stiffness: float) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_spring(nids, dof, stiffness, name=f"spring_{node_set_name}")
        return self

    def set_temperature_bc(self, node_set_name: str, temperature: float) -> "Model":
        nids = self._get_nodes(node_set_name)
        self.bc_set.add_temperature(nids, temperature, name=f"temp_{node_set_name}")
        return self

    # ────────────────────────────
    #  Loads
    # ────────────────────────────

    def apply_force(self, node_set_name: str, force_vector) -> "Model":
        """Apply total force distributed equally among nodes in set."""
        nids = self._get_nodes(node_set_name)
        fv = np.asarray(force_vector, dtype=float)
        per_node = fv / len(nids)
        self.load_set.add_nodal_force(nids, per_node, name=f"force_{node_set_name}")
        return self

    def apply_nodal_force(self, node_ids, force_vector) -> "Model":
        nids = np.asarray(node_ids, dtype=int)
        fv = np.asarray(force_vector, dtype=float)
        self.load_set.add_nodal_force(nids, fv, name="nodal_force")
        return self

    def apply_gravity(self, g_vector=None) -> "Model":
        if g_vector is None:
            g_vector = [0, -9.80665] if self._ndof_per_node == 2 else [0, 0, -9.80665]
        if self.material is None:
            raise RuntimeError("Material not set.")
        self.load_set.add_gravity(self.material.density, np.asarray(g_vector),
                                  name="gravity")
        return self

    def apply_thermal_load(self, delta_T: float, alpha: float) -> "Model":
        self.load_set.add_thermal_load(delta_T, alpha, name="thermal")
        return self

    # ────────────────────────────
    #  Solvers
    # ────────────────────────────

    def _check_ready(self) -> None:
        if self.mesh is None:
            raise RuntimeError("Mesh not loaded.")
        if self.material is None:
            raise RuntimeError("Material not set.")

    def solve_static(self, analysis_type: str | None = None) -> StaticResult:
        self._check_ready()
        at = analysis_type or self.analysis_type
        self._static_result = solve_static(
            self.mesh, self.material, self.bc_set, self.load_set,
            analysis_type=at, thickness=self.thickness,
        )
        return self._static_result

    def solve_modal(self, n_modes: int = 6,
                    analysis_type: str | None = None) -> ModalResult:
        self._check_ready()
        at = analysis_type or self.analysis_type
        self._modal_result = solve_modal(
            self.mesh, self.material, self.bc_set,
            n_modes=n_modes, analysis_type=at, thickness=self.thickness,
        )
        return self._modal_result

    def solve_thermal(self, conductivity: float | None = None) -> ThermalResult:
        if self.mesh is None:
            raise RuntimeError("Mesh not loaded.")
        k = conductivity
        if k is None and self.material is not None:
            k = self.material.get_thermal_conductivity()
        if k is None:
            raise RuntimeError("No conductivity specified.")
        self._thermal_result = solve_thermal_steady(
            self.mesh, k, self.bc_set, thickness=self.thickness,
        )
        return self._thermal_result

    # ────────────────────────────
    #  Post-processing
    # ────────────────────────────

    def _auto_scale(self) -> float:
        bb_min, bb_max = self.mesh.bounding_box()
        diag = np.linalg.norm(bb_max - bb_min)
        max_d = self._static_result.max_displacement if self._static_result else 1.0
        if max_d < 1e-30:
            return 1.0
        return diag * 0.1 / max_d

    def _get_nodal_vm(self) -> np.ndarray:
        r = self._static_result
        nodal_stress = post_field.element_to_node_average(self.mesh, r.element_stresses)
        if nodal_stress.shape[1] == 3:
            return post_field.compute_nodal_von_mises_2d(nodal_stress)
        return post_field.compute_nodal_von_mises_3d(nodal_stress)

    def plot_von_mises(self, filename: str | None = None,
                       show_deformed: bool = True,
                       scale: float | None = None) -> str:
        if self._static_result is None:
            raise RuntimeError("Run solve_static() first.")
        vm = self._get_nodal_vm()
        sc = scale or self._auto_scale()
        deformed = self._static_result.displacements if show_deformed else None
        fname = filename or f"{self.name}_von_mises.png"
        return post_contour.plot_contour_2d(
            self.mesh, vm, title="Von Mises Stress",
            cbar_label="σ_vm (Pa)", filename=fname,
            deformed=deformed, scale_factor=sc,
        )

    def plot_displacement(self, filename: str | None = None,
                          component: str = "magnitude") -> str:
        if self._static_result is None:
            raise RuntimeError("Run solve_static() first.")
        d = self._static_result.displacements
        if component == "magnitude":
            vals = post_field.displacement_magnitude(d)
            label = "|u| (m)"
        elif component == "x":
            vals = d[:, 0]
            label = "u_x (m)"
        elif component == "y":
            vals = d[:, 1]
            label = "u_y (m)"
        else:
            vals = d[:, int(component)]
            label = f"u_{component} (m)"
        fname = filename or f"{self.name}_disp_{component}.png"
        sc = self._auto_scale()
        return post_contour.plot_contour_2d(
            self.mesh, vals, title=f"Displacement ({component})",
            cbar_label=label, filename=fname,
            deformed=d, scale_factor=sc,
        )

    def plot_stress_component(self, component: str = "xx",
                              filename: str | None = None) -> str:
        if self._static_result is None:
            raise RuntimeError("Run solve_static() first.")
        nodal_stress = post_field.element_to_node_average(
            self.mesh, self._static_result.element_stresses,
        )
        comp_map = {"xx": 0, "yy": 1, "xy": 2, "zz": 2, "yz": 3, "xz": 4}
        idx = comp_map.get(component, int(component))
        vals = nodal_stress[:, idx]
        fname = filename or f"{self.name}_stress_{component}.png"
        sc = self._auto_scale()
        return post_contour.plot_contour_2d(
            self.mesh, vals, title=f"Stress σ_{component}",
            cbar_label=f"σ_{component} (Pa)", filename=fname,
            deformed=self._static_result.displacements, scale_factor=sc,
        )

    def plot_deformed(self, scale: float | None = None,
                      filename: str | None = None) -> str:
        if self._static_result is None:
            raise RuntimeError("Run solve_static() first.")
        sc = scale or self._auto_scale()
        fname = filename or f"{self.name}_deformed.png"
        return post_contour.plot_deformed_shape(
            self.mesh, self._static_result.displacements,
            scale_factor=sc, filename=fname,
        )

    def plot_mode_shapes(self, modes: list[int] | None = None,
                         filename_prefix: str | None = None) -> list[str]:
        if self._modal_result is None:
            raise RuntimeError("Run solve_modal() first.")
        prefix = filename_prefix or f"{self.name}_mode"
        n = len(self._modal_result.frequencies_hz)
        indices = modes or list(range(n))
        paths = []
        for i in indices:
            if i >= n:
                continue
            shape_flat = self._modal_result.mode_shapes[i]
            ndpn = self._ndof_per_node
            mode_disp = shape_flat.reshape(-1, ndpn)
            fname = f"{prefix}_{i+1}_{self._modal_result.frequencies_hz[i]:.1f}Hz.png"
            mag = post_field.displacement_magnitude(mode_disp)
            p = post_contour.plot_contour_2d(
                self.mesh, mag,
                title=f"Mode {i+1} — {self._modal_result.frequencies_hz[i]:.2f} Hz",
                cbar_label="Normalized displacement",
                filename=fname, deformed=mode_disp, scale_factor=0.1,
            )
            paths.append(p)
        return paths

    def plot_temperature(self, filename: str | None = None) -> str:
        if self._thermal_result is None:
            raise RuntimeError("Run solve_thermal() first.")
        fname = filename or f"{self.name}_temperature.png"
        return post_contour.plot_contour_2d(
            self.mesh, self._thermal_result.temperatures,
            title="Temperature Distribution",
            cbar_label="T (°C / K)", filename=fname,
        )

    def plot_all_results(self, prefix: str = "result") -> list[str]:
        paths: list[str] = []
        if self._static_result is not None:
            paths.append(self.plot_von_mises(f"{prefix}_vm.png"))
            paths.append(self.plot_displacement(f"{prefix}_disp.png"))
            paths.append(self.plot_deformed(filename=f"{prefix}_deformed.png"))
        if self._modal_result is not None:
            paths.extend(self.plot_mode_shapes(filename_prefix=prefix))
        if self._thermal_result is not None:
            paths.append(self.plot_temperature(f"{prefix}_temp.png"))
        return paths

    # ────────────────────────────
    #  Export
    # ────────────────────────────

    def export_vtk(self, filename: str | None = None) -> str:
        fname = filename or f"{self.name}.vtk"
        if self._static_result is not None:
            return vtk_export.export_static_result(self.mesh, self._static_result, fname)
        if self._thermal_result is not None:
            return vtk_export.export_thermal_result(self.mesh, self._thermal_result, fname)
        raise RuntimeError("No results to export. Run a solver first.")

    def generate_report(self, filename: str | None = None) -> str:
        mesh_summary = post_report.format_mesh_summary(self.mesh) if self.mesh else {}
        mat_info = {"name": self.material.name} if self.material else {}
        bc_info = {"conditions": len(self.bc_set.conditions)}
        results_summary = {}
        if self._static_result is not None:
            results_summary = post_report.format_result_summary(
                self._static_result, "static",
            )
        elif self._modal_result is not None:
            results_summary = post_report.format_result_summary(
                self._modal_result, "modal",
            )
        elif self._thermal_result is not None:
            results_summary = post_report.format_result_summary(
                self._thermal_result, "thermal",
            )
        fname = filename or f"{self.name}_report.txt"
        return post_report.generate_analysis_report(
            title=self.name,
            mesh_info=mesh_summary,
            material_info=mat_info,
            bc_info=bc_info,
            results_summary=results_summary,
            filename=fname,
        )

    # ────────────────────────────
    #  Parametric study
    # ────────────────────────────

    def parametric_sweep(self, parameter: str, values: list,
                         output_quantity: str = "max_displacement") -> dict:
        """
        Run the same analysis varying one parameter.

        parameter: 'thickness', 'E', 'nu', 'force_magnitude'
        output_quantity: 'max_displacement', 'max_von_mises', 'safety_factor'
        """
        results_list = []
        original_thickness = self.thickness
        original_material = copy.deepcopy(self.material) if self.material else None

        for val in values:
            if parameter == "thickness":
                self.thickness = val
            elif parameter == "E":
                self.material = IsotropicElastic(
                    self.material.name, val, self.material.nu,
                    self.material.density, self.material.get_thermal_conductivity(),
                )
            elif parameter == "nu":
                self.material = IsotropicElastic(
                    self.material.name, self.material.E, val,
                    self.material.density, self.material.get_thermal_conductivity(),
                )

            res = solve_static(
                self.mesh, self.material, self.bc_set, self.load_set,
                analysis_type=self.analysis_type, thickness=self.thickness,
            )

            if output_quantity == "max_displacement":
                results_list.append(res.max_displacement)
            elif output_quantity == "max_von_mises":
                results_list.append(res.max_von_mises)
            elif output_quantity == "safety_factor":
                if hasattr(self.material, "yield_strength_pa"):
                    sf = self.material.yield_strength_pa / max(res.max_von_mises, 1e-30)
                else:
                    sf = float("inf")
                results_list.append(sf)
            else:
                results_list.append(res.max_displacement)

        self.thickness = original_thickness
        if original_material is not None:
            self.material = original_material

        return {"parameter": parameter, "values": values, "results": results_list}

    # ────────────────────────────
    #  Summary
    # ────────────────────────────

    def summary(self) -> str:
        lines = [
            f"Model: {self.name}",
            f"Analysis type: {self.analysis_type}",
            f"Thickness: {self.thickness}",
        ]
        if self.mesh:
            lines.append(f"Mesh: {self.mesh.n_nodes} nodes, {self.mesh.n_elements} elements")
        if self.material:
            lines.append(f"Material: {self.material.name}")
        lines.append(f"BCs: {len(self.bc_set.conditions)} conditions")
        lines.append(f"Loads: {len(self.load_set.nodal_forces)} nodal forces")

        if self._static_result:
            lines.append(f"Static result: max disp = {self._static_result.max_displacement:.6e} m")
            lines.append(f"               max σ_vm = {self._static_result.max_von_mises:.6e} Pa")
        if self._modal_result:
            lines.append(f"Modal result: {len(self._modal_result.frequencies_hz)} modes")
            lines.append(f"  f1 = {self._modal_result.frequencies_hz[0]:.2f} Hz")
        if self._thermal_result:
            lines.append(f"Thermal result: T range = "
                         f"{self._thermal_result.temperatures.min():.2f} ~ "
                         f"{self._thermal_result.temperatures.max():.2f}")
        return "\n".join(lines)
