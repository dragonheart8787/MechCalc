from abc import ABC, abstractmethod
import numpy as np


class MaterialModel(ABC):
    """材料模型基底類別"""

    def __init__(self, name: str, density: float = 0.0) -> None:
        self.name = name
        self.density = density  # kg/m³

    @abstractmethod
    def get_D_matrix(self, analysis_type: str = "plane_stress") -> np.ndarray:
        """Return constitutive matrix D.
        analysis_type: 'plane_stress', 'plane_strain', '3d', 'axisymmetric'
        """
        ...

    @abstractmethod
    def get_thermal_conductivity(self) -> float | np.ndarray:
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', density={self.density})"
