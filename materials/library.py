from __future__ import annotations

from .elastic import IsotropicElastic, OrthotropicElastic
from .elastoplastic import VonMisesPlasticity
from .base import MaterialModel


def _build_library() -> dict[str, callable]:
    return {
        "Steel_AISI1020": lambda: VonMisesPlasticity(
            name="Steel_AISI1020",
            E=200e9,
            nu=0.29,
            yield_strength=295e6,
            hardening_modulus=1.0e9,
            density=7870.0,
            thermal_conductivity=51.9,
        ),
        "Steel_AISI4340": lambda: VonMisesPlasticity(
            name="Steel_AISI4340",
            E=205e9,
            nu=0.29,
            yield_strength=710e6,
            hardening_modulus=2.0e9,
            density=7850.0,
            thermal_conductivity=44.5,
        ),
        "Aluminum_6061T6": lambda: VonMisesPlasticity(
            name="Aluminum_6061T6",
            E=68.9e9,
            nu=0.33,
            yield_strength=276e6,
            hardening_modulus=0.6e9,
            density=2700.0,
            thermal_conductivity=167.0,
        ),
        "Aluminum_7075T6": lambda: VonMisesPlasticity(
            name="Aluminum_7075T6",
            E=71.7e9,
            nu=0.33,
            yield_strength=503e6,
            hardening_modulus=1.2e9,
            density=2810.0,
            thermal_conductivity=130.0,
        ),
        "Titanium_Ti6Al4V": lambda: VonMisesPlasticity(
            name="Titanium_Ti6Al4V",
            E=113.8e9,
            nu=0.342,
            yield_strength=880e6,
            hardening_modulus=1.5e9,
            density=4430.0,
            thermal_conductivity=6.7,
        ),
        "Stainless_304": lambda: VonMisesPlasticity(
            name="Stainless_304",
            E=193e9,
            nu=0.29,
            yield_strength=215e6,
            hardening_modulus=2.5e9,
            density=8000.0,
            thermal_conductivity=16.2,
        ),
        "Copper_C11000": lambda: VonMisesPlasticity(
            name="Copper_C11000",
            E=117e9,
            nu=0.33,
            yield_strength=69e6,
            hardening_modulus=0.4e9,
            density=8940.0,
            thermal_conductivity=388.0,
        ),
        "Cast_Iron_Gray": lambda: IsotropicElastic(
            name="Cast_Iron_Gray",
            E=100e9,
            nu=0.26,
            density=7200.0,
            thermal_conductivity=46.0,
        ),
        "CFRP_unidirectional": lambda: OrthotropicElastic(
            name="CFRP_unidirectional",
            E1=181e9,
            E2=10.3e9,
            E3=10.3e9,
            nu12=0.28,
            nu13=0.28,
            nu23=0.40,
            G12=7.17e9,
            G13=7.17e9,
            G23=3.78e9,
            density=1600.0,
            thermal_conductivity=5.0,
        ),
    }


_LIBRARY = _build_library()


def get_material(name: str) -> MaterialModel:
    """Retrieve a pre-defined material by name."""
    if name not in _LIBRARY:
        available = ", ".join(sorted(_LIBRARY.keys()))
        raise KeyError(f"Unknown material '{name}'. Available: {available}")
    return _LIBRARY[name]()


def list_materials() -> list[str]:
    """Return sorted list of available material names."""
    return sorted(_LIBRARY.keys())
