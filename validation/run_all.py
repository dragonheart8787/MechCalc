"""
執行所有驗證測試
"""
try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False
    def tqdm(iterable, *args, **kwargs):
        return iterable

from validation.patch_test import run_all_patch_tests
from validation.cantilever_beam import cantilever_end_load, cantilever_convergence_study
from validation.plate_with_hole import plate_with_hole_analysis, plate_with_hole_kirsch
from validation.convergence import thermal_convergence_study
from validation.large_deformation import large_deflection_cantilever, large_deformation_convergence
from validation.nonlinear_validation import run_nonlinear_validation
from validation.contact_test import run_contact_tests
from validation.parallel_benchmark import run_parallel_benchmarks


def run_full_validation() -> None:
    """Run complete validation suite."""
    print("\n" + "=" * 60)
    print("  MechCalc FEM 驗證測試套件")
    print("=" * 60)

    phases = [
        ("Phase 1: 線性分析驗證", [
            run_all_patch_tests,
            cantilever_end_load,
            cantilever_convergence_study,
            plate_with_hole_analysis,
            plate_with_hole_kirsch,
            thermal_convergence_study,
        ]),
        ("Phase 2: 非線性分析驗證", [
            large_deflection_cantilever,
            large_deformation_convergence,
            run_nonlinear_validation,
        ]),
        ("Phase 3: 接觸分析驗證", [run_contact_tests]),
        ("Phase 4: 並行計算效能", [run_parallel_benchmarks]),
    ]
    for phase_name, tests in phases:
        print("\n\n" + "#" * 60)
        print(f"  {phase_name}")
        print("#" * 60)
        it = tqdm(tests, desc=phase_name, leave=False) if _HAS_TQDM else tests
        for fn in it:
            fn()
    print("\n" + "=" * 60)
    print("  全部驗證完成")
    print("=" * 60)


if __name__ == "__main__":
    run_full_validation()
