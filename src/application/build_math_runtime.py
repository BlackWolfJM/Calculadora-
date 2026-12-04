from src.application.solve_expression import SolveExpressionUseCase
from src.domain.modules.analytic_geometry_3d import AnalyticGeometry3DModule
from src.domain.modules.coordinates import CoordinatesModule
from src.domain.modules.derivatives.module import DerivativesModule
from src.domain.modules.derivatives.steps import DerivativeStepGenerator
from src.domain.modules.differential_forms import DifferentialFormsModule
from src.domain.modules.equations.module import EquationsModule
from src.domain.modules.integrals.module import IntegralsModule
from src.domain.modules.matrices import MatrixModule
from src.domain.modules.multiple_integrals import MultipleIntegralsModule
from src.domain.modules.multivariable.module import MultivariableModule
from src.domain.modules.multivariable_analysis import MultivariableAnalysisModule
from src.domain.modules.quadrics import QuadricsModule
from src.domain.modules.structured import OPERATIONS, StructuredModule
from src.domain.modules.surface_integrals import SurfaceIntegralsModule
from src.domain.modules.vector_fields import VectorFieldsModule
from src.domain.modules.vector_functions import VectorFunctionsModule
from src.domain.modules.vectors import VectorsModule
from src.domain.registry import ModuleRegistry
from src.domain.verification import MathVerifier
from src.infrastructure.parsing.parser import MathParser
from src.infrastructure.sympy_adapter import SympyAdapter


def build_math_runtime() -> SolveExpressionUseCase:
    """
    Construye de manera aislada el motor matemático completo.
    Diseñado para ser invocado dentro de procesos hijos de multiprocessing
    sin depender de interfaces de usuario (PySide6) ni base de datos local (SQLite).
    """
    parser = MathParser()
    adapter = SympyAdapter()
    step_generator = DerivativeStepGenerator(adapter)

    registry = ModuleRegistry()
    registry.register(DerivativesModule(adapter))
    registry.register(IntegralsModule(adapter))
    registry.register(EquationsModule(adapter))
    registry.register(MultivariableModule(adapter, step_generator))
    registry.register(MatrixModule())
    registry.register(VectorsModule(adapter))
    registry.register(AnalyticGeometry3DModule(adapter))
    registry.register(CoordinatesModule(adapter))
    registry.register(QuadricsModule(adapter))
    registry.register(VectorFunctionsModule(adapter))
    registry.register(MultivariableAnalysisModule(adapter))
    registry.register(MultipleIntegralsModule(adapter))
    registry.register(VectorFieldsModule(adapter))
    registry.register(SurfaceIntegralsModule(adapter))
    registry.register(DifferentialFormsModule(adapter))
    for module_id in OPERATIONS:
        registry.register(StructuredModule(module_id, adapter))

    verifier = MathVerifier(adapter)

    return SolveExpressionUseCase(parser, registry, verifier)
