"""Nombres, formatos de entrada y ejemplos de los módulos con listas."""

from dataclasses import dataclass

from src.domain.modules.differential_forms import CATALOG_OPS as DIFF_FORMS_OPS
from src.domain.modules.multiple_integrals import CATALOG_OPS as MULT_INT_OPS
from src.domain.modules.multivariable_analysis import CATALOG_OPS as MV_ANALYSIS_OPS
from src.domain.modules.quadrics import CATALOG_OPS as QUADRICS_OPS
from src.domain.modules.surface_integrals import CATALOG_OPS as SURFACE_OPS
from src.domain.modules.vector_fields import CATALOG_OPS as VECTOR_FIELDS_OPS
from src.domain.modules.vector_functions import CATALOG_OPS as VECTOR_FUNCS_OPS


@dataclass(frozen=True)
class Operation:
    name: str
    instruction: str
    example: str
    input_kind: str = "single"


def _ops_from_catalog(
    raw_ops: dict[str, tuple[str, str, str]],
) -> dict[str, Operation]:
    return {
        op_id: Operation(name, instruction, example)
        for op_id, (name, instruction, example) in raw_ops.items()
    }


@dataclass(frozen=True)
class Module:
    title: str
    navigation: str
    icon: str
    operations: dict[str, Operation]


_SQUARE = "[[1, 2], [3, 4]]"
_RECTANGULAR = "[[1, 2, 3], [2, 4, 6]]"
_PAIR = "[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]"
_SYSTEM = "[[[2, 1], [1, -1]], [[5], [1]]]"


MATRIX_OPERATIONS = {
    "determinant": Operation(
        "Determinante", "Introduce una matriz cuadrada A.", _SQUARE
    ),
    "inverse": Operation(
        "Inversa", "Introduce una matriz cuadrada invertible A.", "[[2, 1], [1, 1]]"
    ),
    "product": Operation(
        "Multiplicación A × B",
        "Introduce [A, B].",
        "[[[1, 2], [3, 4]], [[2], [1]]]",
        "binary",
    ),
    "add": Operation(
        "Suma A + B", "Introduce [A, B] con las mismas dimensiones.", _PAIR, "binary"
    ),
    "subtract": Operation(
        "Resta A − B", "Introduce [A, B] con las mismas dimensiones.", _PAIR, "binary"
    ),
    "transpose": Operation(
        "Transpuesta", "Intercambia las filas y columnas de A.", _RECTANGULAR
    ),
    "rank": Operation("Rango", "Cuenta los pivotes de A.", _RECTANGULAR),
    "scale": Operation(
        "Multiplicación por un escalar",
        "Introduce [A, factor].",
        "[[[1, 2], [3, 4]], 1/3]",
        "argument",
    ),
    "power": Operation(
        "Potencia Aᵖ",
        "Introduce [A, exponente]. Usa ∞ para un límite.",
        "[[[4, 0], [0, 9]], 1/2]",
        "argument",
    ),
    "echelon": Operation(
        "Forma escalonada", "Reduce A por filas con pasos.", _RECTANGULAR
    ),
    "rref": Operation(
        "Forma escalonada reducida", "Aplica Gauss–Jordan a A.", _RECTANGULAR
    ),
    "trace": Operation("Traza", "Suma la diagonal de una matriz cuadrada A.", _SQUARE),
    "adjugate": Operation(
        "Adjunta", "Calcula la transpuesta de cofactores de A.", _SQUARE
    ),
    "pseudoinverse": Operation(
        "Pseudoinversa", "Calcula la pseudoinversa de A.", _RECTANGULAR
    ),
    "lu": Operation("Factorización LU", "Factoriza A con pivoteo.", "[[0, 2], [3, 4]]"),
    "cholesky": Operation(
        "Factorización de Cholesky",
        "Introduce A definida positiva.",
        "[[4, 2], [2, 3]]",
    ),
    "gauss": Operation(
        "Sistema · Gauss", "Para AX = B, introduce [A, B].", _SYSTEM, "binary"
    ),
    "inverse_system": Operation(
        "Sistema · inversa", "Para AX = B, introduce [A, B].", _SYSTEM, "binary"
    ),
    "cramer": Operation(
        "Sistema · Cramer", "Para AX = B, introduce [A, B].", _SYSTEM, "binary"
    ),
    "compatibility": Operation(
        "Sistema · compatibilidad",
        "Introduce [A, B] para clasificar el sistema por sus rangos.",
        "[[[1, 1], [2, 2]], [[3], [6]]]",
        "binary",
    ),
    "eigen": Operation(
        "Valores y vectores propios",
        "Introduce una matriz cuadrada A.",
        "[[2, 1], [1, 2]]",
    ),
    "diagonalize": Operation(
        "Diagonalización", "Introduce una matriz diagonalizable A.", "[[2, 1], [1, 2]]"
    ),
    "jordan": Operation(
        "Forma de Jordan", "Introduce una matriz cuadrada A.", "[[2, 1], [0, 2]]"
    ),
    "exponential": Operation(
        "Exponencial matricial",
        "Calcula eᴬ para una matriz cuadrada.",
        "[[0, 1], [0, 0]]",
    ),
    "svd": Operation(
        "Valores singulares · SVD",
        "Introduce una matriz A rectangular o cuadrada.",
        "[[3, 0, 0], [0, 2, 0]]",
    ),
    "expression": Operation(
        "Expresión libre con A y B",
        "Usa A y B desde las "
        "cuadrículas, o escribe matrices literales. Ejemplo: 2A + 3B.",
        "2A + 3B",
        "expression",
    ),
}


MODULES = {
    "vectors": Module(
        "Vectores en R² y R³",
        "Vectores",
        "multivariable",
        {
            "add": Operation(
                "Suma u + v",
                "Introduce dos vectores de igual dimensión [u, v].",
                "[[1, 2, 3], [4, 5, 6]]",
            ),
            "subtract": Operation(
                "Resta u − v",
                "Introduce dos vectores de igual dimensión [u, v].",
                "[[4, 5, 6], [1, 2, 3]]",
            ),
            "scale": Operation(
                "Producto por escalar c·u",
                "Introduce [u, c] con vector en R² o R³ y escalar c.",
                "[[1, -2, 3], 4]",
            ),
            "norm": Operation(
                "Norma ||u||",
                "Introduce un vector u en R² o R³.",
                "[3, 4]",
            ),
            "unit": Operation(
                "Vector unitario û",
                "Introduce un vector no nulo u en R² o R³.",
                "[3, 4, 0]",
            ),
            "dot": Operation(
                "Producto punto u · v",
                "Introduce dos vectores de igual dimensión [u, v].",
                "[[1, 2, 3], [4, 5, 6]]",
            ),
            "cross": Operation(
                "Producto cruz u × v (R³)",
                "Introduce dos vectores en R³ como [u, v].",
                "[[1, 0, 0], [0, 1, 0]]",
            ),
            "triple_scalar": Operation(
                "Producto triple u · (v × w)",
                "Introduce tres vectores en R³ como [u, v, w].",
                "[[1, 0, 0], [0, 2, 0], [0, 0, 3]]",
            ),
            "angle": Operation(
                "Ángulo entre vectores",
                "Introduce dos vectores no nulos [u, v].",
                "[[1, 0], [1, 1]]",
            ),
            "projection": Operation(
                "Proyección de u sobre v",
                "Introduce [u, v] con v ≠ 0 para obtener proj_v(u) y u⊥.",
                "[[3, 4], [1, 0]]",
            ),
            "direction_cosines": Operation(
                "Cosenos directores",
                "Introduce un vector no nulo u en R² o R³.",
                "[1, 2, 2]",
            ),
        },
    ),
    "analytic_geometry_3d": Module(
        "Geometría analítica 3D",
        "Geom. 3D",
        "points",
        {
            "line_point_dir": Operation(
                "Recta (punto y dirección)",
                "Introduce [P, v] en R³ con v ≠ 0.",
                "[[1, 2, 3], [2, -1, 4]]",
            ),
            "line_two_points": Operation(
                "Recta por dos puntos",
                "Introduce dos puntos distintos [A, B] en R³.",
                "[[1, 0, 2], [3, 4, -2]]",
            ),
            "plane_point_normal": Operation(
                "Plano (punto y normal)",
                "Introduce [P, n] en R³ con n ≠ 0.",
                "[[1, 2, 3], [2, -1, 5]]",
            ),
            "plane_three_points": Operation(
                "Plano por tres puntos",
                "Introduce tres puntos no colineales [A, B, C] en R³.",
                "[[0, 0, 0], [1, 0, 0], [0, 1, 0]]",
            ),
            "planes_intersection": Operation(
                "Intersección de dos planos",
                "Introduce [[a1, b1, c1, d1], [a2, b2, c2, d2]] para ax+by+cz+d=0.",
                "[[1, 1, 1, -3], [1, -1, 0, 0]]",
            ),
            "dist_point_line": Operation(
                "Distancia punto–recta 3D",
                "Introduce [P, A, v] (punto P, punto A y director v de la recta).",
                "[[0, 0, 3], [0, 0, 0], [1, 0, 0]]",
            ),
            "dist_point_plane": Operation(
                "Distancia punto–plano",
                "Introduce [P, A, n] o [P, [a, b, c, d]].",
                "[[0, 0, 3], [0, 0, 0], [0, 0, 1]]",
            ),
            "dist_lines": Operation(
                "Distancia entre rectas 3D",
                "Introduce [A, u, B, v] (paralelas, secantes o alabeadas).",
                "[[0, 0, 0], [1, 0, 0], [0, 0, 2], [0, 1, 0]]",
            ),
            "angle_planes": Operation(
                "Ángulo entre planos",
                "Introduce las dos normales [n1, n2] en R³.",
                "[[1, 0, 0], [1, 1, 0]]",
            ),
            "angle_line_plane": Operation(
                "Ángulo recta–plano",
                "Introduce [v, n] (director de la recta y normal del plano).",
                "[[1, 0, 1], [0, 0, 1]]",
            ),
        },
    ),
    "coordinates": Module(
        "Coordenadas (Polar/Cil./Esf.)",
        "Coordenadas",
        "graph",
        {
            "cart_to_polar": Operation(
                "Cartesianas → Polares",
                "Introduce [x, y] para obtener (r, θ) con r ≥ 0, 0 ≤ θ < 2π.",
                "[1, sqrt(3)]",
            ),
            "polar_to_cart": Operation(
                "Polares → Cartesianas",
                "Introduce [r, θ] con r ≥ 0.",
                "[2, pi/3]",
            ),
            "cart_to_cylindrical": Operation(
                "Cartesianas → Cilíndricas",
                "Introduce [x, y, z] para obtener (r, θ, z).",
                "[-4, 4*sqrt(3), 6]",
            ),
            "cylindrical_to_cart": Operation(
                "Cilíndricas → Cartesianas",
                "Introduce [r, θ, z] con r ≥ 0.",
                "[8, 2*pi/3, 6]",
            ),
            "cart_to_spherical": Operation(
                "Cartesianas → Esféricas",
                "Introduce [x, y, z] para obtener (ρ, θ, φ) con φ desde +z.",
                "[0, 2*sqrt(3), 2]",
            ),
            "spherical_to_cart": Operation(
                "Esféricas → Cartesianas",
                "Introduce [ρ, θ, φ] con ρ ≥ 0, φ ∈ [0, π].",
                "[4, pi/2, pi/3]",
            ),
            "surface_to_cylindrical": Operation(
                "Superficie → Cilíndricas",
                "Introduce ecuación cartesiana con '=' (ej. x^2 + y^2 + 2*z = 18).",
                "x^2 + y^2 + 2*z = 18",
            ),
            "surface_to_spherical": Operation(
                "Superficie → Esféricas",
                "Introduce ecuación cartesiana con '=' (ej. x^2 + y^2 + z^2 = 25).",
                "x^2 + y^2 + z^2 = 25",
            ),
        },
    ),
    "quadrics": Module(
        "Cónicas y cuádricas 3D",
        "Cuádricas",
        "graph",
        _ops_from_catalog(QUADRICS_OPS),
    ),
    "vector_functions": Module(
        "Funciones vectoriales r(t)",
        "Curvas r(t)",
        "derivative",
        _ops_from_catalog(VECTOR_FUNCS_OPS),
    ),
    "multivariable_analysis": Module(
        "Análisis multivariable y optimización",
        "Anál. multiv.",
        "multivariable",
        _ops_from_catalog(MV_ANALYSIS_OPS),
    ),
    "multiple_integrals": Module(
        "Integrales múltiples y jacobianos",
        "Int. múltiples",
        "integral",
        _ops_from_catalog(MULT_INT_OPS),
    ),
    "vector_fields": Module(
        "Campos, línea y Teorema de Green",
        "Campos/Green",
        "multivariable",
        _ops_from_catalog(VECTOR_FIELDS_OPS),
    ),
    "surface_integrals": Module(
        "Superficies, flujo, Stokes y Gauss",
        "Superficies",
        "graph",
        _ops_from_catalog(SURFACE_OPS),
    ),
    "differential_forms": Module(
        "Formas diferenciales y Maxwell",
        "Formas/Maxwell",
        "equation",
        _ops_from_catalog(DIFF_FORMS_OPS),
    ),
    "definite_integrals": Module(
        "Integral definida",
        "Integral def.",
        "integral",
        {
            "definite": Operation(
                "Evaluar integral",
                "Introduce [f(x), límite inicial, límite final]. "
                "La función debe ser continua entre los límites.",
                "[x^2, 0, 2]",
            ),
        },
    ),
    "vector_calculus": Module(
        "Cálculo vectorial",
        "Vectorial",
        "multivariable",
        {
            "divergence": Operation(
                "Divergencia",
                "Introduce el campo [P, Q, R] con coordenadas x, y, z.",
                "[x^2, y^2, z^2]",
            ),
            "curl": Operation(
                "Rotacional",
                "Introduce el campo [P, Q, R] con coordenadas x, y, z.",
                "[-y, x, 0]",
            ),
        },
    ),
    "ode": Module(
        "Ecuaciones diferenciales",
        "Ec. diferenciales",
        "equation",
        {
            "linear": Operation(
                "EDO lineal de primer orden",
                "Para y′ + a(x)y = b(x), introduce [a(x), b(x)] "
                "con coeficientes continuos para todo x real.",
                "[2, x]",
            ),
        },
    ),
    "matrices": Module(
        "Álgebra de matrices",
        "Matrices",
        "table",
        MATRIX_OPERATIONS,
    ),
    "geometry": Module(
        "Geometría plana",
        "Geom. plana",
        "points",
        {
            "circle_area": Operation(
                "Área del círculo", "Introduce el radio en la forma [r].", "[3]"
            ),
            "triangle_area": Operation(
                "Área del triángulo", "Introduce los tres lados [a, b, c].", "[3, 4, 5]"
            ),
        },
    ),
    "analytic_geometry": Module(
        "Geometría analítica",
        "Geom. analítica",
        "graph",
        {
            "distance": Operation(
                "Distancia entre dos puntos",
                "Introduce los puntos del plano como [[x₁, y₁], [x₂, y₂]].",
                "[[0, 0], [3, 4]]",
            ),
            "midpoint": Operation(
                "Punto medio",
                "Introduce los puntos del plano como [[x₁, y₁], [x₂, y₂]].",
                "[[1, 2], [5, 8]]",
            ),
            "line": Operation(
                "Recta por dos puntos",
                "Introduce dos puntos distintos como [[x₁, y₁], [x₂, y₂]].",
                "[[2, 1], [2, 5]]",
            ),
        },
    ),
    "discrete": Module(
        "Matemáticas discretas",
        "Mat. discretas",
        "calculator",
        {
            "combinations": Operation(
                "Combinaciones sin repetición",
                "Introduce [n, k] para elegir k elementos entre n.",
                "[10, 3]",
            ),
            "permutations": Operation(
                "Variaciones sin repetición",
                "Introduce [n, k] para seleccionar y ordenar k elementos entre n.",
                "[10, 3]",
            ),
            "gcd": Operation(
                "Máximo común divisor",
                "Introduce dos enteros [a, b].",
                "[84, 30]",
            ),
        },
    ),
}
