import math

from src.domain.errors import StructuredMathError
from src.domain.expressions.ast_nodes import (
    Add,
    Constant,
    Divide,
    Equals,
    ExpressionNode,
    FunctionCall,
    ListLiteral,
    Multiply,
    Negate,
    NumberLiteral,
    Power,
    Subtract,
    Symbol,
)


class ASTSecurityValidator:
    """
    Validador de seguridad para prevenir ataques de denegación de servicio (DoS)
    a través de expresiones matemáticas maliciosas.
    """

    def __init__(
        self,
        max_depth: int = 15,
        max_nodes: int = 50,
        max_exponent: float = 100.0,
        max_structured_nodes: int = 240,
        max_structured_depth: int = 18,
        max_list_depth: int = 5,
        max_list_items: int = 20,
    ):
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.max_exponent = max_exponent
        self.max_structured_nodes = max_structured_nodes
        self.max_structured_depth = max_structured_depth
        self.max_list_depth = max_list_depth
        self.max_list_items = max_list_items

    def validate(self, ast: ExpressionNode, *, structured: bool = False) -> None:
        """
        Recorre el AST y lanza StructuredMathError si excede los límites.
        En modo estructurado aplica cotas agregadas más validación estricta
        por cada expresión escalar hoja dentro de las listas.
        """
        if structured and isinstance(ast, ListLiteral):
            self._validate_structured(ast, list_depth=1, total_nodes=[0])
            return
        self._check_node(ast, current_depth=1, node_count=[0])

    def _validate_structured(
        self, node: ListLiteral, list_depth: int, total_nodes: list[int]
    ) -> None:
        total_nodes[0] += 1
        if list_depth > self.max_list_depth:
            self._raise_error(
                node,
                code="ERR_SECURITY_DEPTH",
                message="Demasiados niveles de listas anidadas.",
                suggestion=(
                    f"Reduce la anidación de listas (máximo {self.max_list_depth})."
                ),
            )
        if len(node.items) > self.max_list_items:
            self._raise_error(
                node,
                code="ERR_SECURITY_NODES",
                message="La lista supera el número máximo de elementos permitidos.",
                suggestion=(
                    f"Usa como máximo {self.max_list_items} elementos por lista."
                ),
            )
        if total_nodes[0] > self.max_structured_nodes:
            self._raise_error(
                node,
                code="ERR_SECURITY_NODES",
                message="La expresión estructurada es demasiado compleja.",
                suggestion=(
                    f"Simplifica tu entrada (máximo {self.max_structured_nodes} nodos)."
                ),
            )
        for item in node.items:
            if isinstance(item, ListLiteral):
                self._validate_structured(item, list_depth + 1, total_nodes)
            else:
                remaining_nodes = self.max_structured_nodes - total_nodes[0]
                remaining_depth = self.max_structured_depth - list_depth
                if remaining_nodes <= 0:
                    self._raise_error(
                        item,
                        code="ERR_SECURITY_NODES",
                        message="La expresión estructurada es demasiado compleja.",
                        suggestion=(
                            "Simplifica tu entrada (máximo "
                            f"{self.max_structured_nodes} nodos)."
                        ),
                    )
                if remaining_depth <= 0:
                    self._raise_error(
                        item,
                        code="ERR_SECURITY_DEPTH",
                        message="La expresión estructurada tiene demasiada anidación.",
                        suggestion=(
                            "Reduce la profundidad total (máximo "
                            f"{self.max_structured_depth} niveles)."
                        ),
                    )
                item_nodes = [0]
                self._check_node(
                    item,
                    current_depth=1,
                    node_count=item_nodes,
                    node_limit=min(self.max_nodes, remaining_nodes),
                    depth_limit=min(self.max_depth, remaining_depth),
                )
                total_nodes[0] += item_nodes[0]

    def _raise_error(
        self, node: ExpressionNode, code: str, message: str, suggestion: str
    ) -> None:
        line = 1
        column = 1
        end_line = 1
        end_column = 1
        fragment = ""

        if hasattr(node, "span") and node.span:
            line = getattr(node.span, "line", 1)
            column = getattr(node.span, "column", 1)
            end_line = getattr(node.span, "end_line", line)
            end_column = getattr(node.span, "end_column", column + 1)

        raise StructuredMathError(
            code=code,
            message=message,
            line=line,
            column=column,
            end_line=end_line,
            end_column=end_column,
            fragment=fragment,
            suggestion=suggestion,
        )

    def _check_node(
        self,
        node: ExpressionNode,
        current_depth: int,
        node_count: list[int],
        *,
        node_limit: int | None = None,
        depth_limit: int | None = None,
    ) -> None:
        eff_nodes = self.max_nodes if node_limit is None else node_limit
        eff_depth = self.max_depth if depth_limit is None else depth_limit
        node_count[0] += 1

        if node_count[0] > eff_nodes:
            self._raise_error(
                node,
                code="ERR_SECURITY_NODES",
                message="La expresión matemática es demasiado compleja.",
                suggestion=(
                    f"Simplifica tu expresión. Se superó el límite de "
                    f"{eff_nodes} operaciones matemáticas."
                ),
            )

        if current_depth > eff_depth:
            self._raise_error(
                node,
                code="ERR_SECURITY_DEPTH",
                message=(
                    "La expresión matemática tiene demasiados niveles de anidación."
                ),
                suggestion=(
                    f"Evita usar demasiados paréntesis o funciones anidadas "
                    f"(máximo {eff_depth} niveles)."
                ),
            )

        if isinstance(node, NumberLiteral):
            if abs(float(node.value)) > 1e30:
                self._raise_error(
                    node,
                    code="ERR_SECURITY_EXPONENT",
                    message="El número literal es demasiado grande.",
                    suggestion="Usa números con magnitud razonable (≤ 10^30).",
                )
            return

        elif isinstance(node, Symbol) or isinstance(node, Constant):
            return

        elif isinstance(node, (Add, Subtract, Multiply, Divide, Equals)):
            self._check_node(
                node.left,
                current_depth + 1,
                node_count,
                node_limit=node_limit,
                depth_limit=depth_limit,
            )
            self._check_node(
                node.right,
                current_depth + 1,
                node_count,
                node_limit=node_limit,
                depth_limit=depth_limit,
            )

        elif isinstance(node, Negate):
            self._check_node(
                node.operand,
                current_depth + 1,
                node_count,
                node_limit=node_limit,
                depth_limit=depth_limit,
            )

        elif isinstance(node, ListLiteral):
            for item in node.items:
                self._check_node(
                    item,
                    current_depth + 1,
                    node_count,
                    node_limit=node_limit,
                    depth_limit=depth_limit,
                )

        elif isinstance(node, FunctionCall):
            if len(node.arguments) != 1:
                self._raise_error(
                    node,
                    "ERR_FUNCTION_ARITY",
                    f"{node.name} requiere exactamente un argumento.",
                    "Escribe una expresión dentro de los paréntesis.",
                )
            for arg in node.arguments:
                self._check_node(
                    arg,
                    current_depth + 1,
                    node_count,
                    node_limit=node_limit,
                    depth_limit=depth_limit,
                )

        elif isinstance(node, Power):
            val = self._bounded_constant_value(node.exponent)
            if val is not None and (
                not math.isfinite(val) or abs(val) > self.max_exponent
            ):
                self._raise_error(
                    node.exponent,
                    code="ERR_SECURITY_EXPONENT",
                    message=f"El exponente {val} es demasiado grande.",
                    suggestion=(
                        f"Por motivos de rendimiento, los exponentes están "
                        f"limitados a ±{self.max_exponent}."
                    ),
                )
            self._check_exponent_subtrees(node.exponent)
            bits = self._estimate_log2_magnitude(node)
            if bits is not None and bits > 1200.0:
                self._raise_error(
                    node,
                    code="ERR_SECURITY_EXPONENT",
                    message=(
                        "Las potencias anidadas generan un número demasiado grande."
                    ),
                    suggestion=(
                        "Reduce la magnitud de la base o del exponente."
                    ),
                )
            if (
                val is not None
                and isinstance(node.base, Power)
                and self._bounded_constant_value(node.base.exponent) is not None
            ):
                inner_exp = self._bounded_constant_value(node.base.exponent)
                if inner_exp is not None and abs(val * inner_exp) > 24:
                    self._raise_error(
                        node,
                        code="ERR_SECURITY_EXPONENT",
                        message=(
                            "Las potencias anidadas generan un grado demasiado alto."
                        ),
                        suggestion=(
                            "Reduce los exponentes anidados para evitar "
                            "expansiones excesivas."
                        ),
                    )
            if (
                val is not None
                and abs(val) > 12
                and isinstance(node.base, (Add, Subtract))
            ):
                self._raise_error(
                    node,
                    code="ERR_SECURITY_EXPONENT",
                    message=(
                        f"El exponente {val} sobre una suma genera un grado "
                        "que excede el límite seguro."
                    ),
                    suggestion=(
                        "Reduce el exponente sobre sumas o binomios a 12 o menos."
                    ),
                )

            self._check_node(
                node.base,
                current_depth + 1,
                node_count,
                node_limit=node_limit,
                depth_limit=depth_limit,
            )
            self._check_node(
                node.exponent,
                current_depth + 1,
                node_count,
                node_limit=node_limit,
                depth_limit=depth_limit,
            )
        else:
            self._raise_error(
                node,
                "ERR_UNSUPPORTED_NODE",
                "Nodo no admitido.",
                "Utiliza la sintaxis matemática documentada.",
            )

    def _check_exponent_subtrees(self, node: ExpressionNode) -> None:
        """Valida subárboles constantes dentro de exponentes mixtos con símbolos."""
        val = self._bounded_constant_value(node)
        if val is not None:
            if not math.isfinite(val) or abs(val) > self.max_exponent:
                self._raise_error(
                    node,
                    code="ERR_SECURITY_EXPONENT",
                    message=f"Subexpresión de exponente ({val}) demasiado grande.",
                    suggestion=(
                        f"Limita las constantes en exponentes a ±{self.max_exponent}."
                    ),
                )
            return
        if isinstance(node, (Add, Subtract, Multiply, Divide)):
            self._check_exponent_subtrees(node.left)
            self._check_exponent_subtrees(node.right)
        elif isinstance(node, Negate):
            self._check_exponent_subtrees(node.operand)
        elif isinstance(node, Power):
            self._check_exponent_subtrees(node.base)
            self._check_exponent_subtrees(node.exponent)

    def _estimate_log2_magnitude(self, node: ExpressionNode) -> float | None:
        """Estima cota superior de log2(|valor|) para detectar potencias enormes."""
        if isinstance(node, NumberLiteral):
            mag = abs(float(node.value))
            return 0.0 if mag <= 1.0 else math.log2(mag)
        if isinstance(node, Negate):
            return self._estimate_log2_magnitude(node.operand)
        if isinstance(node, Power):
            base_bits = self._estimate_log2_magnitude(node.base)
            exp_val = self._bounded_constant_value(node.exponent)
            if base_bits is not None and exp_val is not None:
                if not math.isfinite(exp_val):
                    return float("inf")
                if base_bits == 0.0:
                    return 0.0
                return abs(exp_val) * base_bits
        return None

    def _bounded_constant_value(self, node: ExpressionNode) -> float | None:
        if isinstance(node, FunctionCall):
            if node.name == "abs" and len(node.arguments) == 1:
                value = self._bounded_constant_value(node.arguments[0])
                return abs(value) if value is not None else None
            if node.arguments and all(
                self._bounded_constant_value(a) is not None for a in node.arguments
            ):
                self._raise_error(
                    node,
                    "ERR_SECURITY_EXPONENT",
                    "Simplifica el exponente numérico antes de calcular.",
                    "Introduce su valor numérico explícito.",
                )
            return None
        if isinstance(node, NumberLiteral):
            return float(node.value)
        elif isinstance(node, Negate):
            val = self._bounded_constant_value(node.operand)
            return -val if val is not None else None
        elif isinstance(node, Add):
            left = self._bounded_constant_value(node.left)
            right = self._bounded_constant_value(node.right)
            if left is not None and right is not None:
                return left + right
            return None
        elif isinstance(node, Subtract):
            left = self._bounded_constant_value(node.left)
            right = self._bounded_constant_value(node.right)
            if left is not None and right is not None:
                return left - right
            return None
        elif isinstance(node, Multiply):
            left = self._bounded_constant_value(node.left)
            right = self._bounded_constant_value(node.right)
            if left is not None and right is not None:
                return left * right
            return None
        elif isinstance(node, Divide):
            left = self._bounded_constant_value(node.left)
            right = self._bounded_constant_value(node.right)
            if left is not None and right is not None:
                if right == 0:
                    self._raise_error(
                        node,
                        code="ERR_DIVISION_BY_ZERO",
                        message="División por cero detectada.",
                        suggestion=(
                            "Verifica la expresión, no se puede dividir por cero."
                        ),
                    )
                return left / right
            return None
        elif isinstance(node, Power):
            base = self._bounded_constant_value(node.base)
            exp = self._bounded_constant_value(node.exponent)
            if base is not None and exp is not None:
                if not (
                    isinstance(base, (int, float))
                    and isinstance(exp, (int, float))
                    and math.isfinite(base)
                    and math.isfinite(exp)
                ):
                    return float("inf")
                if base == 1 or exp == 0:
                    return 1.0
                if base == -1 and float(exp).is_integer():
                    return -1.0 if int(exp) % 2 else 1.0
                if abs(base) > 100 or abs(exp) > 10:
                    return float("inf")
                if base < 0 and not float(exp).is_integer():
                    return float("inf")
                try:
                    res = base**exp
                    if isinstance(res, complex) or not math.isfinite(float(res)):
                        return float("inf")
                    return float(res)
                except Exception:
                    return float("inf")
            return None

        return None
