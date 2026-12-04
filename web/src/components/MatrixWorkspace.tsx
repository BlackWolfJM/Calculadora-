import { useMemo, useState } from "react";
import type {
  CatalogOperation,
  SolutionResponse,
  SolveRequest,
} from "../engine/types";
import { MathTex } from "./MathTex";
import { StepTree } from "./StepTree";
import { IconCheck } from "./Icons";

export type MatrixGridData = string[][];

export function serializeMatrixGrid(grid: MatrixGridData): string {
  const rows = grid.map(
    (row) => `[${row.map((cell) => cell.trim() || "0").join(", ")}]`
  );
  return `[${rows.join(", ")}]`;
}

export function parseMatrixCanonical(text: string): MatrixGridData | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith("[[") || !trimmed.endsWith("]]")) {
    return null;
  }
  const inner = trimmed.slice(1, -1).trim();
  const rows: MatrixGridData = [];
  let depth = 0;
  let start = -1;

  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i];
    if (ch === "[") {
      if (depth === 0) start = i + 1;
      depth += 1;
    } else if (ch === "]") {
      depth -= 1;
      if (depth === 0 && start >= 0) {
        const rowBody = inner.slice(start, i);
        const cells = splitTopLevelCommas(rowBody).map((c) => c.trim());
        if (cells.length === 0) return null;
        rows.push(cells);
        start = -1;
      }
    }
  }

  if (rows.length === 0) return null;
  const cols = rows[0].length;
  if (rows.some((r) => r.length !== cols)) return null;
  if (rows.length > 6 || cols > 6) return null;
  return rows;
}

function splitTopLevelCommas(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let current = "";
  for (const ch of text) {
    if (ch === "(" || ch === "[") depth += 1;
    else if (ch === ")" || ch === "]") depth = Math.max(0, depth - 1);
    if (ch === "," && depth === 0) {
      parts.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  parts.push(current);
  return parts;
}

function resizeGrid(grid: MatrixGridData, rows: number, cols: number): MatrixGridData {
  const nextRows = Math.max(1, Math.min(6, rows));
  const nextCols = Math.max(1, Math.min(6, cols));
  return Array.from({ length: nextRows }, (_, r) =>
    Array.from({ length: nextCols }, (_, c) => grid[r]?.[c] ?? "0")
  );
}

function identityGrid(size: number): MatrixGridData {
  return Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => (r === c ? "1" : "0"))
  );
}

const DEFAULT_A: MatrixGridData = [
  ["2", "1"],
  ["1", "-1"],
];

const DEFAULT_B: MatrixGridData = [
  ["5"],
  ["1"],
];

const QUICK_ACTIONS: Array<{ op: string; label: string; title: string }> = [
  { op: "add", label: "A + B", title: "Sumar matrices A y B" },
  { op: "subtract", label: "A − B", title: "Restar B de A" },
  { op: "product", label: "A × B", title: "Multiplicar A por B" },
  { op: "transpose", label: "Transponer A", title: "Transpuesta de A" },
  { op: "determinant", label: "det(A)", title: "Determinante de A" },
  { op: "gauss", label: "Resolver AX = B", title: "Resolver sistema lineal AX = B por Gauss" },
];

interface MatrixWorkspaceProps {
  operations: CatalogOperation[];
  disabled: boolean;
  solving: boolean;
  response: SolutionResponse | null;
  onSolve: (request: SolveRequest, displayExpr: string, opId: string) => void;
  onCancel: () => void;
}

export function MatrixWorkspace({
  operations,
  disabled,
  solving,
  response,
  onSolve,
  onCancel,
}: MatrixWorkspaceProps) {
  const [gridA, setGridA] = useState<MatrixGridData>(DEFAULT_A);
  const [gridB, setGridB] = useState<MatrixGridData>(DEFAULT_B);
  const [activeGrid, setActiveGrid] = useState<"A" | "B">("A");
  const [operationId, setOperationId] = useState<string>("determinant");
  const [scalarArg, setScalarArg] = useState<string>("2");
  const [freeExpression, setFreeExpression] = useState<string>("2*A + 3*B");
  const [detMethod, setDetMethod] = useState<"auto" | "row" | "column" | "elimination">("auto");
  const [detIndex, setDetIndex] = useState<number>(1);
  const [useApprox, setUseApprox] = useState<boolean>(false);
  const [precision, setPrecision] = useState<number>(6);

  const selectedOp = useMemo(
    () => operations.find((op) => op.id === operationId) ?? operations[0],
    [operations, operationId]
  );

  const updateCell = (
    target: "A" | "B",
    r: number,
    c: number,
    value: string
  ) => {
    const setter = target === "A" ? setGridA : setGridB;
    setter((prev) =>
      prev.map((row, rIdx) =>
        rIdx === r ? row.map((cell, cIdx) => (cIdx === c ? value : cell)) : row
      )
    );
  };

  const runOperation = (opId: string) => {
    const op = operations.find((item) => item.id === opId) ?? selectedOp;
    if (!op) return;
    setOperationId(op.id);

    const aText = serializeMatrixGrid(gridA);
    const bText = serializeMatrixGrid(gridB);
    const activeText = activeGrid === "A" ? aText : bText;

    let expression: string;
    const parameters: Record<string, unknown> = { operation: op.id };

    if (op.input_kind === "binary") {
      expression = `[${aText}, ${bText}]`;
    } else if (op.input_kind === "argument") {
      expression = `[${activeText}, ${scalarArg.trim() || "2"}]`;
    } else if (op.input_kind === "expression") {
      expression = freeExpression.trim() || "2*A + 3*B";
      parameters.A = aText;
      parameters.B = bText;
    } else {
      expression = activeText;
    }

    if (op.id === "determinant") {
      parameters.method = detMethod;
      if (detMethod === "row" || detMethod === "column") {
        parameters.index = detIndex;
      }
    }

    if (useApprox) {
      parameters.precision = Math.max(2, Math.min(15, precision));
    }

    onSolve(
      { expression, module_id: "matrices", parameters },
      `${op.name}: ${expression}`,
      op.id
    );
  };

  const copyCanonicalTo = (target: "A" | "B", canonical: string) => {
    const parsed = parseMatrixCanonical(canonical);
    if (!parsed) return;
    if (target === "A") setGridA(parsed);
    else setGridB(parsed);
  };

  const renderGridEditor = (
    name: "A" | "B",
    grid: MatrixGridData,
    setter: (next: MatrixGridData) => void
  ) => (
    <div
      className={`matrix-box ${activeGrid === name ? "matrix-box-active" : ""}`}
      onClick={() => setActiveGrid(name)}
    >
      <div className="matrix-box-header">
        <strong>Matriz {name} ({grid.length}×{grid[0].length})</strong>
        <div className="matrix-dims">
          <label>
            Filas
            <input
              type="number"
              min={1}
              max={6}
              value={grid.length}
              onChange={(e) =>
                setter(resizeGrid(grid, Number(e.target.value) || 1, grid[0].length))
              }
            />
          </label>
          <label>
            Cols
            <input
              type="number"
              min={1}
              max={6}
              value={grid[0].length}
              onChange={(e) =>
                setter(resizeGrid(grid, grid.length, Number(e.target.value) || 1))
              }
            />
          </label>
        </div>
      </div>

      <div
        className="matrix-grid"
        style={{ gridTemplateColumns: `repeat(${grid[0].length}, minmax(52px, 1fr))` }}
      >
        {grid.map((row, rIdx) =>
          row.map((cell, cIdx) => (
            <input
              key={`${name}-${rIdx}-${cIdx}`}
              className="matrix-cell"
              aria-label={`Matriz ${name} fila ${rIdx + 1} columna ${cIdx + 1}`}
              value={cell}
              onChange={(e) => updateCell(name, rIdx, cIdx, e.target.value)}
              spellCheck={false}
            />
          ))
        )}
      </div>

      <div className="matrix-box-tools">
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => setter(identityGrid(grid.length))}
        >
          Identidad
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() =>
            setter(grid.map((row) => row.map(() => "0")))
          }
        >
          Ceros
        </button>
      </div>
    </div>
  );

  const primaryCanonical =
    response?.calculation?.primary_result?.value.canonical_text ?? "";
  const primaryCanCopy = Boolean(parseMatrixCanonical(primaryCanonical));

  return (
    <div className="main-panel">
      <section className="card">
        <div className="card-title-row">
          <h2>Álgebra de matrices (Editor A ↔ B · 26 operaciones)</h2>
          <div className="matrix-transfer-bar">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setGridB(gridA.map((r) => [...r]))}
            >
              A → B
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setGridA(gridB.map((r) => [...r]))}
            >
              B → A
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                const aCopy = gridA.map((r) => [...r]);
                setGridA(gridB.map((r) => [...r]));
                setGridB(aCopy);
              }}
            >
              A ↔ B
            </button>
          </div>
        </div>
        <p className="card-subtitle">
          Edita las cuadrículas A y B (admiten enteros, fracciones como 1/3, raíces o parámetros como a, k) y pulsa una acción rápida o cualquiera de las 26 operaciones.
        </p>

        <div className="matrix-pair">
          {renderGridEditor("A", gridA, setGridA)}
          {renderGridEditor("B", gridB, setGridB)}
        </div>

        <div className="matrix-quick-grid" role="group" aria-label="Acciones matriciales rápidas">
          {QUICK_ACTIONS.map((item) => (
            <button
              key={item.op}
              type="button"
              className="btn btn-quick"
              title={item.title}
              disabled={disabled || solving}
              onClick={() => runOperation(item.op)}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="controls-grid" style={{ marginTop: "1rem" }}>
          <div className="field">
            <label htmlFor="matrix-op-select">Todas las operaciones ({operations.length})</label>
            <select
              id="matrix-op-select"
              value={operationId}
              onChange={(e) => setOperationId(e.target.value)}
            >
              {operations.map((op) => (
                <option key={op.id} value={op.id}>
                  {op.name}
                </option>
              ))}
            </select>
          </div>

          {selectedOp?.input_kind === "single" && (
            <div className="field">
              <label htmlFor="matrix-active-select">Matriz objetivo</label>
              <select
                id="matrix-active-select"
                value={activeGrid}
                onChange={(e) => setActiveGrid(e.target.value as "A" | "B")}
              >
                <option value="A">Matriz A</option>
                <option value="B">Matriz B</option>
              </select>
            </div>
          )}

          {selectedOp?.input_kind === "argument" && (
            <div className="field">
              <label htmlFor="matrix-arg">
                {operationId === "power" ? "Exponente p (o oo)" : "Escalar c"}
              </label>
              <input
                id="matrix-arg"
                value={scalarArg}
                onChange={(e) => setScalarArg(e.target.value)}
              />
            </div>
          )}

          {selectedOp?.input_kind === "expression" && (
            <div className="field">
              <label htmlFor="matrix-free-expr">Expresión con A, B, X, Y</label>
              <input
                id="matrix-free-expr"
                className="expression-input"
                value={freeExpression}
                onChange={(e) => setFreeExpression(e.target.value)}
                placeholder="2*A + 3*B  ó  A*X = B"
              />
            </div>
          )}

          {operationId === "determinant" && (
            <>
              <div className="field">
                <label htmlFor="det-method">Método del determinante</label>
                <select
                  id="det-method"
                  value={detMethod}
                  onChange={(e) =>
                    setDetMethod(e.target.value as "auto" | "row" | "column" | "elimination")
                  }
                >
                  <option value="auto">Automático</option>
                  <option value="elimination">Eliminación gaussiana</option>
                  <option value="row">Cofactores por fila</option>
                  <option value="column">Cofactores por columna</option>
                </select>
              </div>
              {(detMethod === "row" || detMethod === "column") && (
                <div className="field">
                  <label htmlFor="det-index">Índice (1–{gridA.length})</label>
                  <input
                    id="det-index"
                    type="number"
                    min={1}
                    max={6}
                    value={detIndex}
                    onChange={(e) => setDetIndex(Number(e.target.value) || 1)}
                  />
                </div>
              )}
            </>
          )}

          <div className="field">
            <label>Formato numérico</label>
            <div className="precision-row">
              <label className="checkbox-inline">
                <input
                  type="checkbox"
                  checked={useApprox}
                  onChange={(e) => setUseApprox(e.target.checked)}
                />
                Aproximar
              </label>
              {useApprox && (
                <input
                  type="number"
                  min={2}
                  max={15}
                  value={precision}
                  aria-label="Cifras significativas"
                  onChange={(e) => setPrecision(Number(e.target.value) || 6)}
                  style={{ width: "74px" }}
                />
              )}
            </div>
          </div>
        </div>

        <div className="actions-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={disabled || solving}
            onClick={() => runOperation(operationId)}
          >
            {solving ? "Calculando…" : `Calcular: ${selectedOp?.name ?? "Operación"}`}
          </button>
          {solving && (
            <button type="button" className="btn btn-danger" onClick={onCancel}>
              Cancelar
            </button>
          )}
          <button
            type="button"
            className="btn"
            onClick={() => {
              setGridA(DEFAULT_A);
              setGridB(DEFAULT_B);
            }}
          >
            Ejemplo sistema 2×2
          </button>
        </div>
      </section>

      {response?.error && (
        <div className="error-box" role="alert">
          {response.error}
        </div>
      )}

      {response?.calculation?.primary_result && (
        <section className="card result-card" aria-label="Resultado matricial">
          <div className="card-title-row">
            <h2>{response.calculation.primary_result.label}</h2>
            <div className="actions-row" style={{ marginTop: 0 }}>
              {response.verification && (
                <span className="verification-badge">
                  <IconCheck size={13} /> {response.verification}
                </span>
              )}
              {primaryCanCopy && (
                <>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copyCanonicalTo("A", primaryCanonical)}
                  >
                    Copiar a A
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copyCanonicalTo("B", primaryCanonical)}
                  >
                    Copiar a B
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="result-math">
            <MathTex
              latex={response.calculation.primary_result.value.latex}
              displayMode
            />
          </div>

          {response.calculation.related_results.length > 0 && (
            <div className="related-grid">
              {response.calculation.related_results.map((item, idx) => {
                const canCopy = Boolean(parseMatrixCanonical(item.value.canonical_text));
                return (
                  <div key={`${item.label}-${idx}`} className="related-item">
                    <div className="related-header">
                      <span className="related-label">
                        <MathTex latex={item.label} />
                      </span>
                      {canCopy && (
                        <div className="related-copy-btns">
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => copyCanonicalTo("A", item.value.canonical_text)}
                          >
                            → A
                          </button>
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => copyCanonicalTo("B", item.value.canonical_text)}
                          >
                            → B
                          </button>
                        </div>
                      )}
                    </div>
                    <MathTex latex={item.value.latex} displayMode />
                  </div>
                );
              })}
            </div>
          )}

          {response.warnings.length > 0 && (
            <div className="warning-box">
              {response.warnings.map((w, idx) => (
                <div key={idx}>{w}</div>
              ))}
            </div>
          )}
        </section>
      )}

      {response?.procedure?.steps && response.procedure.steps.length > 0 && (
        <section className="card" aria-label="Procedimiento matricial paso a paso">
          <div className="card-title-row">
            <h2>Procedimiento paso a paso</h2>
          </div>
          <StepTree steps={response.procedure.steps} />
        </section>
      )}
    </div>
  );
}
