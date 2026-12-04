import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { GraphingWorkspace } from "./components/GraphingWorkspace";
import {
  HistoryDrawer,
  loadHistory,
  saveHistory,
  type HistoryRecord,
} from "./components/HistoryDrawer";
import { MathKeyboard } from "./components/MathKeyboard";
import { MathSpaceStage } from "./components/MathSpaceStage";
import { MathTex } from "./components/MathTex";
import { MatrixWorkspace } from "./components/MatrixWorkspace";
import { PlotlyChart } from "./components/PlotlyChart";
import { StepTree } from "./components/StepTree";
import { GRAPHING_MODULE_ID, INITIAL_MODULES } from "./data/modulesCatalog";
import { PyodideEngineClient } from "./engine/pyodideClient";
import type {
  CatalogModule,
  EngineStatus,
  PreviewResult,
  SolutionResponse,
  SolveRequest,
} from "./engine/types";

export function App() {
  const clientRef = useRef<PyodideEngineClient | null>(null);
  const exprInputRef = useRef<HTMLInputElement | null>(null);

  const [status, setStatus] = useState<EngineStatus>({
    state: "loading",
    message: "Iniciando motor matemático en el navegador…",
  });
  const [modules, setModules] = useState<CatalogModule[]>(INITIAL_MODULES);
  const [activeId, setActiveId] = useState<string>("derivatives");
  const [operationId, setOperationId] = useState<string>("diff");
  const [expression, setExpression] = useState<string>("x^3 + sin(2x)");
  const [variable, setVariable] = useState<string>("x");
  const [order, setOrder] = useState<number>(1);
  const [lowerLimit, setLowerLimit] = useState<string>("");
  const [upperLimit, setUpperLimit] = useState<string>("");
  const [multiVars, setMultiVars] = useState<string>("x, y");
  const [pointText, setPointText] = useState<string>("1, 2");
  const [directionText, setDirectionText] = useState<string>("1, 0");
  const [showKeyboard, setShowKeyboard] = useState<boolean>(false);
  const [showHistory, setShowHistory] = useState<boolean>(false);
  const [history, setHistory] = useState<HistoryRecord[]>(() => loadHistory());
  const [graphSeedExpr, setGraphSeedExpr] = useState<string | null>(null);

  const [preview, setPreview] = useState<PreviewResult | null>(null);
  const [response, setResponse] = useState<SolutionResponse | null>(null);
  const [solving, setSolving] = useState<boolean>(false);

  const activeModule = useMemo(
    () => modules.find((m) => m.id === activeId) ?? modules[0],
    [modules, activeId]
  );

  const activeOperation = useMemo(
    () =>
      activeModule?.operations.find((op) => op.id === operationId) ??
      activeModule?.operations[0],
    [activeModule, operationId]
  );

  useEffect(() => {
    const client = new PyodideEngineClient();
    clientRef.current = client;
    const unsub = client.onStatus(setStatus);

    client
      .getCatalog()
      .then((loaded) => {
        if (loaded.length > 0) {
          setModules(loaded);
        }
      })
      .catch((err: unknown) => {
        setStatus({
          state: "error",
          message:
            err instanceof Error
              ? err.message
              : "Error al iniciar el motor Pyodide.",
        });
      });

    return () => {
      unsub();
      client.dispose();
    };
  }, []);

  useEffect(() => {
    if (
      status.state !== "ready" ||
      activeId === "matrices" ||
      activeId === GRAPHING_MODULE_ID
    ) {
      return;
    }
    const trimmed = expression.trim();
    if (!trimmed) {
      setPreview(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      clientRef.current
        ?.previewLatex(trimmed, activeId)
        .then((res) => {
          if (!cancelled) {
            setPreview(res);
          }
        })
        .catch(() => {
          if (!cancelled) {
            setPreview(null);
          }
        });
    }, 220);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [expression, activeId, status.state]);

  const appendHistory = useCallback(
    (
      modId: string,
      modTitle: string,
      opId: string,
      displayExpr: string,
      parameters: Record<string, unknown>,
      res: SolutionResponse
    ) => {
      if (!res.calculation?.primary_result) return;
      const entry: HistoryRecord = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
        moduleId: modId,
        moduleTitle: modTitle,
        operationId: opId,
        expression: displayExpr,
        resultLatex: res.calculation.primary_result.value.latex,
        resultText: res.calculation.primary_result.value.canonical_text,
        parameters,
      };
      setHistory((prev) => {
        const next = [entry, ...prev].slice(0, 60);
        saveHistory(next);
        return next;
      });
    },
    []
  );

  const selectModule = (id: string) => {
    setActiveId(id);
    setResponse(null);
    if (id === GRAPHING_MODULE_ID) {
      return;
    }
    const mod = modules.find((m) => m.id === id);
    if (!mod) return;
    const firstOp = mod.operations[0];
    setOperationId(firstOp?.id ?? "");
    setExpression(firstOp?.example || mod.example || "");
    setLowerLimit("");
    setUpperLimit("");
  };

  const selectOperation = (opId: string) => {
    setOperationId(opId);
    const op = activeModule?.operations.find((item) => item.id === opId);
    if (op?.example) {
      setExpression(op.example);
    }
    setResponse(null);
  };

  const handleKeyboardKey = (token: string) => {
    const input = exprInputRef.current;
    if (token === "AC") {
      setExpression("");
      input?.focus();
      return;
    }
    const start = input?.selectionStart ?? expression.length;
    const end = input?.selectionEnd ?? expression.length;

    if (token === "DEL") {
      if (start !== end) {
        const next = expression.slice(0, start) + expression.slice(end);
        setExpression(next);
        requestAnimationFrame(() => input?.setSelectionRange(start, start));
      } else if (start > 0) {
        const next = expression.slice(0, start - 1) + expression.slice(start);
        setExpression(next);
        requestAnimationFrame(() =>
          input?.setSelectionRange(start - 1, start - 1)
        );
      }
      input?.focus();
      return;
    }

    const next = expression.slice(0, start) + token + expression.slice(end);
    const caret = token.endsWith("()") ? start + token.length - 1 : start + token.length;
    setExpression(next);
    requestAnimationFrame(() => {
      input?.focus();
      input?.setSelectionRange(caret, caret);
    });
  };

  const buildParameters = (): Record<string, unknown> => {
    if (activeId === "derivatives") {
      return { variable: variable.trim() || "x", order, include_graph: true };
    }
    if (activeId === "integrals") {
      const params: Record<string, unknown> = {
        variable: variable.trim() || "x",
        include_graph: true,
      };
      if (lowerLimit.trim() && upperLimit.trim()) {
        params.lower_limit = lowerLimit.trim();
        params.upper_limit = upperLimit.trim();
      }
      return params;
    }
    if (activeId === "equations") {
      return { variable: variable.trim() || "x" };
    }
    if (activeId === "multivariable") {
      const vars = multiVars
        .split(",")
        .map((v) => v.trim())
        .filter(Boolean);
      const pointVals = pointText
        .split(",")
        .map((v) => Number(v.trim()))
        .filter((v) => Number.isFinite(v));
      const point: Record<string, number> = {};
      vars.forEach((v, idx) => {
        point[v] = pointVals[idx] ?? 0;
      });
      const direction = directionText
        .split(",")
        .map((v) => Number(v.trim()))
        .filter((v) => Number.isFinite(v));

      if (operationId === "partial") {
        return {
          operation: "partial",
          variable: variable.trim() || vars[0] || "x",
          order,
        };
      }
      if (operationId === "multivariable_value") {
        return { operation: "multivariable_value", variables: vars, point };
      }
      if (operationId === "directional") {
        return {
          operation: "directional",
          variables: vars,
          point,
          direction:
            direction.length === vars.length ? direction : vars.map(() => 1),
        };
      }
      return { operation: operationId, variables: vars };
    }
    return { operation: operationId };
  };

  const executeSolve = async (
    request: SolveRequest,
    displayExpr: string,
    opId: string,
    title: string
  ) => {
    const client = clientRef.current;
    if (!client) return;
    setSolving(true);
    try {
      const res = await client.solve(request);
      setResponse(res);
      appendHistory(
        request.module_id,
        title,
        opId,
        displayExpr,
        request.parameters ?? {},
        res
      );
    } catch (err) {
      setResponse({
        response_id: "client-error",
        status: "failed",
        normalized_input: request.expression,
        calculation: null,
        procedure: null,
        verification: null,
        warnings: [],
        error:
          err instanceof Error
            ? err.message
            : "Ocurrió un error ejecutando el motor matemático.",
        structured_error: null,
        graph_data: [],
      });
    } finally {
      setSolving(false);
    }
  };

  const handleSolveForm = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!expression.trim()) return;
    const params = buildParameters();
    await executeSolve(
      {
        expression: expression.trim(),
        module_id: activeId,
        parameters: params,
        include_graph: Boolean(params.include_graph),
      },
      expression.trim(),
      operationId,
      activeModule?.title ?? activeId
    );
  };

  const handleCancel = () => {
    clientRef.current?.cancel();
    setSolving(false);
  };

  const openInGraphing = () => {
    const trimmed = expression.trim();
    if (!trimmed) return;
    const graphExpr = trimmed.includes("=") ? trimmed : `y = ${trimmed}`;
    setGraphSeedExpr(graphExpr);
    setActiveId(GRAPHING_MODULE_ID);
  };

  const handleHistorySelect = (record: HistoryRecord) => {
    setShowHistory(false);
    setActiveId(record.moduleId);
    setOperationId(record.operationId);
    if (record.moduleId !== "matrices") {
      setExpression(record.expression);
    }
    setResponse(null);
  };

  const coreModules = useMemo(
    () =>
      modules.filter((m) =>
        ["derivatives", "integrals", "equations", "multivariable"].includes(m.id)
      ),
    [modules]
  );

  const vectorialIds = useMemo(
    () => [
      "vectors",
      "analytic_geometry_3d",
      "coordinates",
      "quadrics",
      "vector_functions",
      "multivariable_analysis",
      "multiple_integrals",
      "vector_fields",
      "surface_integrals",
      "differential_forms",
      "vector_calculus",
    ],
    []
  );

  const vectorialModules = useMemo(
    () => modules.filter((m) => vectorialIds.includes(m.id)),
    [modules, vectorialIds]
  );

  const appliedModules = useMemo(
    () =>
      modules.filter(
        (m) =>
          ![
            "derivatives",
            "integrals",
            "equations",
            "multivariable",
            "matrices",
            ...vectorialIds,
          ].includes(m.id)
      ),
    [modules, vectorialIds]
  );

  const matrixModule = useMemo(
    () => modules.find((m) => m.id === "matrices"),
    [modules]
  );

  const showVariableControl =
    activeId === "derivatives" ||
    activeId === "integrals" ||
    activeId === "equations" ||
    (activeId === "multivariable" && operationId === "partial");

  const showOrderControl =
    activeId === "derivatives" ||
    (activeId === "multivariable" && operationId === "partial");

  const canSendToGraph =
    activeId === "derivatives" || activeId === "integrals" || activeId === "equations";

  const engineReady = status.state === "ready" || status.state === "busy";

  return (
    <div className="app-shell">
      <a href="#main-workspace" className="skip-link">
        Ir al área de cálculo
      </a>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true" translate="no">
            ∑
          </div>
          <div>
            <h1>Calculadora Súper Inteligente</h1>
            <p>
              {modules.length + 1} módulos simbólicos y vectoriales 3D en tu navegador
            </p>
          </div>
        </div>
        <div className="topbar-right">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setShowHistory(true)}
          >
            Historial ({history.length})
          </button>
          <div
            className="status-pill"
            data-state={status.state}
            role="status"
            aria-live="polite"
          >
            <span className="status-dot" aria-hidden="true" />
            <span>{status.message}</span>
          </div>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar" aria-label="Módulos matemáticos">
          <p className="sidebar-heading">Cálculo y Álgebra</p>
          <ul className="module-list">
            {coreModules.map((mod) => (
              <li key={mod.id}>
                <button
                  type="button"
                  className="module-btn"
                  aria-current={mod.id === activeId ? "page" : undefined}
                  onClick={() => selectModule(mod.id)}
                >
                  {mod.navigation}
                </button>
              </li>
            ))}
          </ul>

          <p className="sidebar-heading" style={{ marginTop: "0.75rem" }}>
            Matrices y Gráficas
          </p>
          <ul className="module-list">
            {matrixModule && (
              <li>
                <button
                  type="button"
                  className="module-btn"
                  aria-current={activeId === "matrices" ? "page" : undefined}
                  onClick={() => selectModule("matrices")}
                >
                  {matrixModule.navigation}
                </button>
              </li>
            )}
            <li>
              <button
                type="button"
                className="module-btn"
                aria-current={activeId === GRAPHING_MODULE_ID ? "page" : undefined}
                onClick={() => selectModule(GRAPHING_MODULE_ID)}
              >
                Graficadora 2D/3D
              </button>
            </li>
          </ul>

          <p className="sidebar-heading" style={{ marginTop: "0.75rem" }}>
            Cálculo Vectorial
          </p>
          <ul className="module-list">
            {vectorialModules.map((mod) => (
              <li key={mod.id}>
                <button
                  type="button"
                  className="module-btn"
                  aria-current={mod.id === activeId ? "page" : undefined}
                  onClick={() => selectModule(mod.id)}
                >
                  {mod.navigation}
                </button>
              </li>
            ))}
          </ul>

          <p className="sidebar-heading" style={{ marginTop: "0.75rem" }}>
            Módulos Aplicados
          </p>
          <ul className="module-list">
            {appliedModules.map((mod) => (
              <li key={mod.id}>
                <button
                  type="button"
                  className="module-btn"
                  aria-current={mod.id === activeId ? "page" : undefined}
                  onClick={() => selectModule(mod.id)}
                >
                  {mod.navigation}
                </button>
              </li>
            ))}
          </ul>
        </aside>

        <div id="main-workspace" className="main-column">
          <MathSpaceStage activeModuleId={activeId} />

          {activeId === GRAPHING_MODULE_ID ? (
            <GraphingWorkspace
              client={clientRef.current}
              engineReady={engineReady}
              initialExpression={graphSeedExpr}
              onInitialConsumed={() => setGraphSeedExpr(null)}
            />
          ) : activeId === "matrices" && matrixModule ? (
            <MatrixWorkspace
              operations={matrixModule.operations}
              disabled={status.state === "loading"}
              solving={solving}
              response={response}
              onSolve={(req, displayExpr, opId) =>
                void executeSolve(req, displayExpr, opId, matrixModule.title)
              }
              onCancel={handleCancel}
            />
          ) : (
            <main className="main-panel">
            <form className="card" onSubmit={handleSolveForm}>
              <div className="card-title-row">
                <h2>{activeModule?.title}</h2>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setShowKeyboard((prev) => !prev)}
                >
                  {showKeyboard ? "Ocultar teclado" : "Teclado matemático"}
                </button>
              </div>
              <p className="card-subtitle">
                {activeOperation?.instruction || activeModule?.description}
              </p>

              <div className="controls-grid">
                {activeModule && activeModule.operations.length > 1 && (
                  <div className="field">
                    <label htmlFor="operation-select">Operación</label>
                    <select
                      id="operation-select"
                      value={operationId}
                      onChange={(e) => selectOperation(e.target.value)}
                    >
                      {activeModule.operations.map((op) => (
                        <option key={op.id} value={op.id}>
                          {op.name}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {showVariableControl && (
                  <div className="field">
                    <label htmlFor="var-input">Variable</label>
                    <input
                      id="var-input"
                      value={variable}
                      onChange={(e) => setVariable(e.target.value)}
                      maxLength={4}
                    />
                  </div>
                )}

                {showOrderControl && (
                  <div className="field">
                    <label htmlFor="order-input">Orden (1–5)</label>
                    <input
                      id="order-input"
                      type="number"
                      min={1}
                      max={5}
                      value={order}
                      onChange={(e) =>
                        setOrder(Math.max(1, Math.min(5, Number(e.target.value) || 1)))
                      }
                    />
                  </div>
                )}

                {activeId === "integrals" && (
                  <>
                    <div className="field">
                      <label htmlFor="lower-limit">Límite inferior (opcional)</label>
                      <input
                        id="lower-limit"
                        value={lowerLimit}
                        onChange={(e) => setLowerLimit(e.target.value)}
                        placeholder="ej. 0"
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="upper-limit">Límite superior (opcional)</label>
                      <input
                        id="upper-limit"
                        value={upperLimit}
                        onChange={(e) => setUpperLimit(e.target.value)}
                        placeholder="ej. pi"
                      />
                    </div>
                  </>
                )}

                {activeId === "multivariable" && operationId !== "partial" && (
                  <div className="field">
                    <label htmlFor="multivars-input">
                      Variables (separadas por coma)
                    </label>
                    <input
                      id="multivars-input"
                      value={multiVars}
                      onChange={(e) => setMultiVars(e.target.value)}
                    />
                  </div>
                )}

                {activeId === "multivariable" &&
                  (operationId === "multivariable_value" ||
                    operationId === "directional") && (
                    <div className="field">
                      <label htmlFor="point-input">Punto (ej. 1, 2)</label>
                      <input
                        id="point-input"
                        value={pointText}
                        onChange={(e) => setPointText(e.target.value)}
                      />
                    </div>
                  )}

                {activeId === "multivariable" && operationId === "directional" && (
                  <div className="field">
                    <label htmlFor="dir-input">Vector dirección (ej. 1, 0)</label>
                    <input
                      id="dir-input"
                      value={directionText}
                      onChange={(e) => setDirectionText(e.target.value)}
                    />
                  </div>
                )}
              </div>

              <div className="field">
                <label htmlFor="expr-input">Expresión matemática</label>
                <input
                  ref={exprInputRef}
                  id="expr-input"
                  className="expression-input"
                  value={expression}
                  onChange={(e) => setExpression(e.target.value)}
                  placeholder={activeOperation?.example || "x^2 + 3x"}
                  autoComplete="off"
                  spellCheck={false}
                />
              </div>

              {showKeyboard && (
                <MathKeyboard onKey={handleKeyboardKey} disabled={solving} />
              )}

              <div className="preview-strip" aria-live="polite">
                {preview?.valid && preview.latex ? (
                  <MathTex latex={preview.latex} />
                ) : preview && !preview.valid && preview.error ? (
                  <span className="preview-error">{preview.error}</span>
                ) : (
                  <span className="preview-muted">
                    Previsualización matemática en vivo (KaTeX)
                  </span>
                )}
              </div>

              <div className="actions-row">
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={solving || status.state === "loading" || !expression.trim()}
                >
                  {solving ? "Calculando…" : "Resolver"}
                </button>
                {solving && (
                  <button
                    type="button"
                    className="btn btn-danger"
                    onClick={handleCancel}
                  >
                    Cancelar cálculo
                  </button>
                )}
                <button
                  type="button"
                  className="btn"
                  onClick={() =>
                    setExpression(
                      activeOperation?.example || activeModule?.example || ""
                    )
                  }
                >
                  Cargar ejemplo
                </button>
                {canSendToGraph && (
                  <button
                    type="button"
                    className="btn"
                    disabled={!expression.trim()}
                    onClick={openInGraphing}
                  >
                    Abrir en Graficadora
                  </button>
                )}
              </div>
            </form>

            {response?.error && (
              <div className="error-box" role="alert">
                {response.error}
              </div>
            )}

            {response?.calculation?.primary_result && (
              <section className="card result-card" aria-label="Resultado">
                <div className="card-title-row">
                  <h2>{response.calculation.primary_result.label}</h2>
                  {response.verification && (
                    <span className="verification-badge">
                      ✓ {response.verification}
                    </span>
                  )}
                </div>

                <div className="result-math">
                  <MathTex
                    latex={response.calculation.primary_result.value.latex}
                    displayMode
                  />
                </div>

                {response.calculation.related_results.length > 0 && (
                  <div className="related-grid">
                    {response.calculation.related_results.map((item, idx) => (
                      <div key={`${item.label}-${idx}`} className="related-item">
                        <div className="related-label">
                          <MathTex latex={item.label} />
                        </div>
                        <MathTex latex={item.value.latex} displayMode />
                      </div>
                    ))}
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

            {response?.graph_data && response.graph_data.length > 0 && (() => {
              const is3DPlot = response.graph_data.some((trace) =>
                ["scatter3d", "surface", "cone", "mesh3d", "isosurface"].includes(
                  String(trace.type ?? "")
                )
              );
              const isDerivativeOrIntegral =
                activeId === "derivatives" || activeId === "integrals";
              return (
                <section className="card" aria-label="Gráfica interactiva">
                  <div className="card-title-row">
                    <h2>
                      {isDerivativeOrIntegral
                        ? "Gráfica comparativa (Original vs. Resultado)"
                        : is3DPlot
                        ? "Visualización geométrica 3D"
                        : "Visualización geométrica 2D"}
                    </h2>
                  </div>
                  <PlotlyChart
                    traces={response.graph_data}
                    view={is3DPlot ? "3d" : "2d"}
                    xRange={isDerivativeOrIntegral ? [-10, 10] : undefined}
                    yRange={isDerivativeOrIntegral ? [-10, 10] : undefined}
                    height={is3DPlot ? 440 : 360}
                  />
                </section>
              );
            })()}

            {response?.procedure?.steps && response.procedure.steps.length > 0 && (
              <section className="card" aria-label="Procedimiento paso a paso">
                <div className="card-title-row">
                  <h2>Procedimiento paso a paso</h2>
                </div>
                <StepTree steps={response.procedure.steps} />
              </section>
            )}
          </main>
        )}
        </div>
      </div>

      {showHistory && (
        <HistoryDrawer
          records={history}
          onSelect={handleHistorySelect}
          onDelete={(id) => {
            setHistory((prev) => {
              const next = prev.filter((item) => item.id !== id);
              saveHistory(next);
              return next;
            });
          }}
          onClear={() => {
            setHistory([]);
            saveHistory([]);
          }}
          onClose={() => setShowHistory(false)}
        />
      )}
    </div>
  );
}
