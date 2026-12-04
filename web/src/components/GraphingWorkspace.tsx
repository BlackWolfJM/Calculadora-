import { useEffect, useMemo, useRef, useState } from "react";
import type {
  GraphResult,
  MathEngineClient,
  TableResult,
} from "../engine/types";
import { PlotlyChart } from "./PlotlyChart";
import { IconClose, IconPause, IconPlay } from "./Icons";

const PALETTE = [
  "#D9E8C7",
  "#6FB3A8",
  "#7E9BB5",
  "#D8B46A",
  "#C48B9F",
  "#9BB57E",
];

interface GraphExample {
  name: string;
  view: "2d" | "3d";
  expressions: string[];
  parameters?: Record<string, number>;
}

const EXAMPLES: GraphExample[] = [
  {
    name: "Inecuaciones y frontera",
    view: "2d",
    expressions: ["y = x^2 - 4", "y < x + 1", "y >= -2"],
  },
  {
    name: "Parámetros animados",
    view: "2d",
    expressions: ["y = a*sin(b*x)"],
    parameters: { a: 2, b: 1.5 },
  },
  {
    name: "Intersección y extremos",
    view: "2d",
    expressions: ["y = x^3 - 3*x", "y = x"],
  },
  {
    name: "Superficie 3D",
    view: "3d",
    expressions: ["z = sin(x)*cos(y)"],
  },
  {
    name: "Curva polar",
    view: "2d",
    expressions: ["r = 3*cos(4*t)"],
  },
];

interface ExpressionItem {
  id: string;
  text: string;
  visible: boolean;
}

interface GraphingWorkspaceProps {
  client: MathEngineClient | null;
  engineReady: boolean;
  initialExpression?: string | null;
  onInitialConsumed?: () => void;
}

export function GraphingWorkspace({
  client,
  engineReady,
  initialExpression,
  onInitialConsumed,
}: GraphingWorkspaceProps) {
  const [rows, setRows] = useState<ExpressionItem[]>([
    { id: "r1", text: "y = x^2 - 4", visible: true },
    { id: "r2", text: "y < x + 1", visible: true },
  ]);
  const [view, setView] = useState<"2d" | "3d">("2d");
  const [xMin, setXMin] = useState(-8);
  const [xMax, setXMax] = useState(8);
  const [yMin, setYMin] = useState(-8);
  const [yMax, setYMax] = useState(8);
  const [params, setParams] = useState<Record<string, number>>({});
  const [animating, setAnimating] = useState<Record<string, boolean>>({});
  const animDirRef = useRef<Record<string, number>>({});
  const [result, setResult] = useState<GraphResult | null>(null);
  const [table, setTable] = useState<TableResult | null>(null);
  const [showTable, setShowTable] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (initialExpression && initialExpression.trim()) {
      setView("2d");
      setRows([{ id: `ext-${Date.now()}`, text: initialExpression.trim(), visible: true }]);
      onInitialConsumed?.();
    }
  }, [initialExpression, onInitialConsumed]);

  // Animación de deslizadores (~20 FPS suaves sin saturar el worker)
  useEffect(() => {
    const activeNames = Object.keys(animating).filter((k) => animating[k]);
    if (activeNames.length === 0) return;

    const timer = window.setInterval(() => {
      setParams((prev) => {
        const next = { ...prev };
        for (const name of activeNames) {
          const current = next[name] ?? 1;
          let dir = animDirRef.current[name] ?? 1;
          let updated = Number((current + dir * 0.1).toFixed(2));
          if (updated >= 5) {
            updated = 5;
            dir = -1;
          } else if (updated <= -5) {
            updated = -5;
            dir = 1;
          }
          animDirRef.current[name] = dir;
          next[name] = updated;
        }
        return next;
      });
    }, 65);

    return () => window.clearInterval(timer);
  }, [animating]);

  const expressions = useMemo(() => rows.map((r) => r.text), [rows]);
  const hiddenRows = useMemo(
    () => rows.map((r, idx) => (r.visible ? -1 : idx)).filter((idx) => idx >= 0),
    [rows]
  );

  useEffect(() => {
    if (!engineReady || !client) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      setLoading(true);
      setError(null);
      client
        .buildGraph({
          expressions,
          parameters: params,
          x_range: [xMin, xMax],
          y_range: [yMin, yMax],
          view,
          hidden_rows: hiddenRows,
        })
        .then((res) => {
          if (cancelled) return;
          setResult(res);
          setParams((prev) => {
            const next = { ...prev };
            let changed = false;
            for (const name of res.parameters) {
              if (next[name] === undefined) {
                next[name] = 1;
                changed = true;
              }
            }
            return changed ? next : prev;
          });
        })
        .catch((err: unknown) => {
          if (cancelled) return;
          setError(err instanceof Error ? err.message : "Error graficando.");
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 140);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [client, engineReady, expressions, hiddenRows, params, view, xMin, xMax, yMin, yMax]);

  useEffect(() => {
    if (!showTable || !engineReady || !client || view !== "2d") return;
    let cancelled = false;
    client
      .evaluateTable({
        expressions,
        parameters: params,
        x_start: Math.max(-20, Math.round(xMin)),
        x_end: Math.min(20, Math.round(xMax)),
        step: 1,
        hidden_rows: hiddenRows,
      })
      .then((res) => {
        if (!cancelled) setTable(res);
      })
      .catch(() => {
        if (!cancelled) setTable(null);
      });
    return () => {
      cancelled = true;
    };
  }, [showTable, engineReady, client, expressions, hiddenRows, params, view, xMin, xMax]);

  const combinedTraces = useMemo(() => {
    const base = result?.traces ? [...result.traces] : [];
    if (view === "2d" && result?.notable_points && result.notable_points.length > 0) {
      base.push({
        x: result.notable_points.map((p) => p.x),
        y: result.notable_points.map((p) => p.y),
        text: result.notable_points.map((p) => p.label),
        customdata: result.notable_points.map((p) => ({
          is_notable: true,
          label: p.label,
        })),
        mode: "markers",
        type: "scatter",
        name: "Puntos notables",
        marker: {
          size: 9,
          color: "#222426",
          line: { color: "#D9E8C7", width: 2.5 },
        },
        hovertemplate: "%{text}<extra></extra>",
      });
    }
    return base;
  }, [result, view]);

  const applyExample = (ex: GraphExample) => {
    setAnimating({});
    setView(ex.view);
    setRows(
      ex.expressions.map((text, idx) => ({
        id: `ex-${Date.now()}-${idx}`,
        text,
        visible: true,
      }))
    );
    setParams(ex.parameters ?? {});
  };

  return (
    <div className="main-panel">
      <section className="card">
        <div className="card-title-row">
          <h2>Estudio Graficador 2D / 3D e Inecuaciones</h2>
          <div className="graph-mode-tabs" role="group" aria-label="Modo de vista gráfica">
            <button
              type="button"
              className={`btn btn-sm ${view === "2d" ? "btn-primary" : ""}`}
              onClick={() => setView("2d")}
            >
              Vista 2D
            </button>
            <button
              type="button"
              className={`btn btn-sm ${view === "3d" ? "btn-primary" : ""}`}
              onClick={() => setView("3d")}
            >
              Vista 3D
            </button>
            {view === "2d" && (
              <button
                type="button"
                className={`btn btn-sm ${showTable ? "btn-primary" : ""}`}
                onClick={() => setShowTable((prev) => !prev)}
              >
                {showTable ? "Ocultar tabla" : "Tabla de valores"}
              </button>
            )}
          </div>
        </div>
        <p className="card-subtitle">
          Grafica múltiples funciones, inecuaciones (<code>&lt;</code>, <code>&lt;=</code>, <code>&gt;</code>, <code>&gt;=</code>), curvas polares (<code>r = ...</code>), parámetros con deslizadores y superficies 3D (<code>z = f(x,y)</code>). Haz clic en los puntos notables del plano para fijar sus coordenadas.
        </p>

        <div className="preset-bar">
          {EXAMPLES.map((ex) => (
            <button
              key={ex.name}
              type="button"
              className="btn btn-xs"
              onClick={() => applyExample(ex)}
            >
              {ex.name}
            </button>
          ))}
        </div>

        <div className="graph-layout">
          <div className="graph-controls-col">
            <div className="graph-expr-list">
              {rows.map((row, idx) => {
                const rowErr = result?.errors?.[String(idx)];
                const rowDetail = result?.details?.[String(idx)];
                const color = PALETTE[idx % PALETTE.length];
                return (
                  <div key={row.id} className="graph-expr-row">
                    <div className="graph-expr-input-wrap">
                      <button
                        type="button"
                        className="color-dot-btn"
                        style={{
                          background: row.visible ? color : "transparent",
                          borderColor: color,
                        }}
                        title={row.visible ? "Ocultar expresión" : "Mostrar expresión"}
                        aria-label={row.visible ? "Ocultar expresión" : "Mostrar expresión"}
                        onClick={() =>
                          setRows((prev) =>
                            prev.map((item) =>
                              item.id === row.id
                                ? { ...item, visible: !item.visible }
                                : item
                            )
                          )
                        }
                      />
                      <input
                        className="expression-input"
                        value={row.text}
                        placeholder={view === "3d" ? "z = sin(x)*cos(y)" : "y = x^2 - 4"}
                        onChange={(e) =>
                          setRows((prev) =>
                            prev.map((item) =>
                              item.id === row.id ? { ...item, text: e.target.value } : item
                            )
                          )
                        }
                        spellCheck={false}
                      />
                      {rows.length > 1 && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          aria-label="Eliminar fila"
                          onClick={() =>
                            setRows((prev) => prev.filter((item) => item.id !== row.id))
                          }
                        >
                          <IconClose size={13} />
                        </button>
                      )}
                    </div>
                    {rowErr && <div className="preview-error">{rowErr}</div>}
                    {rowDetail && <div className="preview-muted">{rowDetail}</div>}
                  </div>
                );
              })}
            </div>

            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                setRows((prev) => [
                  ...prev,
                  { id: `row-${Date.now()}`, text: "", visible: true },
                ])
              }
            >
              + Añadir expresión
            </button>

            {result?.parameters && result.parameters.length > 0 && (
              <div className="sliders-box">
                <p className="sidebar-heading" style={{ paddingLeft: 0 }}>
                  Parámetros dinámicos
                </p>
                {result.parameters.map((name) => {
                  const val = params[name] ?? 1;
                  const playing = Boolean(animating[name]);
                  return (
                    <div key={name} className="slider-row">
                      <button
                        type="button"
                        className="btn btn-xs"
                        aria-label={playing ? `Pausar ${name}` : `Animar ${name}`}
                        onClick={() =>
                          setAnimating((prev) => ({ ...prev, [name]: !prev[name] }))
                        }
                      >
                        {playing ? <IconPause size={12} /> : <IconPlay size={12} />}
                      </button>
                      <span className="slider-name">{name} =</span>
                      <input
                        type="range"
                        min={-5}
                        max={5}
                        step={0.05}
                        value={Math.max(-5, Math.min(5, val))}
                        onChange={(e) =>
                          setParams((prev) => ({
                            ...prev,
                            [name]: Number(e.target.value),
                          }))
                        }
                      />
                      <input
                        type="number"
                        step={0.1}
                        value={val}
                        className="slider-num"
                        onChange={(e) =>
                          setParams((prev) => ({
                            ...prev,
                            [name]: Number(e.target.value) || 0,
                          }))
                        }
                      />
                    </div>
                  );
                })}
              </div>
            )}

            <div className="range-grid">
              <label>
                x mín
                <input
                  type="number"
                  value={xMin}
                  onChange={(e) => setXMin(Number(e.target.value) || -10)}
                />
              </label>
              <label>
                x máx
                <input
                  type="number"
                  value={xMax}
                  onChange={(e) => setXMax(Number(e.target.value) || 10)}
                />
              </label>
              <label>
                y mín
                <input
                  type="number"
                  value={yMin}
                  onChange={(e) => setYMin(Number(e.target.value) || -10)}
                />
              </label>
              <label>
                y máx
                <input
                  type="number"
                  value={yMax}
                  onChange={(e) => setYMax(Number(e.target.value) || 10)}
                />
              </label>
            </div>

            {result?.notable_points && result.notable_points.length > 0 && (
              <div className="notable-list">
                <p className="sidebar-heading" style={{ paddingLeft: 0 }}>
                  Puntos notables detectados
                </p>
                <div className="notable-chips">
                  {result.notable_points.map((pt, idx) => (
                    <span key={idx} className="notable-chip">
                      {pt.label}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="graph-canvas-col">
            {error && <div className="error-box">{error}</div>}
            {!engineReady ? (
              <div className="preview-muted" style={{ padding: "1.5rem" }}>
                Esperando al motor matemático (Pyodide + NumPy + SymPy)…
              </div>
            ) : (
              <PlotlyChart
                traces={combinedTraces}
                view={view}
                xRange={[xMin, xMax]}
                yRange={[yMin, yMax]}
              />
            )}
            {loading && (
              <p className="preview-muted" style={{ margin: "0.35rem 0 0" }}>
                Actualizando gráfica…
              </p>
            )}
          </div>
        </div>
      </section>

      {showTable && table && table.rows.length > 0 && (
        <section className="card" aria-label="Tabla de valores">
          <div className="card-title-row">
            <h2>Tabla de valores</h2>
          </div>
          <div className="table-scroll">
            <table className="values-table">
              <thead>
                <tr>
                  {table.headers.map((h, i) => (
                    <th key={i}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.rows.map((r, rIdx) => (
                  <tr key={rIdx}>
                    {r.map((cell, cIdx) => (
                      <td key={cIdx}>{cell}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
