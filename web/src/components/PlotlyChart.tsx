import { useEffect, useRef, useState } from "react";

interface PlotlyChartProps {
  traces: Record<string, unknown>[];
  view?: "2d" | "3d";
  xRange?: [number, number];
  yRange?: [number, number];
  height?: number;
}

interface PlotlyModule {
  react: (
    root: HTMLElement,
    data: Record<string, unknown>[],
    layout: Record<string, unknown>,
    config: Record<string, unknown>
  ) => Promise<HTMLElement>;
  relayout: (root: HTMLElement, update: Record<string, unknown>) => Promise<void>;
  purge: (root: HTMLElement) => void;
}

interface PlotlyClickEvent {
  points?: Array<{
    x?: number;
    y?: number;
    text?: string;
    customdata?: { is_notable?: boolean; label?: string };
  }>;
}

type PlotlyDiv = HTMLDivElement & {
  on?: (event: string, cb: (data: PlotlyClickEvent) => void) => void;
};

let plotlyPromise: Promise<PlotlyModule> | null = null;

function loadPlotly(): Promise<PlotlyModule> {
  if (!plotlyPromise) {
    plotlyPromise = import("plotly.js-dist-min").then(
      (mod) => (mod.default ?? mod) as unknown as PlotlyModule
    );
  }
  return plotlyPromise;
}

export function PlotlyChart({
  traces,
  view = "2d",
  xRange,
  yRange,
  height = 460,
}: PlotlyChartProps) {
  const containerRef = useRef<PlotlyDiv | null>(null);
  const clickBoundRef = useRef(false);
  const [loadingLib, setLoadingLib] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const node = containerRef.current;
    if (!node) return;

    loadPlotly()
      .then((Plotly) => {
        if (!active || !containerRef.current) return;
        setLoadingLib(false);
        setLoadError(null);

        const layout: Record<string, unknown> =
          view === "3d"
            ? {
                margin: { l: 10, r: 10, t: 24, b: 10 },
                paper_bgcolor: "#0f1e2e",
                font: { color: "#edf4fb", family: "Space Grotesk, system-ui, sans-serif", size: 12 },
                scene: {
                  bgcolor: "#0a1522",
                  xaxis: {
                    title: "x",
                    gridcolor: "#1e3650",
                    zerolinecolor: "#38bdf8",
                    color: "#95aec7",
                  },
                  yaxis: {
                    title: "y",
                    gridcolor: "#1e3650",
                    zerolinecolor: "#38bdf8",
                    color: "#95aec7",
                  },
                  zaxis: {
                    title: "z",
                    gridcolor: "#1e3650",
                    zerolinecolor: "#f59e0b",
                    color: "#95aec7",
                  },
                  aspectmode: "data",
                },
                legend: { orientation: "h", y: -0.05, font: { color: "#edf4fb" } },
              }
            : {
                margin: { l: 48, r: 20, t: 24, b: 44 },
                paper_bgcolor: "#0f1e2e",
                plot_bgcolor: "#0a1522",
                font: { color: "#edf4fb", family: "Space Grotesk, system-ui, sans-serif", size: 12 },
                xaxis: {
                  ...(xRange ? { range: xRange } : { autorange: true }),
                  zeroline: true,
                  zerolinecolor: "#38bdf8",
                  zerolinewidth: 1.4,
                  gridcolor: "#1c324a",
                  color: "#95aec7",
                  title: "x",
                },
                yaxis: {
                  ...(yRange ? { range: yRange } : { autorange: true }),
                  zeroline: true,
                  zerolinecolor: "#38bdf8",
                  zerolinewidth: 1.4,
                  gridcolor: "#1c324a",
                  color: "#95aec7",
                  title: "y",
                },
                legend: { orientation: "h", y: -0.15, font: { color: "#edf4fb" } },
                hovermode: "closest",
              };

        return Plotly.react(containerRef.current, traces, layout, {
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ["lasso2d", "select2d"],
        }).then(() => {
          const el = containerRef.current;
          if (!el || !el.on || view !== "2d" || clickBoundRef.current) return;
          clickBoundRef.current = true;
          el.on("plotly_click", (evt: PlotlyClickEvent) => {
            const pt = evt.points?.[0];
            if (!pt || pt.x === undefined || pt.y === undefined) return;
            if (!pt.customdata?.is_notable) return;
            const label =
              pt.customdata.label ??
              pt.text ??
              `(${pt.x.toFixed(3)}, ${pt.y.toFixed(3)})`;
            void Plotly.relayout(el, {
              annotations: [
                {
                  x: pt.x,
                  y: pt.y,
                  text: label,
                  showarrow: true,
                  arrowhead: 2,
                  bgcolor: "#101e2e",
                  bordercolor: "#38bdf8",
                  borderwidth: 1,
                  font: { color: "#edf4fb", size: 12 },
                },
              ],
            });
          });
        });
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadingLib(false);
        setLoadError(
          err instanceof Error ? err.message : "No se pudo cargar Plotly."
        );
      });

    return () => {
      active = false;
    };
  }, [traces, view, xRange, yRange]);

  return (
    <div className="plotly-shell" style={{ minHeight: `${height}px` }}>
      {loadingLib && (
        <div className="preview-muted" style={{ padding: "1rem" }}>
          Cargando motor gráfico interactivo (Plotly)…
        </div>
      )}
      {loadError && <div className="error-box">{loadError}</div>}
      <div
        ref={containerRef}
        style={{ width: "100%", height: `${height}px` }}
        aria-label={`Gráfica interactiva ${view.toUpperCase()}`}
      />
    </div>
  );
}
