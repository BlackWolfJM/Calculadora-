import {
  Component,
  Suspense,
  lazy,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import type { SceneSelectionInfo } from "./MathSpace3D";
import { MathSpacePoster, type MathSceneMode } from "./MathSpacePoster";

const LazyMathSpace3D = lazy(() => import("./MathSpace3D"));

function detectWebGLSupport(): boolean {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return false;
  }
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      canvas.getContext("webgl2") ||
        canvas.getContext("webgl") ||
        canvas.getContext("experimental-webgl")
    );
  } catch {
    return false;
  }
}

function moduleToSceneMode(moduleId: string): MathSceneMode {
  if (
    moduleId === "vector_functions" ||
    moduleId === "derivatives" ||
    moduleId === "ode"
  ) {
    return "frenet";
  }
  if (
    moduleId === "vector_fields" ||
    moduleId === "vector_calculus" ||
    moduleId === "vectors" ||
    moduleId === "differential_forms"
  ) {
    return "field";
  }
  if (
    moduleId === "surface_integrals" ||
    moduleId === "multiple_integrals" ||
    moduleId === "coordinates"
  ) {
    return "surface";
  }
  return "saddle";
}

class WebGLErrorBoundary extends Component<
  { fallback: ReactNode; children: ReactNode },
  { hasError: boolean }
> {
  state = { hasError: false };

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

interface MathSpaceStageProps {
  activeModuleId: string;
}

const SCENE_TABS: Array<{ id: MathSceneMode; label: string }> = [
  { id: "saddle", label: "Silla z = x² − y²" },
  { id: "frenet", label: "Hélice Frenet" },
  { id: "field", label: "Campo 3D" },
  { id: "surface", label: "Superficie n̂" },
];

export function MathSpaceStage({ activeModuleId }: MathSpaceStageProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [manualMode, setManualMode] = useState<MathSceneMode | null>(null);
  const [playing, setPlaying] = useState(true);
  const [visible, setVisible] = useState(true);
  const [resetToken, setResetToken] = useState(0);
  const [normalSign, setNormalSign] = useState<1 | -1>(1);
  const [selection, setSelection] = useState<SceneSelectionInfo | null>(null);
  const [reducedMotion, setReducedMotion] = useState(false);
  const webglReady = useMemo(() => detectWebGLSupport(), []);

  const mode = manualMode ?? moduleToSceneMode(activeModuleId);

  useEffect(() => {
    setManualMode(null);
    setSelection(null);
  }, [activeModuleId]);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => {
      setReducedMotion(mq.matches);
      if (mq.matches) {
        setPlaying(false);
      }
    };
    sync();
    mq.addEventListener?.("change", sync);
    return () => mq.removeEventListener?.("change", sync);
  }, []);

  useEffect(() => {
    const node = stageRef.current;
    if (!node || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        setVisible(entries[0]?.isIntersecting ?? true);
      },
      { threshold: 0.1 }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [collapsed]);

  return (
    <section
      ref={stageRef}
      className={`space3d-shell ${collapsed ? "is-collapsed" : ""}`}
      aria-label="Laboratorio espacial 3D interactivo"
    >
      <div className="space3d-header">
        <div className="space3d-title-group">
          <h2 className="space3d-title">Laboratorio espacial 3D</h2>
          <p className="space3d-hint">
            Arrastra para orbitar, haz clic sobre el objeto para inspeccionar
          </p>
        </div>

        <div className="space3d-controls" role="toolbar" aria-label="Controles de escena 3D">
          {!collapsed && (
            <>
              <div className="space3d-mode-group" role="group" aria-label="Modelo geométrico 3D">
                {SCENE_TABS.map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    className="btn btn-xs space3d-tab"
                    aria-pressed={mode === tab.id}
                    onClick={() => {
                      setManualMode(tab.id);
                      setSelection(null);
                    }}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
              {mode === "surface" && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setNormalSign((s) => (s === 1 ? -1 : 1))}
                >
                  Normal {normalSign === 1 ? "+n̂" : "−n̂"}
                </button>
              )}
              {webglReady && !reducedMotion && (
                <button
                  type="button"
                  className="btn btn-xs"
                  aria-pressed={!playing}
                  onClick={() => setPlaying((p) => !p)}
                >
                  {playing ? "Pausar 3D" : "Reanudar 3D"}
                </button>
              )}
              {webglReady && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setResetToken((v) => v + 1)}
                >
                  Reiniciar cámara
                </button>
              )}
            </>
          )}
          <button
            type="button"
            className="btn btn-xs"
            aria-expanded={!collapsed}
            onClick={() => setCollapsed((c) => !c)}
          >
            {collapsed ? "Mostrar visor 3D" : "Ocultar 3D"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="space3d-viewport">
          {webglReady ? (
            <WebGLErrorBoundary
              fallback={
                <MathSpacePoster
                  mode={mode}
                  reason="WebGL no respondió; se muestra la lámina vectorial estática."
                />
              }
            >
              <Suspense
                fallback={
                  <MathSpacePoster mode={mode} reason="Preparando escena WebGL…" />
                }
              >
                <LazyMathSpace3D
                  mode={mode}
                  playing={playing}
                  reducedMotion={reducedMotion}
                  visible={visible}
                  resetToken={resetToken}
                  normalSign={normalSign}
                  onToggleNormalSign={() => setNormalSign((s) => (s === 1 ? -1 : 1))}
                  onSelectInfo={setSelection}
                />
              </Suspense>
            </WebGLErrorBoundary>
          ) : (
            <MathSpacePoster
              mode={mode}
              reason="Modo sin WebGL detectado — vista vectorial de respaldo."
            />
          )}

          {selection && (
            <div className="space3d-inspector" role="status" aria-live="polite">
              <strong>{selection.title}</strong>
              <span>{selection.detail}</span>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
