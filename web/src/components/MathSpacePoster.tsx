export type MathSceneMode = "saddle" | "frenet" | "field" | "surface";

interface MathSpacePosterProps {
  mode: MathSceneMode;
  reason?: string;
}

const MODE_LABELS: Record<MathSceneMode, { title: string; formula: string }> = {
  saddle: {
    title: "Paraboloide hiperbólico",
    formula: "z = x² − y²",
  },
  frenet: {
    title: "Hélice y triedro de Frenet",
    formula: "r(t) = (cos t, sin t, t)",
  },
  field: {
    title: "Campo vectorial rotacional",
    formula: "F = (−y, x, 0.35z)",
  },
  surface: {
    title: "Superficie orientada y flujo",
    formula: "∬_S F · n̂ dS",
  },
};

/**
 * Póster SVG inmediato para LCP instantáneo y respaldo accesible cuando WebGL
 * no está disponible o mientras carga el módulo 3D diferido.
 */
export function MathSpacePoster({ mode, reason }: MathSpacePosterProps) {
  const info = MODE_LABELS[mode];
  return (
    <div className="space3d-poster" role="img" aria-label={`Vista matemática 3D: ${info.title}`}>
      <svg
        viewBox="0 0 640 240"
        width="640"
        height="240"
        className="space3d-poster-svg"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id="stageGlow" cx="50%" cy="48%" r="55%">
            <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.22" />
            <stop offset="55%" stopColor="#0f253a" stopOpacity="0.1" />
            <stop offset="100%" stopColor="#08111b" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="curveStroke" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#38bdf8" />
            <stop offset="55%" stopColor="#34d399" />
            <stop offset="100%" stopColor="#f59e0b" />
          </linearGradient>
        </defs>
        <rect width="640" height="240" fill="url(#stageGlow)" />
        {/* Rejilla isométrica de coordenadas */}
        <g stroke="#213952" strokeWidth="1" opacity="0.65">
          <line x1="80" y1="190" x2="560" y2="190" />
          <line x1="120" y1="160" x2="520" y2="160" />
          <line x1="160" y1="130" x2="480" y2="130" />
          <line x1="200" y1="210" x2="320" y2="95" />
          <line x1="320" y1="210" x2="320" y2="35" />
          <line x1="440" y1="210" x2="320" y2="95" />
        </g>
        {/* Superficie / curva paramétrica estilizada */}
        <path
          d="M 110 155 Q 215 62, 320 120 T 530 85"
          fill="none"
          stroke="url(#curveStroke)"
          strokeWidth="3"
          strokeLinecap="round"
        />
        <path
          d="M 135 178 Q 235 92, 330 144 T 515 112"
          fill="none"
          stroke="#38bdf8"
          strokeWidth="1.5"
          strokeDasharray="5 5"
          opacity="0.7"
        />
        <circle cx="320" cy="120" r="6" fill="#f59e0b" />
        <line x1="320" y1="120" x2="365" y2="92" stroke="#f59e0b" strokeWidth="2.5" />
        <line x1="320" y1="120" x2="300" y2="75" stroke="#38bdf8" strokeWidth="2.5" />
        <line x1="320" y1="120" x2="358" y2="142" stroke="#34d399" strokeWidth="2.5" />
      </svg>
      <div className="space3d-poster-caption">
        <span className="space3d-formula" translate="no">
          {info.formula}
        </span>
        {reason && <span className="space3d-poster-note">{reason}</span>}
      </div>
    </div>
  );
}
