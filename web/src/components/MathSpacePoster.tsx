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

export function MathSpacePoster({ mode, reason }: MathSpacePosterProps) {
  const info = MODE_LABELS[mode];
  return (
    <div
      className="space3d-poster"
      role="img"
      aria-label={`Vista matemática 3D: ${info.title}`}
    >
      <svg
        viewBox="0 0 640 300"
        width="640"
        height="300"
        className="space3d-poster-svg"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id="haulixCurve" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#6FB3A8" />
            <stop offset="55%" stopColor="#7E9BB5" />
            <stop offset="100%" stopColor="#D9E8C7" />
          </linearGradient>
        </defs>
        <g stroke="#2B2D30" strokeWidth="1" opacity="0.85">
          <line x1="70" y1="230" x2="570" y2="230" />
          <line x1="115" y1="190" x2="525" y2="190" />
          <line x1="160" y1="150" x2="480" y2="150" />
          <line x1="200" y1="250" x2="320" y2="115" />
          <line x1="320" y1="255" x2="320" y2="45" />
          <line x1="440" y1="250" x2="320" y2="115" />
        </g>
        <path
          d="M 110 190 Q 215 78, 320 148 T 530 105"
          fill="none"
          stroke="url(#haulixCurve)"
          strokeWidth="2.8"
          strokeLinecap="round"
        />
        <path
          d="M 135 214 Q 235 108, 330 172 T 515 134"
          fill="none"
          stroke="#7E9BB5"
          strokeWidth="1.4"
          strokeDasharray="5 5"
          opacity="0.7"
        />
        <circle cx="320" cy="148" r="5.5" fill="#D9E8C7" />
        <line x1="320" y1="148" x2="368" y2="116" stroke="#D9E8C7" strokeWidth="2.2" />
        <line x1="320" y1="148" x2="298" y2="96" stroke="#6FB3A8" strokeWidth="2.2" />
        <line x1="320" y1="148" x2="362" y2="174" stroke="#7E9BB5" strokeWidth="2.2" />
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
