import { useState } from "react";
import type { EducationalStep } from "../engine/types";
import { MathTex } from "./MathTex";

interface StepCardProps {
  step: EducationalStep;
  index: number;
  depth?: number;
}

function StepCard({ step, index, depth = 0 }: StepCardProps) {
  const [expanded, setExpanded] = useState(depth === 0);
  const hasChildren = step.sub_steps && step.sub_steps.length > 0;

  return (
    <li className={`step-card depth-${Math.min(depth, 2)}`}>
      <div className="step-header">
        <span className="step-badge">
          {depth === 0 ? `Paso ${index + 1}` : `Subpaso ${index + 1}`}
        </span>
        <h4 className="step-rule">{step.rule_name}</h4>
      </div>

      {step.explanation && <p className="step-explanation">{step.explanation}</p>}

      <div className="step-math">
        {step.before_latex && (
          <div className="step-formula">
            <MathTex latex={step.before_latex} displayMode />
          </div>
        )}
        {step.before_latex && step.after_latex && (
          <div className="step-arrow" aria-hidden="true">
            ↓
          </div>
        )}
        {step.after_latex && (
          <div className="step-formula step-formula-after">
            <MathTex latex={step.after_latex} displayMode />
          </div>
        )}
      </div>

      {hasChildren && (
        <div className="substeps-wrapper">
          <button
            type="button"
            className="substeps-toggle"
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded
              ? `Ocultar pasos intermedios (${step.sub_steps.length})`
              : `Mostrar pasos intermedios (${step.sub_steps.length})`}
          </button>
          {expanded && (
            <ol className="steps-list substeps-list">
              {step.sub_steps.map((child, childIdx) => (
                <StepCard
                  key={`${child.step_id}-${childIdx}`}
                  step={child}
                  index={childIdx}
                  depth={depth + 1}
                />
              ))}
            </ol>
          )}
        </div>
      )}
    </li>
  );
}

export function StepTree({ steps }: { steps: EducationalStep[] }) {
  if (!steps.length) {
    return null;
  }
  return (
    <ol className="steps-list">
      {steps.map((step, index) => (
        <StepCard key={`${step.step_id}-${index}`} step={step} index={index} />
      ))}
    </ol>
  );
}
