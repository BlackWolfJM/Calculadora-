import katex from "katex";
import { useMemo } from "react";

interface MathTexProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
}

const MAX_LATEX_LENGTH = 8000;

export function MathTex({
  latex,
  displayMode = false,
  className = "",
}: MathTexProps) {
  const truncated = latex.length > MAX_LATEX_LENGTH;
  const html = useMemo(() => {
    if (!latex.trim() || truncated) {
      return "";
    }
    return katex.renderToString(latex, {
      displayMode,
      throwOnError: false,
      strict: "ignore",
      trust: false,
      maxSize: 20,
      maxExpand: 1000,
    });
  }, [latex, displayMode, truncated]);

  if (truncated) {
    return (
      <code className={className}>
        {latex.slice(0, 240)}… (expresión demasiado larga para renderizar)
      </code>
    );
  }

  if (!html) {
    return null;
  }

  return (
    <span
      className={className}
      // KaTeX renderToString con trust: false genera únicamente HTML matemático seguro
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
