import katex from "katex";
import { useMemo } from "react";

interface MathTexProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
}

export function MathTex({
  latex,
  displayMode = false,
  className = "",
}: MathTexProps) {
  const html = useMemo(() => {
    if (!latex.trim()) {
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
  }, [latex, displayMode]);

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
