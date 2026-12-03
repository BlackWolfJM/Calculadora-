export type ResolutionStatus =
  | "success"
  | "success_with_warnings"
  | "partial"
  | "invalid_input"
  | "ambiguous_input"
  | "unsupported"
  | "unevaluated"
  | "cancelled"
  | "timeout"
  | "resource_limit"
  | "failed";

export interface MathPayload {
  canonical_text: string;
  latex: string;
}

export interface ResultItem {
  value: MathPayload;
  label: string;
}

export interface CalculationBlock {
  status: string;
  primary_result: ResultItem | null;
  related_results: ResultItem[];
}

export interface EducationalStep {
  step_id: string;
  rule_name: string;
  explanation: string;
  before_latex: string;
  after_latex: string;
  sub_steps: EducationalStep[];
}

export interface StepOutcome {
  status: "success" | "unsupported" | "failed";
  coverage: "complete" | "partial" | "unavailable";
  steps: EducationalStep[];
}

export interface StructuredMathError {
  code: string;
  message: string;
  line: number;
  column: number;
  end_line: number;
  end_column: number;
  fragment: string;
  suggestion: string | null;
  internal_cause: string | null;
}

export interface SolutionResponse {
  response_id: string;
  status: ResolutionStatus;
  normalized_input: string | null;
  calculation: CalculationBlock | null;
  procedure: StepOutcome | null;
  verification: string | null;
  warnings: string[];
  error: string | null;
  structured_error: StructuredMathError | null;
  graph_data: Record<string, unknown>[];
}

export interface CatalogOperation {
  id: string;
  name: string;
  instruction: string;
  example: string;
  input_kind: string;
}

export interface CatalogModule {
  id: string;
  title: string;
  navigation: string;
  category: string;
  kind: "symbolic" | "multivariable" | "matrix" | "structured";
  description: string;
  example: string;
  operations: CatalogOperation[];
}

export interface PreviewResult {
  valid: boolean;
  empty?: boolean;
  normalized?: string;
  latex?: string;
  variables: string[];
  error?: string;
  structured_error?: StructuredMathError;
}

export interface GraphResult {
  traces: Record<string, unknown>[];
  errors: Record<string, string>;
  parameters: string[];
  details: Record<string, string>;
  notable_points: Array<{
    kind: string;
    label: string;
    x: number;
    y: number;
    series: string;
  }>;
}

export interface TableResult {
  headers: string[];
  rows: string[][];
}

export interface SolveRequest {
  expression: string;
  module_id: string;
  parameters?: Record<string, unknown>;
  include_graph?: boolean;
}

export interface BridgeEnvelope<T> {
  schema_version: number;
  ok: boolean;
  data?: T;
  error?: string;
}

export type EngineStatus =
  | { state: "idle"; message: string }
  | { state: "loading"; message: string }
  | { state: "ready"; message: string }
  | { state: "busy"; message: string }
  | { state: "error"; message: string };

export interface MathEngineClient {
  init(): Promise<void>;
  getCatalog(): Promise<CatalogModule[]>;
  solve(request: SolveRequest, timeoutMs?: number): Promise<SolutionResponse>;
  previewLatex(expression: string, moduleId: string): Promise<PreviewResult>;
  buildGraph(payload: {
    expressions: string[];
    parameters?: Record<string, number>;
    x_range?: [number, number];
    y_range?: [number, number];
    t_range?: [number, number];
    view?: "2d" | "3d";
    hidden_rows?: number[];
  }): Promise<GraphResult>;
  evaluateTable(payload: {
    expressions: string[];
    parameters?: Record<string, number>;
    x_start?: number;
    x_end?: number;
    step?: number;
    hidden_rows?: number[];
  }): Promise<TableResult>;
  cancel(reason?: string): void;
  dispose(): void;
}
