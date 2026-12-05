import type {
  BridgeEnvelope,
  CatalogModule,
  EngineStatus,
  GraphResult,
  MathEngineClient,
  PreviewResult,
  SolutionResponse,
  SolveRequest,
  TableResult,
} from "./types";

export interface WorkerLike {
  postMessage(message: unknown): void;
  terminate(): void;
  addEventListener(
    type: "message" | "error",
    listener: (event: MessageEvent | ErrorEvent) => void
  ): void;
  removeEventListener(
    type: "message" | "error",
    listener: (event: MessageEvent | ErrorEvent) => void
  ): void;
}

export type WorkerAction =
  | "init"
  | "catalog"
  | "solve"
  | "preview"
  | "graph"
  | "table";

export interface WorkerRequestMessage {
  id: string;
  action: WorkerAction;
  payload?: string;
  baseUrl?: string;
}

export interface WorkerResponseMessage {
  id?: string;
  kind: "result" | "error" | "status";
  rawJson?: string;
  error?: string;
  message?: string;
}

interface PendingRequest {
  resolve: (rawJson: string) => void;
  reject: (reason: Error) => void;
  timer: ReturnType<typeof setTimeout> | null;
}

export class CalculationCancelledError extends Error {
  readonly code: "CANCELLED" | "TIMEOUT";

  constructor(code: "CANCELLED" | "TIMEOUT", message: string) {
    super(message);
    this.name = "CalculationCancelledError";
    this.code = code;
  }
}

export class PyodideEngineClient implements MathEngineClient {
  private worker: WorkerLike | null = null;
  private readonly pending = new Map<string, PendingRequest>();
  private readonly statusListeners = new Set<(status: EngineStatus) => void>();
  private initPromise: Promise<void> | null = null;
  private sequence = 0;
  private cancelGeneration = 0;
  private readonly createWorker: () => WorkerLike;
  private readonly baseUrl: string;
  private readonly defaultTimeoutMs: number;

  constructor(options?: {
    createWorker?: () => WorkerLike;
    baseUrl?: string;
    defaultTimeoutMs?: number;
  }) {
    this.createWorker =
      options?.createWorker ??
      (() =>
        new Worker(new URL("./pyodide.worker.ts", import.meta.url), {
          type: "module",
        }));
    this.baseUrl = options?.baseUrl ?? import.meta.env.BASE_URL ?? "/";
    this.defaultTimeoutMs = options?.defaultTimeoutMs ?? 15000;
  }

  onStatus(listener: (status: EngineStatus) => void): () => void {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  private emitStatus(status: EngineStatus): void {
    for (const listener of this.statusListeners) {
      listener(status);
    }
  }

  private ensureWorker(): WorkerLike {
    if (this.worker) {
      return this.worker;
    }
    const worker = this.createWorker();
    worker.addEventListener("message", this.handleMessage);
    worker.addEventListener("error", this.handleError);
    this.worker = worker;
    return worker;
  }

  private readonly handleMessage = (event: MessageEvent | ErrorEvent): void => {
    const data = (event as MessageEvent<WorkerResponseMessage>).data;
    if (!data) {
      return;
    }
    if (data.kind === "status" && data.message) {
      this.emitStatus({ state: "loading", message: data.message });
      return;
    }
    if (!data.id) {
      return;
    }
    const entry = this.pending.get(data.id);
    if (!entry) {
      return;
    }
    this.pending.delete(data.id);
    if (entry.timer !== null) {
      clearTimeout(entry.timer);
    }
    if (data.kind === "error") {
      entry.reject(new Error(data.error ?? "Error interno en el motor matemático."));
    } else {
      entry.resolve(data.rawJson ?? "{}");
    }
  };

  private readonly handleError = (event: MessageEvent | ErrorEvent): void => {
    const msg =
      (event as ErrorEvent).message ||
      "El worker matemático se detuvo inesperadamente.";
    this.emitStatus({ state: "error", message: msg });
    this.resetWorker(new Error(msg));
  };

  private resetWorker(error: Error): void {
    const current = this.worker;
    this.worker = null;
    this.initPromise = null;
    if (current) {
      current.removeEventListener("message", this.handleMessage);
      current.removeEventListener("error", this.handleError);
      current.terminate();
    }
    for (const [id, entry] of this.pending.entries()) {
      if (entry.timer !== null) {
        clearTimeout(entry.timer);
      }
      this.pending.delete(id);
      entry.reject(error);
    }
  }

  private post(
    action: WorkerAction,
    payload?: string,
    timeoutMs?: number
  ): Promise<string> {
    const worker = this.ensureWorker();
    const id = `req-${++this.sequence}`;
    return new Promise<string>((resolve, reject) => {
      const timer =
        timeoutMs && timeoutMs > 0
          ? setTimeout(() => {
              if (action === "preview") {
                const entry = this.pending.get(id);
                if (entry) {
                  this.pending.delete(id);
                  entry.reject(
                    new CalculationCancelledError(
                      "TIMEOUT",
                      "La vista previa excedió el tiempo límite."
                    )
                  );
                }
                return;
              }
              this.emitStatus({
                state: "error",
                message: "El cálculo excedió el tiempo máximo y se reinició el motor.",
              });
              this.resetWorker(
                new CalculationCancelledError(
                  "TIMEOUT",
                  "El cálculo excedió el tiempo límite permitido."
                )
              );
            }, timeoutMs)
          : null;

      this.pending.set(id, { resolve, reject, timer });
      const msg: WorkerRequestMessage = {
        id,
        action,
        payload,
        baseUrl: action === "init" ? this.baseUrl : undefined,
      };
      worker.postMessage(msg);
    });
  }

  async init(): Promise<void> {
    if (this.initPromise) {
      return this.initPromise;
    }
    this.emitStatus({
      state: "loading",
      message: "Cargando motor matemático simbólico (Pyodide + SymPy + NumPy)...",
    });
    this.initPromise = this.post("init", undefined, 120000)
      .then(() => {
        this.emitStatus({
          state: "ready",
          message: "Motor simbólico exacto listo en tu navegador.",
        });
      })
      .catch((err: unknown) => {
        this.initPromise = null;
        const message =
          err instanceof Error ? err.message : "No se pudo inicializar Pyodide.";
        this.emitStatus({ state: "error", message });
        throw err;
      });
    return this.initPromise;
  }

  async getCatalog(): Promise<CatalogModule[]> {
    await this.init();
    const raw = await this.post("catalog", undefined, this.defaultTimeoutMs);
    const envelope = JSON.parse(raw) as BridgeEnvelope<{
      modules: CatalogModule[];
    }>;
    if (!envelope.ok || !envelope.data) {
      throw new Error(envelope.error ?? "No se pudo cargar el catálogo.");
    }
    return envelope.data.modules;
  }

  async solve(
    request: SolveRequest,
    timeoutMs: number = this.defaultTimeoutMs
  ): Promise<SolutionResponse> {
    const gen = this.cancelGeneration;
    try {
      await this.init();
      if (gen !== this.cancelGeneration) {
        throw new CalculationCancelledError(
          "CANCELLED",
          "Cálculo cancelado por el usuario."
        );
      }
      this.emitStatus({ state: "busy", message: "Calculando resultado exacto..." });
      const raw = await this.post(
        "solve",
        JSON.stringify({
          expression: request.expression,
          module_id: request.module_id,
          parameters: request.parameters ?? {},
          include_graph: request.include_graph ?? false,
        }),
        timeoutMs
      );
      const envelope = JSON.parse(raw) as BridgeEnvelope<SolutionResponse>;
      if (!envelope.ok || !envelope.data) {
        throw new Error(envelope.error ?? "No se pudo resolver la expresión.");
      }
      this.emitStatus({
        state: "ready",
        message: "Motor simbólico exacto listo en tu navegador.",
      });
      return envelope.data;
    } catch (err) {
      if (err instanceof CalculationCancelledError) {
        return {
          response_id: `local-${this.sequence}`,
          status: err.code === "TIMEOUT" ? "timeout" : "cancelled",
          normalized_input: request.expression,
          calculation: null,
          procedure: null,
          verification: null,
          warnings: [],
          error: err.message,
          structured_error: null,
          graph_data: [],
        };
      }
      this.emitStatus({
        state: "ready",
        message: "Motor simbólico exacto listo en tu navegador.",
      });
      throw err;
    }
  }

  async previewLatex(
    expression: string,
    moduleId: string
  ): Promise<PreviewResult> {
    await this.init();
    const raw = await this.post(
      "preview",
      JSON.stringify({ expression, module_id: moduleId }),
      5000
    );
    const parsed = JSON.parse(raw) as PreviewResult & {
      ok: boolean;
      error?: string;
    };
    if (!parsed.ok) {
      return { valid: false, variables: [], error: parsed.error };
    }
    return parsed;
  }

  async buildGraph(payload: {
    expressions: string[];
    parameters?: Record<string, number>;
    x_range?: [number, number];
    y_range?: [number, number];
    t_range?: [number, number];
    view?: "2d" | "3d";
    hidden_rows?: number[];
  }): Promise<GraphResult> {
    await this.init();
    const raw = await this.post("graph", JSON.stringify(payload), 20000);
    const envelope = JSON.parse(raw) as BridgeEnvelope<GraphResult>;
    if (!envelope.ok || !envelope.data) {
      throw new Error(envelope.error ?? "No se pudo construir la gráfica.");
    }
    return envelope.data;
  }

  async evaluateTable(payload: {
    expressions: string[];
    parameters?: Record<string, number>;
    x_start?: number;
    x_end?: number;
    step?: number;
    hidden_rows?: number[];
  }): Promise<TableResult> {
    await this.init();
    const raw = await this.post("table", JSON.stringify(payload), 15000);
    const envelope = JSON.parse(raw) as BridgeEnvelope<TableResult>;
    if (!envelope.ok || !envelope.data) {
      throw new Error(envelope.error ?? "No se pudo generar la tabla de valores.");
    }
    return envelope.data;
  }

  cancel(reason = "Cálculo cancelado por el usuario."): void {
    this.cancelGeneration += 1;
    this.resetWorker(new CalculationCancelledError("CANCELLED", reason));
    this.emitStatus({
      state: "idle",
      message: "Cálculo cancelado. El motor se reiniciará en el próximo cálculo.",
    });
  }

  dispose(): void {
    this.resetWorker(
      new CalculationCancelledError("CANCELLED", "Cliente matemático cerrado.")
    );
    this.statusListeners.clear();
  }
}
