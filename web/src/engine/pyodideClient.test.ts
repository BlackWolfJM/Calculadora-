import { describe, expect, it, vi } from "vitest";
import {
  PyodideEngineClient,
  type WorkerLike,
  type WorkerRequestMessage,
  type WorkerResponseMessage,
} from "./pyodideClient";

class MockWorker implements WorkerLike {
  terminated = false;
  posted: WorkerRequestMessage[] = [];
  private readonly messageListeners = new Set<
    (event: MessageEvent | ErrorEvent) => void
  >();
  private readonly errorListeners = new Set<
    (event: MessageEvent | ErrorEvent) => void
  >();

  constructor(
    private readonly onPost?: (msg: WorkerRequestMessage, self: MockWorker) => void
  ) {}

  postMessage(message: unknown): void {
    const req = message as WorkerRequestMessage;
    this.posted.push(req);
    this.onPost?.(req, this);
  }

  terminate(): void {
    this.terminated = true;
  }

  addEventListener(
    type: "message" | "error",
    listener: (event: MessageEvent | ErrorEvent) => void
  ): void {
    if (type === "message") {
      this.messageListeners.add(listener);
    } else {
      this.errorListeners.add(listener);
    }
  }

  removeEventListener(
    type: "message" | "error",
    listener: (event: MessageEvent | ErrorEvent) => void
  ): void {
    if (type === "message") {
      this.messageListeners.delete(listener);
    } else {
      this.errorListeners.delete(listener);
    }
  }

  emitMessage(payload: WorkerResponseMessage): void {
    const event = { data: payload } as MessageEvent<WorkerResponseMessage>;
    for (const listener of this.messageListeners) {
      listener(event);
    }
  }
}

describe("PyodideEngineClient", () => {
  it("initializes once, resolves solve responses and passes baseUrl", async () => {
    const workers: MockWorker[] = [];
    const client = new PyodideEngineClient({
      baseUrl: "/Calculadora-/",
      createWorker: () => {
        const w = new MockWorker((msg, self) => {
          if (msg.action === "init") {
            self.emitMessage({ id: msg.id, kind: "result", rawJson: "{}" });
          }
          if (msg.action === "solve") {
            self.emitMessage({
              id: msg.id,
              kind: "result",
              rawJson: JSON.stringify({
                schema_version: 1,
                ok: true,
                data: {
                  response_id: "r1",
                  status: "success",
                  normalized_input: "x^2",
                  calculation: {
                    status: "SUCCESS",
                    primary_result: {
                      label: "Derivada",
                      value: { canonical_text: "2*x", latex: "2 x" },
                    },
                    related_results: [],
                  },
                  procedure: { status: "success", coverage: "complete", steps: [] },
                  verification: "Verificado",
                  warnings: [],
                  error: null,
                  structured_error: null,
                  graph_data: [],
                },
              }),
            });
          }
        });
        workers.push(w);
        return w;
      },
    });

    const res = await client.solve({
      expression: "x^2",
      module_id: "derivatives",
      parameters: { variable: "x", order: 1 },
    });

    expect(workers).toHaveLength(1);
    expect(workers[0].posted[0].baseUrl).toBe("/Calculadora-/");
    expect(res.status).toBe("success");
    expect(res.calculation?.primary_result?.value.canonical_text).toBe("2*x");
  });

  it("cancels hung calculations by terminating worker and recovers on next solve", async () => {
    const workers: MockWorker[] = [];
    const client = new PyodideEngineClient({
      createWorker: () => {
        const idx = workers.length;
        const w = new MockWorker((msg, self) => {
          if (msg.action === "init") {
            self.emitMessage({ id: msg.id, kind: "result", rawJson: "{}" });
            return;
          }
          if (msg.action === "solve" && idx === 1) {
            self.emitMessage({
              id: msg.id,
              kind: "result",
              rawJson: JSON.stringify({
                schema_version: 1,
                ok: true,
                data: {
                  response_id: "r2",
                  status: "success",
                  normalized_input: "2+2",
                  calculation: null,
                  procedure: null,
                  verification: null,
                  warnings: [],
                  error: null,
                  structured_error: null,
                  graph_data: [],
                },
              }),
            });
          }
        });
        workers.push(w);
        return w;
      },
    });

    await client.init();
    const pendingSolve = client.solve({
      expression: "integrate(sin(x^3))",
      module_id: "integrals",
    });
    client.cancel();

    const cancelled = await pendingSolve;
    expect(cancelled.status).toBe("cancelled");
    expect(workers[0].terminated).toBe(true);

    const recovered = await client.solve({
      expression: "2+2",
      module_id: "derivatives",
    });
    expect(workers).toHaveLength(2);
    expect(recovered.status).toBe("success");
  });

  it("returns timeout status and terminates worker when exceeding timeoutMs", async () => {
    vi.useFakeTimers();
    try {
      const workers: MockWorker[] = [];
      const client = new PyodideEngineClient({
        createWorker: () => {
          const w = new MockWorker((msg, self) => {
            if (msg.action === "init") {
              self.emitMessage({ id: msg.id, kind: "result", rawJson: "{}" });
            }
          });
          workers.push(w);
          return w;
        },
      });

      await client.init();
      const solvePromise = client.solve(
        { expression: "heavy", module_id: "integrals" },
        50
      );
      await vi.advanceTimersByTimeAsync(60);
      const result = await solvePromise;

      expect(result.status).toBe("timeout");
      expect(workers[0].terminated).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });
});
