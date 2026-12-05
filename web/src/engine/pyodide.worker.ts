import type {
  WorkerRequestMessage,
  WorkerResponseMessage,
} from "./pyodideClient";

const PYODIDE_VERSION = "0.27.5";
const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

interface PyodideProxyFn {
  (arg?: string): string;
}

interface PyodideInstance {
  loadPackage(packages: string | string[]): Promise<void>;
  unpackArchive(buffer: ArrayBuffer, format: string): void;
  runPythonAsync(code: string): Promise<unknown>;
  pyimport(name: string): {
    catalog_json: PyodideProxyFn;
    solve_json: PyodideProxyFn;
    preview_latex_json: PyodideProxyFn;
    build_graph_json: PyodideProxyFn;
    evaluate_table_json: PyodideProxyFn;
  };
}

let bridge: ReturnType<PyodideInstance["pyimport"]> | null = null;
let initInFlight: Promise<void> | null = null;

function post(msg: WorkerResponseMessage): void {
  self.postMessage(msg);
}

function resolveBundleUrl(baseUrl: string): string {
  const normalized = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const resolved = new URL(`${normalized}math-core.zip`, self.location.origin);
  if (resolved.origin !== self.location.origin) {
    throw new Error("Origen de paquete matemático no permitido.");
  }
  return resolved.toString();
}

async function ensureInitialized(baseUrl: string): Promise<void> {
  if (bridge) {
    return;
  }
  if (initInFlight) {
    return initInFlight;
  }

  initInFlight = (async () => {
    post({
      kind: "status",
      message: "Descargando runtime Python WebAssembly (Pyodide)...",
    });

    const pyodideModule = (await import(
      /* @vite-ignore */ `${PYODIDE_INDEX_URL}pyodide.mjs`
    )) as {
      loadPyodide: (config: { indexURL: string }) => Promise<PyodideInstance>;
    };

    const pyodide = await pyodideModule.loadPyodide({
      indexURL: PYODIDE_INDEX_URL,
    });

    post({
      kind: "status",
      message: "Cargando SymPy y NumPy exactos...",
    });

    const bundleUrl = resolveBundleUrl(baseUrl);
    const [, bundleRes] = await Promise.all([
      pyodide.loadPackage(["sympy", "numpy"]),
      fetch(bundleUrl),
    ]);

    if (!bundleRes.ok) {
      throw new Error(
        `No se pudo descargar math-core.zip (${bundleRes.status}) desde ${bundleUrl}`
      );
    }

    post({
      kind: "status",
      message: "Inicializando motor simbólico de Calculadoras...",
    });

    const archiveBuffer = await bundleRes.arrayBuffer();
    pyodide.unpackArchive(archiveBuffer, "zip");

    await pyodide.runPythonAsync(
      "import sys\nif '.' not in sys.path:\n    sys.path.insert(0, '.')"
    );

    bridge = pyodide.pyimport("src.web_bridge");
  })();

  try {
    await initInFlight;
  } catch (err) {
    initInFlight = null;
    throw err;
  }
}

self.addEventListener("message", async (event: MessageEvent<WorkerRequestMessage>) => {
  const req = event.data;
  if (!req || !req.id) {
    return;
  }

  try {
    if (req.action === "init") {
      await ensureInitialized(req.baseUrl ?? "/");
      post({ id: req.id, kind: "result", rawJson: '{"ok":true}' });
      return;
    }

    if (!bridge) {
      throw new Error("El motor Pyodide aún no está inicializado.");
    }

    let rawJson: string;
    switch (req.action) {
      case "catalog":
        rawJson = bridge.catalog_json();
        break;
      case "solve":
        rawJson = bridge.solve_json(req.payload ?? "{}");
        break;
      case "preview":
        rawJson = bridge.preview_latex_json(req.payload ?? "{}");
        break;
      case "graph":
        rawJson = bridge.build_graph_json(req.payload ?? "{}");
        break;
      case "table":
        rawJson = bridge.evaluate_table_json(req.payload ?? "{}");
        break;
      default:
        throw new Error(`Acción desconocida en el worker: ${String(req.action)}`);
    }

    post({ id: req.id, kind: "result", rawJson });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Error desconocido en Pyodide Worker.";
    post({ id: req.id, kind: "error", error: message });
  }
});
