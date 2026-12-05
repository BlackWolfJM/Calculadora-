import { useEffect, useMemo, useState } from "react";
import { MathTex } from "./MathTex";

export interface HistoryRecord {
  id: string;
  timestamp: string;
  moduleId: string;
  moduleTitle: string;
  operationId: string;
  expression: string;
  resultLatex: string;
  resultText: string;
  parameters: Record<string, unknown>;
}

const STORAGE_KEY = "calculadoras_web_history_v1";
const MAX_HISTORY = 60;

function isValidHistoryRecord(item: unknown): item is HistoryRecord {
  if (!item || typeof item !== "object" || Array.isArray(item)) {
    return false;
  }
  const rec = item as Record<string, unknown>;
  return (
    typeof rec.id === "string" &&
    typeof rec.timestamp === "string" &&
    typeof rec.moduleId === "string" &&
    typeof rec.moduleTitle === "string" &&
    typeof rec.operationId === "string" &&
    typeof rec.expression === "string" &&
    typeof rec.resultLatex === "string" &&
    typeof rec.resultText === "string" &&
    typeof rec.parameters === "object" &&
    rec.parameters !== null &&
    !Array.isArray(rec.parameters)
  );
}

export function loadHistory(): HistoryRecord[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isValidHistoryRecord).slice(0, MAX_HISTORY);
  } catch {
    return [];
  }
}

export function saveHistory(records: HistoryRecord[]): void {
  try {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify(records.slice(0, MAX_HISTORY))
    );
  } catch {
    // Quota excedida o modo privado estricto
  }
}

interface HistoryDrawerProps {
  records: HistoryRecord[];
  onSelect: (record: HistoryRecord) => void;
  onDelete: (id: string) => void;
  onClear: () => void;
  onClose: () => void;
}

export function HistoryDrawer({
  records,
  onSelect,
  onDelete,
  onClear,
  onClose,
}: HistoryDrawerProps) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const raf = requestAnimationFrame(() => setOpen(true));
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return records;
    return records.filter(
      (item) =>
        item.expression.toLowerCase().includes(q) ||
        item.moduleTitle.toLowerCase().includes(q) ||
        item.resultText.toLowerCase().includes(q)
    );
  }, [records, query]);

  return (
    <div
      className="drawer-backdrop"
      data-open={open}
      role="dialog"
      aria-modal="true"
      aria-label="Historial de cálculos"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel">
        <div className="drawer-header">
          <h3>Historial local ({records.length})</h3>
          <div className="drawer-header-actions">
            {records.length > 0 && (
              <button type="button" className="btn btn-sm btn-danger" onClick={onClear}>
                Vaciar
              </button>
            )}
            <button type="button" className="btn btn-sm" onClick={onClose}>
              Cerrar
            </button>
          </div>
        </div>

        <label htmlFor="history-search" className="sr-only">
          Buscar en el historial
        </label>
        <input
          id="history-search"
          name="history-search"
          type="search"
          autoComplete="off"
          spellCheck={false}
          className="expression-input"
          placeholder="Buscar por módulo, expresión o resultado…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />

        {filtered.length === 0 ? (
          <p className="preview-muted">
            {records.length === 0
              ? "Todavía no hay cálculos guardados en este navegador."
              : "No hay coincidencias para tu búsqueda."}
          </p>
        ) : (
          <ul className="history-list">
            {filtered.map((item) => (
              <li key={item.id} className="history-item">
                <div className="history-meta">
                  <span className="step-badge">{item.moduleTitle}</span>
                  <span className="history-time">{item.timestamp}</span>
                </div>
                <code className="history-expr">{item.expression}</code>
                {item.resultLatex && (
                  <div className="history-latex">
                    <MathTex latex={item.resultLatex} />
                  </div>
                )}
                <div className="history-actions">
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    onClick={() => onSelect(item)}
                  >
                    Cargar
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onDelete(item.id)}
                  >
                    Eliminar
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
