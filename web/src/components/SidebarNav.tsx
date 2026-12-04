import { useEffect, useState, type ReactNode } from "react";
import { GRAPHING_MODULE_ID } from "../data/modulesCatalog";
import type { CatalogModule } from "../engine/types";
import {
  IconCalculus,
  IconChevron,
  IconGeometry3D,
  IconHistory,
  IconMatrix,
  IconSidebarToggle,
  IconSigmaMark,
  IconTools,
  IconVector,
} from "./Icons";

export interface NavCategoryDef {
  id: string;
  label: string;
  icon: ReactNode;
  items: Array<{ id: string; label: string }>;
}

interface SidebarNavProps {
  modules: CatalogModule[];
  activeId: string;
  historyCount: number;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelectModule: (id: string) => void;
  onOpenHistory: () => void;
}

const CATEGORY_MAP: Array<{
  id: string;
  label: string;
  icon: ReactNode;
  moduleIds: string[];
}> = [
  {
    id: "calculus",
    label: "Cálculo y álgebra",
    icon: <IconCalculus size={17} />,
    moduleIds: ["derivatives", "integrals", "equations", "multivariable"],
  },
  {
    id: "matrices_graphing",
    label: "Matrices y gráficas",
    icon: <IconMatrix size={17} />,
    moduleIds: ["matrices", GRAPHING_MODULE_ID],
  },
  {
    id: "vectorial",
    label: "Cálculo vectorial",
    icon: <IconVector size={17} />,
    moduleIds: [
      "vectors",
      "vector_functions",
      "multivariable_analysis",
      "multiple_integrals",
      "vector_fields",
      "surface_integrals",
      "differential_forms",
      "vector_calculus",
    ],
  },
  {
    id: "geometry3d",
    label: "Geometría 3D",
    icon: <IconGeometry3D size={17} />,
    moduleIds: [
      "analytic_geometry_3d",
      "coordinates",
      "quadrics",
      "geometry",
      "analytic_geometry",
    ],
  },
  {
    id: "tools",
    label: "Herramientas",
    icon: <IconTools size={17} />,
    moduleIds: ["definite_integrals", "ode", "discrete"],
  },
];

export function findCategoryForModule(moduleId: string): string {
  const found = CATEGORY_MAP.find((cat) => cat.moduleIds.includes(moduleId));
  return found?.label ?? "Cálculo y álgebra";
}

export function isSpatial3DModule(moduleId: string): boolean {
  return [
    "vectors",
    "analytic_geometry_3d",
    "coordinates",
    "quadrics",
    "vector_functions",
    "multivariable_analysis",
    "multiple_integrals",
    "vector_fields",
    "surface_integrals",
    "differential_forms",
    "vector_calculus",
  ].includes(moduleId);
}

export function SidebarNav({
  modules,
  activeId,
  historyCount,
  collapsed,
  onToggleCollapse,
  onSelectModule,
  onOpenHistory,
}: SidebarNavProps) {
  const byId = new Map(modules.map((m) => [m.id, m]));

  const categories: NavCategoryDef[] = CATEGORY_MAP.map((cat) => ({
    id: cat.id,
    label: cat.label,
    icon: cat.icon,
    items: cat.moduleIds
      .map((id) => {
        if (id === GRAPHING_MODULE_ID) {
          return { id, label: "Graficadora 2D/3D" };
        }
        const mod = byId.get(id);
        return mod ? { id: mod.id, label: mod.navigation } : null;
      })
      .filter((item): item is { id: string; label: string } => item !== null),
  }));

  const activeCategoryId =
    categories.find((cat) => cat.items.some((item) => item.id === activeId))?.id ??
    "calculus";

  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({
    calculus: true,
    matrices_graphing: true,
    vectorial: false,
    geometry3d: false,
    tools: false,
  });

  useEffect(() => {
    setOpenGroups((prev) =>
      prev[activeCategoryId] ? prev : { ...prev, [activeCategoryId]: true }
    );
  }, [activeCategoryId]);

  const toggleGroup = (catId: string, firstItemId?: string) => {
    if (collapsed) {
      onToggleCollapse();
      setOpenGroups((prev) => ({ ...prev, [catId]: true }));
      if (firstItemId) {
        onSelectModule(firstItemId);
      }
      return;
    }
    setOpenGroups((prev) => ({ ...prev, [catId]: !prev[catId] }));
  };

  return (
    <aside
      className={`nav-rail ${collapsed ? "is-collapsed" : ""}`}
      aria-label="Navegación principal"
    >
      <div className="nav-brand-row">
        <div className="nav-brand-mark" aria-hidden="true">
          <IconSigmaMark size={18} />
        </div>
        {!collapsed && (
          <div className="nav-brand-copy">
            <span className="nav-brand-name">Calculadoras</span>
            <span className="nav-brand-sub">Suite simbólica · 22 módulos</span>
          </div>
        )}
        <button
          type="button"
          className="nav-collapse-btn"
          onClick={onToggleCollapse}
          aria-label={collapsed ? "Expandir barra lateral" : "Contraer barra lateral"}
          title={collapsed ? "Expandir navegación" : "Contraer navegación"}
        >
          <IconSidebarToggle size={16} />
        </button>
      </div>

      <nav className="nav-groups" aria-label="Categorías matemáticas">
        {categories.map((cat) => {
          const isGroupActive = cat.id === activeCategoryId;
          const isOpen = !collapsed && Boolean(openGroups[cat.id]);
          return (
            <div key={cat.id} className="nav-group">
              <button
                type="button"
                className={`nav-group-trigger ${isGroupActive ? "is-active-group" : ""}`}
                aria-expanded={collapsed ? undefined : isOpen}
                title={collapsed ? cat.label : undefined}
                onClick={() => toggleGroup(cat.id, cat.items[0]?.id)}
              >
                <span className="nav-group-icon">{cat.icon}</span>
                {!collapsed && (
                  <>
                    <span className="nav-group-label">{cat.label}</span>
                    <span className="nav-group-count">{cat.items.length}</span>
                    <span className={`nav-chevron ${isOpen ? "is-open" : ""}`}>
                      <IconChevron size={14} />
                    </span>
                  </>
                )}
              </button>

              {isOpen && (
                <ul className="nav-sublist">
                  {cat.items.map((item) => (
                    <li key={item.id}>
                      <button
                        type="button"
                        className="nav-item-btn"
                        aria-current={item.id === activeId ? "page" : undefined}
                        onClick={() => onSelectModule(item.id)}
                      >
                        <span className="nav-item-dot" aria-hidden="true" />
                        <span className="nav-item-text">{item.label}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          );
        })}
      </nav>

      <div className="nav-footer">
        <button
          type="button"
          className="nav-group-trigger nav-history-trigger"
          onClick={onOpenHistory}
          title={collapsed ? `Historial (${historyCount})` : undefined}
        >
          <span className="nav-group-icon">
            <IconHistory size={17} />
          </span>
          {!collapsed && (
            <>
              <span className="nav-group-label">Historial</span>
              <span className="nav-pill-count">{historyCount}</span>
            </>
          )}
        </button>
      </div>
    </aside>
  );
}
