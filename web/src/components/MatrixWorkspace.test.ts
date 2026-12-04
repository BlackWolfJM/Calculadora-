import { describe, expect, it } from "vitest";
import { INITIAL_MODULES } from "../data/modulesCatalog";
import {
  parseMatrixCanonical,
  serializeMatrixGrid,
} from "./MatrixWorkspace";

describe("MatrixWorkspace helpers and catalog completeness", () => {
  it("serializes matrix grids to canonical bracket syntax with empty cells as 0", () => {
    expect(
      serializeMatrixGrid([
        ["2", " 1/3 "],
        ["", "-1"],
      ])
    ).toBe("[[2, 1/3], [0, -1]]");
  });

  it("parses canonical matrix strings back to grids including nested parentheses", () => {
    expect(parseMatrixCanonical("[[1, 2], [3, 4]]")).toEqual([
      ["1", "2"],
      ["3", "4"],
    ]);
    expect(parseMatrixCanonical("[[sqrt(2), 1/2], [0, a + 1]]")).toEqual([
      ["sqrt(2)", "1/2"],
      ["0", "a + 1"],
    ]);
    expect(parseMatrixCanonical("Sin solución")).toBeNull();
  });

  it("includes all 21 backend math modules (full vectorial suite) and 26 matrix ops", () => {
    expect(INITIAL_MODULES).toHaveLength(21);
    const ids = new Set(INITIAL_MODULES.map((m) => m.id));
    for (const id of [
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
    ]) {
      expect(ids.has(id)).toBe(true);
    }
    const matrices = INITIAL_MODULES.find((m) => m.id === "matrices");
    expect(matrices?.operations).toHaveLength(26);
  });
});
