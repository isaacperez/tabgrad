import type { ExecutableProgram, LoweredComputation, ProgramProvenance } from "./executable-program.js";

// These are logical metadata budgets, independent of engine object overhead.
// Each owner can keep a small working set, including several deep definitions.
export const PROGRAM_ENTRY_LIMIT = 16;
export const PROGRAM_BYTE_LIMIT = 2 * 1024 * 1024;

export interface RetainedProgram {
  readonly program: ExecutableProgram;
  readonly bytes: number;
}

// Structured clones can carry extra fields. Never retain a payload hidden in
// a copied record. Shapes, input vectors and scalar words are already rebuilt
// from validated numeric elements by ExecutableProgram.
const computationFields = {
  kind: true, output: true, inputs: true, provenance: true, alphaBits: true, matrixFlags: true,
  reduction: true, selectionAxis: true, comparisonScalar: true,
} satisfies Record<keyof LoweredComputation, true>;

function provenanceBytes(provenance: ProgramProvenance): number {
  if (typeof provenance.operation !== "string" || typeof provenance.source !== "string"
    || Object.keys(provenance).length !== 2) return Infinity;
  return 2 * (provenance.operation.length + provenance.source.length);
}

/** Charge fixed record fields, numeric vector elements and UTF-16 text. */
export function programDefinitionBytes(program: ExecutableProgram): number {
  let bytes = 8 * 3 + 2 * program.domain.length;
  for (const value of program.values) {
    if (Object.keys(value).length !== 8) return Infinity;
    // Includes both use counts and the reconstructed element count.
    bytes += 8 * (11 + value.shape.length) + provenanceBytes(value.provenance)
      + 2 * (value.dtype.length + value.layout.length + value.device.length + value.source.length);
  }
  for (const computation of program.computations) {
    if (Object.keys(computation).some(key => !Object.hasOwn(computationFields, key))) return Infinity;
    bytes += 8 * (10 + computation.inputs.length + (computation.comparisonScalar?.length ?? 0))
      + provenanceBytes(computation.provenance) + 2 * computation.kind.length;
  }
  return bytes;
}

/** Entries are ordered oldest first. Admission never displaces a hit for an oversized miss. */
export function retainProgram<T extends RetainedProgram>(entries: T[], entry: T): boolean {
  if (!(entry.bytes <= PROGRAM_BYTE_LIMIT)) return false;
  let bytes = entry.bytes;
  for (const current of entries) bytes += current.bytes;
  while (entries.length >= PROGRAM_ENTRY_LIMIT || bytes > PROGRAM_BYTE_LIMIT) {
    bytes -= entries.shift()!.bytes;
  }
  entries.push(entry);
  return true;
}
