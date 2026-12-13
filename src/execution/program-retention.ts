import type { ExecutableProgram, ProgramProvenance } from "./executable-program.js";

// These are logical metadata budgets, independent of engine object overhead.
// Each owner can keep a small working set, including several deep definitions.
export const PROGRAM_ENTRY_LIMIT = 16;
export const PROGRAM_BYTE_LIMIT = 2 * 1024 * 1024;

export interface RetainedProgram {
  readonly program: ExecutableProgram;
  readonly bytes: number;
}

function provenanceBytes(provenance: ProgramProvenance): number {
  return 2 * (provenance.operation.length + provenance.source.length);
}

/** Charge fixed record fields, numeric vector elements and UTF-16 text. */
export function programDefinitionBytes(program: ExecutableProgram): number {
  let bytes = 8 * 3 + 2 * program.domain.length;
  for (const value of program.values) {
    // Includes both use counts and the reconstructed element count.
    bytes += 8 * (11 + value.shape.length) + provenanceBytes(value.provenance)
      + 2 * (value.dtype.length + value.layout.length + value.device.length + value.source.length);
  }
  for (const computation of program.computations) {
    bytes += 8 * (10 + computation.inputs.length + (computation.comparisonScalar?.length ?? 0))
      + provenanceBytes(computation.provenance) + 2 * computation.kind.length;
  }
  return bytes;
}

/** Entries are ordered oldest first. Admission never displaces a hit for an oversized miss. */
export function retainProgram<T extends RetainedProgram>(entries: T[], entry: T): boolean {
  if (entry.bytes > PROGRAM_BYTE_LIMIT) return false;
  let bytes = entry.bytes;
  for (const current of entries) bytes += current.bytes;
  while (entries.length >= PROGRAM_ENTRY_LIMIT || bytes > PROGRAM_BYTE_LIMIT) {
    bytes -= entries.shift()!.bytes;
  }
  entries.push(entry);
  return true;
}
