const comparisonsPerBatch = 128;
const comparisonsPerRow = { pairs: 1, scalars: 2, integer_rounding: 2 };

export function planComparisonBatches(reference, language) {
  const batches = [];
  for (const [family, comparisons] of Object.entries(comparisonsPerRow)) {
    if (family === "scalars" && language === "javascript") continue;
    const rows = reference?.[family];
    if (!Array.isArray(rows) || rows.length === 0) throw new Error(`Missing comparison rows for ${family}.`);
    const batchSize = comparisonsPerBatch / comparisons;
    for (let start = 0; start < rows.length; start += batchSize) {
      const end = Math.min(start + batchSize, rows.length);
      batches.push({ id: `${family}:${start}`, family, start, end, checks: (end - start) * comparisons });
    }
  }
  return batches;
}

export function selectComparisonBatch(reference, language, id) {
  const batch = planComparisonBatches(reference, language).find(candidate => candidate.id === id);
  if (!batch) throw new Error(`Unknown ${language} comparison batch: ${id}.`);
  const rows = { pairs: [], scalars: [], integer_rounding: [] };
  rows[batch.family] = reference[batch.family].slice(batch.start, batch.end);
  return { rows, checks: batch.checks };
}
