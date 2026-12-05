import type { invocationEntry } from "../linear-dispatch.js";

/** Independent lowest-level cascade blocks followed by the original association. */
export const ORDERED_RECEIVING_BLOCKS_SOURCE = `
struct Sequence {
  base: u32,
  stride: u32,
  pair: u32,
}

struct ReceivingRows {
  terms: u32,
  length: u32,
  streams: u32,
  power: u32,
  span: u32,
  base: u32,
  stride: u32,
  width: u32,
}

fn term_start() -> u32 { return 4u + 2u * geometry[2]; }

fn component_count() -> u32 {
  let length = geometry[term_start() + 2u * (geometry[3] - 1u)];
  return geometry[1] / length;
}

fn receiving_rows(group: u32, outer: u32, native_width: u32) -> ReceivingRows {
  let group_rank = geometry[2];
  let term_rank = geometry[3];
  let start = term_start();
  let last = start + 2u * (term_rank - 1u);
  let terms = geometry[last];
  let stride = geometry[last + 1u];
  let base = project(group, 4u, group_rank) + project(outer, start, term_rank - 1u);
  let width = select(4u, native_width, term_rank == 1u);
  var streams = 4u;
  var rows = terms / 4u;
  if stride == 1u {
    streams = 16u;
    rows = (terms / width) / 4u;
  } else if term_rank == 1u {
    let columns = geometry[start - 2u];
    let block = select(4u, 16u, columns >= width);
    if group % columns < columns / block * block {
      streams = 1u;
      rows = terms;
    }
  }
  let power = cascade_power(rows);
  return ReceivingRows(terms, rows, streams, power, 1u << power, base, stride, width);
}

fn sequence(rows: ReceivingRows, stream: u32) -> Sequence {
  if rows.streams == 16u {
    return Sequence(rows.base + stream / 4u + (stream % 4u) * rows.width, 4u * rows.width, rows.width - 4u);
  }
  if rows.streams == 1u { return Sequence(rows.base, rows.stride, 0u); }
  return Sequence(rows.base + stream * rows.stride, 4u * rows.stride, 0u);
}

fn slots_per_group() -> u32 { return geometry[4u + 2u * (geometry[2] + geometry[3])]; }
`;

export function orderedReceivingBlocks(width: number, entry: ReturnType<typeof invocationEntry>): string {
  return `${entry.signature}
  let index = ${entry.index};
  let group_slots = slots_per_group();
  let group = index / group_slots;
  if group >= geometry[0] { return; }
  let component_slots = group_slots / component_count();
  let rows = receiving_rows(group, (index % group_slots) / component_slots, ${width}u);
  if component_slots == 1u {
    output[index] = component(rows.base, rows.stride, rows.terms, false, rows.width);
    return;
  }
  let blocks = rows.length / rows.span;
  let slot = index % component_slots;
  if slot >= blocks * rows.streams { return; }
  let input_row = sequence(rows, slot / blocks);
  let start = (slot % blocks) * rows.span;
  var partial = 0u;
  for (var i = start; i < start + rows.span; i++) {
    partial = add_binary32(partial, load_pair(input_row.base + i * input_row.stride, input_row.pair));
  }
  output[index] = partial;
}
`;
}

export function orderedReceivingFinish(width: number): string {
  return `
fn finish_row(rows: ReceivingRows, stream: u32, group_base: u32) -> u32 {
  let blocks = rows.length / rows.span;
  let base = group_base + stream * blocks;
  var levels: array<u32, 4>;
  for (var block = 0u; block < blocks; block++) {
    levels[1] = add_binary32(levels[1], partials[base + block]);
    let seen = block + 1u;
    for (var level = 2u; level < 4u; level++) {
      if ((seen >> (rows.power * (level - 2u))) & (rows.span - 1u)) != 0u { break; }
      levels[level] = add_binary32(levels[level], levels[level - 1u]);
      levels[level - 1u] = 0u;
    }
  }
  let input_row = sequence(rows, stream);
  for (var i = blocks * rows.span; i < rows.length; i++) {
    levels[0] = add_binary32(levels[0], load_pair(input_row.base + i * input_row.stride, input_row.pair));
  }
  return add_binary32(add_binary32(add_binary32(levels[0], levels[1]), levels[2]), levels[3]);
}

fn finish_component(rows: ReceivingRows, base: u32) -> u32 {
  let terms = rows.terms;
  if rows.streams == 1u { return finish_row(rows, 0u, base); }
  if rows.streams == 4u {
    var result = finish_row(rows, 0u, base);
    for (var i = rows.length * 4u; i < terms; i++) {
      result = add_binary32(result, load_value(rows.base + i * rows.stride));
    }
    for (var row_index = 1u; row_index < 4u; row_index++) {
      result = add_binary32(result, finish_row(rows, row_index, base));
    }
    return result;
  }
  let blocks = terms / rows.width;
  var total = 0u;
  for (var i = blocks * rows.width; i < terms; i++) {
    total = add_binary32(total, load_value(rows.base + i));
  }
  for (var lane = 0u; lane < 4u; lane++) {
    var part = finish_row(rows, 4u * lane, base);
    for (var i = rows.length * 4u; i < blocks; i++) {
      part = add_binary32(part, load_pair(rows.base + lane + i * rows.width, rows.width - 4u));
    }
    for (var row_index = 1u; row_index < 4u; row_index++) {
      part = add_binary32(part, finish_row(rows, 4u * lane + row_index, base));
    }
    total = add_binary32(total, part);
  }
  return total;
}

fn receive(group: u32) -> u32 {
  let group_slots = slots_per_group();
  let count = component_count();
  let component_slots = group_slots / count;
  let base = group * group_slots;
  var total = 0u;
  for (var outer = 0u; outer < count; outer++) {
    let offset = base + outer * component_slots;
    if component_slots == 1u { total = add_binary32(total, partials[offset]); }
    else { total = add_binary32(total, finish_component(receiving_rows(group, outer, ${width}u), offset)); }
  }
  return total;
}
`;
}
