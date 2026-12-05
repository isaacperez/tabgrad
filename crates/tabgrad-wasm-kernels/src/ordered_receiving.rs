const LANES: usize = 4;

fn cascade(count: usize, read: impl Fn(usize) -> f32) -> f32 {
    let bits = usize::BITS - count.saturating_sub(1).leading_zeros();
    let power = (bits / 4).max(4);
    let span = 1 << power;
    let mut levels = [0.0_f32; 4];
    let mut position = 0;
    while position + span <= count {
        for offset in 0..span {
            levels[0] += read(position + offset);
        }
        position += span;
        for level in 1..4 {
            levels[level] += levels[level - 1];
            levels[level - 1] = 0.0;
            if (position >> (power as usize * level)) & (span - 1) != 0 {
                break;
            }
        }
    }
    for index in position..count {
        levels[0] += read(index);
    }
    ((levels[0] + levels[1]) + levels[2]) + levels[3]
}

fn row(count: usize, read: impl Fn(usize) -> f32) -> f32 {
    let blocks = count / 4;
    let mut value = cascade(blocks, |index| read(index * 4));
    for index in blocks * 4..count {
        value += read(index);
    }
    for lane in 1..4 {
        value += cascade(blocks, |index| read(index * 4 + lane));
    }
    value
}

/// One component of the pinned contiguous PyTorch CPU reduction. Compact
/// loads pair two halves only when there is a single coalesced reduced axis.
pub(crate) fn component(
    count: usize,
    inner_stride: usize,
    grouped_column: bool,
    compact: bool,
    read: impl Fn(usize) -> f32,
) -> f32 {
    let width = if compact { 2 * LANES } else { LANES };
    if inner_stride != 1 || count < width {
        return if grouped_column {
            cascade(count, read)
        } else {
            row(count, read)
        };
    }
    let blocks = count / width;
    let mut value = 0.0;
    for index in blocks * width..count {
        value += read(index);
    }
    for lane in 0..LANES {
        value += row(blocks, |block| {
            let index = block * width + lane;
            if compact {
                read(index) + read(index + LANES)
            } else {
                read(index)
            }
        });
    }
    value
}

pub(crate) fn grouped_column(column: usize, width: usize, compact: bool) -> bool {
    let vector_width = if compact { 2 * LANES } else { LANES };
    let block = if width >= vector_width { LANES * 4 } else { 4 };
    column < width / block * block
}
