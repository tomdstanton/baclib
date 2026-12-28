//! Contiguous integer label compaction.

/// Remap arbitrary signed integer labels to contiguous `0..k` IDs in first-appearance order.
pub(crate) fn compact_labels_core(labels: &[i32]) -> (Vec<i32>, usize) {
    let n = labels.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut min_l = labels[0];
    let mut max_l = labels[0];
    for &v in &labels[1..] {
        if v < min_l {
            min_l = v;
        }
        if v > max_l {
            max_l = v;
        }
    }
    let span = (i64::from(max_l) - i64::from(min_l) + 1) as usize;
    let mut out = vec![0i32; n];
    if span <= 4 * n + 256 {
        let mut remap = vec![-1i32; span];
        let mut next_id = 0i32;
        for (i, &old_v) in labels.iter().enumerate() {
            let idx = (i64::from(old_v) - i64::from(min_l)) as usize;
            let mut cid = remap[idx];
            if cid < 0 {
                cid = next_id;
                remap[idx] = cid;
                next_id += 1;
            }
            out[i] = cid;
        }
        (out, next_id as usize)
    } else {
        let mut remap = std::collections::HashMap::with_capacity(n);
        let mut next_id = 0i32;
        for (i, &old_v) in labels.iter().enumerate() {
            let cid = *remap.entry(old_v).or_insert_with(|| {
                let c = next_id;
                next_id += 1;
                c
            });
            out[i] = cid;
        }
        (out, next_id as usize)
    }
}
