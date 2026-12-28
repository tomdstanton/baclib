//! Canonical indel left-alignment for packed CIGAR streams.

use super::*;

#[inline(always)]
fn aligned_q_base(
    q_seq: &[u8],
    qs: usize,
    qe: usize,
    q_strand: i8,
    q_rel: usize,
    comp_lut: &[u8; 256],
) -> u8 {
    if q_strand < 0 {
        comp_lut[q_seq[qe - 1 - q_rel] as usize]
    } else {
        q_seq[qs + q_rel]
    }
}

#[inline]
fn push_rle_pair(stack: &mut Vec<(u32, u32)>, len: u32, op: u32) {
    if len == 0 {
        return;
    }
    if let Some(last) = stack.last_mut()
        && last.1 == op
    {
        last.0 = last.0.saturating_add(len).min(MAX_CIGAR_LEN);
        return;
    }
    stack.push((len.min(MAX_CIGAR_LEN), op));
}

pub fn left_normalize_cigar_into(
    q_seq: &[u8],
    qs: usize,
    qe: usize,
    q_strand: i8,
    t_seq: &[u8],
    ts: usize,
    te: usize,
    comp_lut: &[u8; 256],
    ops_in: &[u32],
    stack: &mut Vec<(u32, u32)>,
    ops_out: &mut Vec<u32>,
) {
    ops_out.clear();
    if ops_in.is_empty() {
        return;
    }
    if ops_in.len() == 1 && step_len(ops_in[0]) == 0 {
        ops_out.push(ops_in[0]);
        return;
    }
    let qe_b = qe.min(q_seq.len());
    let te_b = te.min(t_seq.len());
    if qe_b <= qs || te_b <= ts {
        for &w in ops_in {
            push_coalesced(ops_out, step_len(w), step_op(w));
        }
        return;
    }
    let q_span = qe_b - qs;
    let t_span = te_b - ts;
    let t_sub = &t_seq[ts..te_b];

    let mut aln_q = 0usize;
    let mut clip_q = 0usize;
    for &w in ops_in {
        let ln = step_len(w) as usize;
        match step_op(w) {
            OP_M | OP_I | OP_EQ | OP_X => aln_q += ln,
            OP_S => clip_q += ln,
            _ => {}
        }
    }
    let s_advances_q = clip_q > 0 && aln_q + clip_q == q_span;

    stack.clear();
    let mut q_cur = 0usize;
    let mut t_cur = 0usize;

    for &w in ops_in {
        let ln = step_len(w);
        if ln == 0 {
            continue;
        }
        let op = step_op(w);
        let ln_u = ln as usize;
        match op {
            OP_D => {
                let mut d_start = t_cur;
                let mut d_len = ln_u;
                if let Some(&(prev_l, OP_D)) = stack.last() {
                    let pl = prev_l as usize;
                    d_start = d_start.saturating_sub(pl);
                    d_len += pl;
                    stack.pop();
                }
                let mut q_pos = q_cur;
                let mut moved = 0u32;
                let mut m_op = OP_EQ;
                while let Some(&(ml, mop)) = stack.last() {
                    if (mop != OP_EQ && mop != OP_M) || q_pos == 0 || d_start == 0 {
                        break;
                    }
                    if ml == 1 && stack.len() >= 2 && stack[stack.len() - 2].1 == OP_D {
                        break;
                    }
                    if q_pos > q_span || d_start + d_len > t_span {
                        break;
                    }
                    let qb = aligned_q_base(q_seq, qs, qe_b, q_strand, q_pos - 1, comp_lut);
                    let tb_l = t_sub[d_start - 1];
                    let tb_r = t_sub[d_start + d_len - 1];
                    if !qb.eq_ignore_ascii_case(&tb_l) || !tb_l.eq_ignore_ascii_case(&tb_r) {
                        break;
                    }
                    m_op = mop;
                    if ml == 1 {
                        stack.pop();
                    } else if let Some(last) = stack.last_mut() {
                        last.0 -= 1;
                    }
                    q_pos -= 1;
                    d_start -= 1;
                    moved += 1;
                }
                push_rle_pair(stack, d_len.min(MAX_CIGAR_LEN as usize) as u32, OP_D);
                push_rle_pair(stack, moved, m_op);
                t_cur += ln_u;
            }
            OP_I => {
                let mut i_start = q_cur;
                let mut i_len = ln_u;
                if let Some(&(prev_l, OP_I)) = stack.last() {
                    let pl = prev_l as usize;
                    i_start = i_start.saturating_sub(pl);
                    i_len += pl;
                    stack.pop();
                }
                let mut t_pos = t_cur;
                let mut moved = 0u32;
                let mut m_op = OP_EQ;
                while let Some(&(ml, mop)) = stack.last() {
                    if (mop != OP_EQ && mop != OP_M) || i_start == 0 || t_pos == 0 {
                        break;
                    }
                    if ml == 1 && stack.len() >= 2 && stack[stack.len() - 2].1 == OP_I {
                        break;
                    }
                    if i_start + i_len > q_span || t_pos > t_span {
                        break;
                    }
                    let qb_l = aligned_q_base(q_seq, qs, qe_b, q_strand, i_start - 1, comp_lut);
                    let tb_l = t_sub[t_pos - 1];
                    let qb_r =
                        aligned_q_base(q_seq, qs, qe_b, q_strand, i_start + i_len - 1, comp_lut);
                    if !qb_l.eq_ignore_ascii_case(&tb_l) || !tb_l.eq_ignore_ascii_case(&qb_r) {
                        break;
                    }
                    m_op = mop;
                    if ml == 1 {
                        stack.pop();
                    } else if let Some(last) = stack.last_mut() {
                        last.0 -= 1;
                    }
                    i_start -= 1;
                    t_pos -= 1;
                    moved += 1;
                }
                push_rle_pair(stack, i_len.min(MAX_CIGAR_LEN as usize) as u32, OP_I);
                push_rle_pair(stack, moved, m_op);
                q_cur += ln_u;
            }
            OP_M | OP_EQ | OP_X => {
                push_rle_pair(stack, ln, op);
                q_cur += ln_u;
                t_cur += ln_u;
            }
            OP_S => {
                push_rle_pair(stack, ln, op);
                if s_advances_q {
                    q_cur += ln_u;
                }
            }
            _ => {
                push_rle_pair(stack, ln, op);
                if (op as usize) < 9 && CONSUMES_TARGET[op as usize] {
                    t_cur += ln_u;
                }
            }
        }
    }

    ops_out.reserve(stack.len());
    for &(ln, op) in stack.iter() {
        push_coalesced(ops_out, ln, op);
    }
}
