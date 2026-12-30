//! Rayon-parallel typed tabular parsers (`bl_tabular_parse` and `bl_tabular_parse_grid`).

use crate::io::tabular::{
    TABULAR_KIND_BOOL, TABULAR_KIND_F32, TABULAR_KIND_F64, TABULAR_KIND_FIXED_BYTES,
    TABULAR_KIND_I8, TABULAR_KIND_I16, TABULAR_KIND_I32, TABULAR_KIND_I64,
    TABULAR_KIND_RAGGED_BYTES, TABULAR_KIND_SPANS, TABULAR_KIND_U8, TABULAR_KIND_U16,
    TABULAR_KIND_U32, TABULAR_KIND_U64,
};
use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

/// Parse flags synchronized with `NativeIO.TABULAR_PARSE_*` in `src/baclib/_native/io.py`.
pub const TABULAR_PARSE_PREFIX: u8 = 1 << 0;
pub const TABULAR_PARSE_OPTIONAL: u8 = 1 << 1;
pub const TABULAR_PARSE_TRACK_PRESENT: u8 = 1 << 2;
pub const TABULAR_PARSE_UPPER: u8 = 1 << 3;
pub const TABULAR_PARSE_FIRST_TOKEN: u8 = 1 << 4;

pub const TABULAR_STATUS_OK: u8 = 0;
pub const TABULAR_STATUS_MIN_COLS: u8 = 1;
pub const TABULAR_STATUS_PARSE_ERR: u8 = 2;

/// C-ABI column extraction descriptor passed to `bl_tabular_parse`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlTabularParseSpec {
    pub kind: u8,
    pub flags: u8,
    pub _pad: [u8; 2],
    pub col_idx: u32,
    pub prefix_ptr: *const u8,
    pub prefix_len: usize,
    pub default_i64: i64,
    pub default_f64: f64,
}

/// C-ABI decoded column output populated by `bl_tabular_parse`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlTabularParsedCol {
    pub data: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub present: BlBuf,
    pub stride: usize,
}

impl BlTabularParsedCol {
    #[inline]
    const fn empty() -> Self {
        Self {
            data: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            present: BlBuf::empty::<u8>(),
            stride: 0,
        }
    }
}

/// C-ABI output for `bl_tabular_parse_grid`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlTabularGridResult {
    pub status: u8,
    pub n_rows: usize,
    pub n_cols: usize,
    pub header_stride: usize,
    pub row_id_stride: usize,
    pub val_stride: usize,
    pub headers: BlBuf,
    pub row_ids: BlBuf,
    pub values: BlBuf,
}

impl BlTabularGridResult {
    #[inline]
    const fn empty() -> Self {
        Self {
            status: TABULAR_STATUS_OK,
            n_rows: 0,
            n_cols: 0,
            header_stride: 1,
            row_id_stride: 1,
            val_stride: 1,
            headers: BlBuf::empty::<u8>(),
            row_ids: BlBuf::empty::<u8>(),
            values: BlBuf::empty::<u8>(),
        }
    }
}

struct OwnedSpec<'a> {
    kind: u8,
    is_prefix: bool,
    optional: bool,
    track_present: bool,
    upper: bool,
    first_token: bool,
    col_idx: usize,
    prefix: &'a [u8],
    default_i64: i64,
    default_f64: f64,
}

enum ChunkCol {
    Bool(Vec<u8>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    FixedBytes(Vec<(usize, usize)>, usize),
    RaggedBytes(Vec<u8>, Vec<i32>),
    Spans(Vec<i32>, Vec<i32>),
}

impl ChunkCol {
    fn with_capacity(kind: u8, cap: usize) -> Self {
        match kind {
            TABULAR_KIND_BOOL => Self::Bool(Vec::with_capacity(cap)),
            TABULAR_KIND_I8 => Self::I8(Vec::with_capacity(cap)),
            TABULAR_KIND_I16 => Self::I16(Vec::with_capacity(cap)),
            TABULAR_KIND_I32 => Self::I32(Vec::with_capacity(cap)),
            TABULAR_KIND_I64 => Self::I64(Vec::with_capacity(cap)),
            TABULAR_KIND_U8 => Self::U8(Vec::with_capacity(cap)),
            TABULAR_KIND_U16 => Self::U16(Vec::with_capacity(cap)),
            TABULAR_KIND_U32 => Self::U32(Vec::with_capacity(cap)),
            TABULAR_KIND_U64 => Self::U64(Vec::with_capacity(cap)),
            TABULAR_KIND_F32 => Self::F32(Vec::with_capacity(cap)),
            TABULAR_KIND_F64 => Self::F64(Vec::with_capacity(cap)),
            TABULAR_KIND_FIXED_BYTES => Self::FixedBytes(Vec::with_capacity(cap), 0),
            TABULAR_KIND_RAGGED_BYTES => {
                Self::RaggedBytes(Vec::with_capacity(cap * 8), Vec::with_capacity(cap))
            }
            TABULAR_KIND_SPANS => Self::Spans(Vec::with_capacity(cap), Vec::with_capacity(cap)),
            _ => Self::FixedBytes(Vec::with_capacity(cap), 0),
        }
    }
}

#[inline]
fn trim_span(data: &[u8], mut s: usize, mut e: usize) -> (usize, usize) {
    while s < e && matches!(data[s], b' ' | b'\t' | b'\r') {
        s += 1;
    }
    while e > s && matches!(data[e - 1], b' ' | b'\t' | b'\r') {
        e -= 1;
    }
    (s, e)
}

#[inline]
fn is_blank(line: &[u8]) -> bool {
    line.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r'))
}

#[inline]
fn matches_any_prefix(line: &[u8], prefixes: &[&[u8]]) -> bool {
    if prefixes.is_empty() {
        return false;
    }
    let mut s = 0usize;
    while s < line.len() && matches!(line[s], b' ' | b'\t') {
        s += 1;
    }
    let trimmed = &line[s..];
    prefixes.iter().any(|p| trimmed.starts_with(p))
}

fn collect_line_spans(
    data: &[u8],
    comments: &[&[u8]],
    skip_header: bool,
    max_rows: usize,
) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    let mut skipped_header = !skip_header;
    let n = data.len();
    while start < n {
        let mut end = start;
        while end < n && data[end] != b'\n' {
            end += 1;
        }
        let line_end = if end > start && data[end - 1] == b'\r' {
            end - 1
        } else {
            end
        };
        let line = &data[start..line_end];
        if !is_blank(line) && !matches_any_prefix(line, comments) {
            if !skipped_header {
                skipped_header = true;
            } else {
                spans.push((start, line_end));
                if max_rows > 0 && spans.len() >= max_rows {
                    break;
                }
            }
        }
        start = end + 1;
    }
    spans
}

#[inline]
fn split_fields(
    data: &[u8],
    line_start: usize,
    line_end: usize,
    sep: u8,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    let mut pos = line_start;
    for i in line_start..line_end {
        if data[i] == sep {
            out.push((pos, i));
            pos = i + 1;
        }
    }
    out.push((pos, line_end));
}

#[inline]
fn slice_first_token(tok: &[u8]) -> &[u8] {
    let mut end = tok.len();
    for (i, &b) in tok.iter().enumerate() {
        if b == b';' || b == b',' {
            end = i;
            break;
        }
    }
    let mut s = 0usize;
    while s < end && matches!(tok[s], b' ' | b'\t') {
        s += 1;
    }
    while end > s && matches!(tok[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    &tok[s..end]
}

#[inline]
fn is_missing_token(tok: &[u8]) -> bool {
    tok.is_empty()
        || tok == b"."
        || tok.eq_ignore_ascii_case(b"na")
        || tok.eq_ignore_ascii_case(b"nan")
}

#[inline]
fn parse_bool_bytes(tok: &[u8]) -> Option<u8> {
    if tok.eq_ignore_ascii_case(b"true")
        || tok == b"1"
        || tok.eq_ignore_ascii_case(b"t")
        || tok.eq_ignore_ascii_case(b"yes")
    {
        Some(1)
    } else if tok.eq_ignore_ascii_case(b"false")
        || tok == b"0"
        || tok.eq_ignore_ascii_case(b"f")
        || tok.eq_ignore_ascii_case(b"no")
    {
        Some(0)
    } else {
        None
    }
}

#[inline]
fn parse_i64_token(tok: &[u8]) -> Option<i64> {
    let s = core::str::from_utf8(tok).ok()?;
    if let Ok(v) = s.parse::<i64>() {
        return Some(v);
    }
    let f = s.parse::<f64>().ok()?;
    if f.is_finite() { Some(f as i64) } else { None }
}

#[inline]
fn parse_u64_token(tok: &[u8]) -> Option<u64> {
    let s = core::str::from_utf8(tok).ok()?;
    s.parse::<u64>().ok()
}

#[inline]
fn parse_f64_token(tok: &[u8]) -> Option<f64> {
    let s = core::str::from_utf8(tok).ok()?;
    s.parse::<f64>().ok()
}

#[inline]
fn copy_bytes_matrix(data: &[u8], spans: &[(usize, usize)], stride: usize, upper: bool) -> BlBuf {
    let n = spans.len();
    let mut mat = vec![0u8; n.saturating_mul(stride)];
    for (row, &(s, e)) in spans.iter().enumerate() {
        let len = (e - s).min(stride);
        if len > 0 {
            let dst = &mut mat[row * stride..row * stride + len];
            if upper {
                for (d, &b) in dst.iter_mut().zip(&data[s..s + len]) {
                    *d = b.to_ascii_uppercase();
                }
            } else {
                dst.copy_from_slice(&data[s..s + len]);
            }
        }
    }
    BlBuf::from_vec(mat)
}

#[inline]
fn push_spec_cell(
    data: &[u8],
    spec: &OwnedSpec<'_>,
    fields: &[(usize, usize)],
    col: &mut ChunkCol,
    pres: &mut Vec<u8>,
) -> bool {
    let matched: Option<(usize, usize)> = if spec.is_prefix {
        let mut found = None;
        for &(fs, fe) in fields.get(spec.col_idx..).unwrap_or(&[]) {
            let (ts, te) = trim_span(data, fs, fe);
            if data[ts..te].starts_with(spec.prefix) {
                found = Some((ts + spec.prefix.len(), te));
                break;
            }
        }
        found
    } else if spec.col_idx < fields.len() {
        let (fs, fe) = fields[spec.col_idx];
        Some(trim_span(data, fs, fe))
    } else {
        None
    };

    let (is_pres, span) = match matched {
        Some((s, e)) if s < e => (true, (s, e)),
        Some((s, e)) => (false, (s, e)),
        None => {
            if !spec.optional && !spec.is_prefix {
                return false;
            }
            (false, (0, 0))
        }
    };
    if spec.track_present {
        pres.push(u8::from(is_pres));
    }
    let raw_tok = &data[span.0..span.1];
    let num_tok = if spec.first_token {
        slice_first_token(raw_tok)
    } else {
        raw_tok
    };

    match col {
        ChunkCol::Bool(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(u8::from(spec.default_i64 != 0));
            } else if let Some(b) = parse_bool_bytes(num_tok) {
                v.push(b);
            } else if spec.optional {
                v.push(u8::from(spec.default_i64 != 0));
            } else {
                return false;
            }
        }
        ChunkCol::I8(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as i8);
            } else if let Some(x) = parse_i64_token(num_tok) {
                v.push(x as i8);
            } else if spec.optional {
                v.push(spec.default_i64 as i8);
            } else {
                return false;
            }
        }
        ChunkCol::I16(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as i16);
            } else if let Some(x) = parse_i64_token(num_tok) {
                v.push(x as i16);
            } else if spec.optional {
                v.push(spec.default_i64 as i16);
            } else {
                return false;
            }
        }
        ChunkCol::I32(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as i32);
            } else if let Some(x) = parse_i64_token(num_tok) {
                v.push(x as i32);
            } else if spec.optional {
                v.push(spec.default_i64 as i32);
            } else {
                return false;
            }
        }
        ChunkCol::I64(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64);
            } else if let Some(x) = parse_i64_token(num_tok) {
                v.push(x);
            } else if spec.optional {
                v.push(spec.default_i64);
            } else {
                return false;
            }
        }
        ChunkCol::U8(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as u8);
            } else if let Some(x) = parse_u64_token(num_tok) {
                v.push(x as u8);
            } else if spec.optional {
                v.push(spec.default_i64 as u8);
            } else {
                return false;
            }
        }
        ChunkCol::U16(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as u16);
            } else if let Some(x) = parse_u64_token(num_tok) {
                v.push(x as u16);
            } else if spec.optional {
                v.push(spec.default_i64 as u16);
            } else {
                return false;
            }
        }
        ChunkCol::U32(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as u32);
            } else if let Some(x) = parse_u64_token(num_tok) {
                v.push(x as u32);
            } else if spec.optional {
                v.push(spec.default_i64 as u32);
            } else {
                return false;
            }
        }
        ChunkCol::U64(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_i64 as u64);
            } else if let Some(x) = parse_u64_token(num_tok) {
                v.push(x);
            } else if spec.optional {
                v.push(spec.default_i64 as u64);
            } else {
                return false;
            }
        }
        ChunkCol::F32(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_f64 as f32);
            } else if let Some(x) = parse_f64_token(num_tok) {
                v.push(x as f32);
            } else if spec.optional {
                v.push(spec.default_f64 as f32);
            } else {
                return false;
            }
        }
        ChunkCol::F64(v) => {
            if !is_pres || (spec.optional && is_missing_token(num_tok)) {
                v.push(spec.default_f64);
            } else if let Some(x) = parse_f64_token(num_tok) {
                v.push(x);
            } else if spec.optional {
                v.push(spec.default_f64);
            } else {
                return false;
            }
        }
        ChunkCol::FixedBytes(spans, max_len) => {
            if is_pres {
                let len = span.1 - span.0;
                if len > *max_len {
                    *max_len = len;
                }
                spans.push(span);
            } else {
                spans.push((0, 0));
            }
        }
        ChunkCol::RaggedBytes(buf, lens) => {
            if is_pres {
                let before = buf.len();
                if spec.upper {
                    for &b in raw_tok {
                        if !matches!(b, b' ' | b'\t' | b'\r') {
                            buf.push(b.to_ascii_uppercase());
                        }
                    }
                } else {
                    buf.extend_from_slice(raw_tok);
                }
                lens.push((buf.len() - before) as i32);
            } else {
                lens.push(0);
            }
        }
        ChunkCol::Spans(starts, ends) => {
            if is_pres && span.1 <= i32::MAX as usize {
                starts.push(span.0 as i32);
                ends.push(span.1 as i32);
            } else {
                starts.push(0);
                ends.push(0);
            }
        }
    }
    true
}

macro_rules! merge_prim_col {
    ($chunks:expr, $ci:expr, $variant:ident, $n:expr) => {{
        let mut out = Vec::with_capacity($n);
        for (_, cols, _) in $chunks.iter() {
            if let ChunkCol::$variant(v) = &cols[$ci] {
                out.extend_from_slice(v);
            }
        }
        BlBuf::from_vec(out)
    }};
}

/// Parse typed positional and prefix-tag columns in parallel via Rayon.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_tabular_parse(
    data_ptr: *const u8,
    data_len: usize,
    sep: u8,
    skip_header: u8,
    min_cols: usize,
    max_rows: usize,
    comments_ptr: *const u8,
    comments_len: usize,
    specs_ptr: *const BlTabularParseSpec,
    n_specs: usize,
    out_cols_ptr: *mut BlTabularParsedCol,
    out_n_rows: *mut usize,
) -> u8 {
    if out_n_rows.is_null() {
        return TABULAR_STATUS_PARSE_ERR;
    }
    unsafe {
        *out_n_rows = 0;
    }
    if n_specs > 0 && (specs_ptr.is_null() || out_cols_ptr.is_null()) {
        return TABULAR_STATUS_PARSE_ERR;
    }
    let out_cols = if n_specs > 0 {
        let s = unsafe { std::slice::from_raw_parts_mut(out_cols_ptr, n_specs) };
        for c in s.iter_mut() {
            *c = BlTabularParsedCol::empty();
        }
        s
    } else {
        &mut []
    };
    if data_len == 0 || data_ptr.is_null() {
        return TABULAR_STATUS_OK;
    }
    let data = unsafe { slice_or_empty(data_ptr, data_len) };
    let comment_buf = unsafe { slice_or_empty(comments_ptr, comments_len) };
    let comments: Vec<&[u8]> = comment_buf
        .split(|&b| b == b'\n')
        .filter(|p| !p.is_empty())
        .collect();

    let lines = collect_line_spans(data, &comments, skip_header != 0, max_rows);
    let n_rows = lines.len();
    if n_rows == 0 {
        return TABULAR_STATUS_OK;
    }
    unsafe {
        *out_n_rows = n_rows;
    }
    if n_specs == 0 {
        return TABULAR_STATUS_OK;
    }

    let raw_specs = unsafe { std::slice::from_raw_parts(specs_ptr, n_specs) };
    let specs: Vec<OwnedSpec<'_>> = raw_specs
        .iter()
        .map(|s| OwnedSpec {
            kind: s.kind,
            is_prefix: (s.flags & TABULAR_PARSE_PREFIX) != 0,
            optional: (s.flags & TABULAR_PARSE_OPTIONAL) != 0,
            track_present: (s.flags & TABULAR_PARSE_TRACK_PRESENT) != 0,
            upper: (s.flags & TABULAR_PARSE_UPPER) != 0,
            first_token: (s.flags & TABULAR_PARSE_FIRST_TOKEN) != 0,
            col_idx: s.col_idx as usize,
            prefix: unsafe { slice_or_empty(s.prefix_ptr, s.prefix_len) },
            default_i64: s.default_i64,
            default_f64: s.default_f64,
        })
        .collect();

    let chunks = parallel_map_chunks(n_rows, 2048, |s, e| {
        let count = e - s;
        let mut cols: Vec<ChunkCol> = specs
            .iter()
            .map(|sp| ChunkCol::with_capacity(sp.kind, count))
            .collect();
        let mut pres: Vec<Vec<u8>> = specs
            .iter()
            .map(|sp| {
                if sp.track_present {
                    Vec::with_capacity(count)
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut fields: Vec<(usize, usize)> = Vec::with_capacity(16);
        for &(ls, le) in &lines[s..e] {
            split_fields(data, ls, le, sep, &mut fields);
            if fields.len() < min_cols {
                return (TABULAR_STATUS_MIN_COLS, Vec::new(), Vec::new());
            }
            for ci in 0..specs.len() {
                if !push_spec_cell(data, &specs[ci], &fields, &mut cols[ci], &mut pres[ci]) {
                    return (TABULAR_STATUS_PARSE_ERR, Vec::new(), Vec::new());
                }
            }
        }
        (TABULAR_STATUS_OK, cols, pres)
    });

    for &(st, _, _) in &chunks {
        if st != TABULAR_STATUS_OK {
            unsafe {
                *out_n_rows = 0;
            }
            return st;
        }
    }

    for ci in 0..n_specs {
        let sp = &specs[ci];
        let mut out = BlTabularParsedCol::empty();
        if sp.track_present {
            let mut p_all = Vec::with_capacity(n_rows);
            for (_, _, pres) in &chunks {
                p_all.extend_from_slice(&pres[ci]);
            }
            out.present = BlBuf::from_vec(p_all);
        }
        match sp.kind {
            TABULAR_KIND_BOOL => out.data = merge_prim_col!(chunks, ci, Bool, n_rows),
            TABULAR_KIND_I8 => out.data = merge_prim_col!(chunks, ci, I8, n_rows),
            TABULAR_KIND_I16 => out.data = merge_prim_col!(chunks, ci, I16, n_rows),
            TABULAR_KIND_I32 => out.data = merge_prim_col!(chunks, ci, I32, n_rows),
            TABULAR_KIND_I64 => out.data = merge_prim_col!(chunks, ci, I64, n_rows),
            TABULAR_KIND_U8 => out.data = merge_prim_col!(chunks, ci, U8, n_rows),
            TABULAR_KIND_U16 => out.data = merge_prim_col!(chunks, ci, U16, n_rows),
            TABULAR_KIND_U32 => out.data = merge_prim_col!(chunks, ci, U32, n_rows),
            TABULAR_KIND_U64 => out.data = merge_prim_col!(chunks, ci, U64, n_rows),
            TABULAR_KIND_F32 => out.data = merge_prim_col!(chunks, ci, F32, n_rows),
            TABULAR_KIND_F64 => out.data = merge_prim_col!(chunks, ci, F64, n_rows),
            TABULAR_KIND_FIXED_BYTES => {
                let mut max_len = 0usize;
                let mut all_spans = Vec::with_capacity(n_rows);
                for (_, cols, _) in &chunks {
                    if let ChunkCol::FixedBytes(sp_vec, ml) = &cols[ci] {
                        max_len = max_len.max(*ml);
                        all_spans.extend_from_slice(sp_vec);
                    }
                }
                let stride = max_len.max(1);
                out.stride = stride;
                out.data = copy_bytes_matrix(data, &all_spans, stride, sp.upper);
            }
            TABULAR_KIND_RAGGED_BYTES => {
                let mut tot_bytes = 0usize;
                for (_, cols, _) in &chunks {
                    if let ChunkCol::RaggedBytes(buf, _) = &cols[ci] {
                        tot_bytes += buf.len();
                    }
                }
                let mut tape = Vec::with_capacity(tot_bytes);
                let mut offs = Vec::with_capacity(n_rows);
                let mut lens = Vec::with_capacity(n_rows);
                let mut cur = 0i32;
                for (_, cols, _) in &chunks {
                    if let ChunkCol::RaggedBytes(buf, c_lens) = &cols[ci] {
                        tape.extend_from_slice(buf);
                        for &ln in c_lens {
                            offs.push(cur);
                            lens.push(ln);
                            cur = cur.saturating_add(ln.max(0));
                        }
                    }
                }
                out.data = BlBuf::from_vec(tape);
                out.offsets = BlBuf::from_vec(offs);
                out.lengths = BlBuf::from_vec(lens);
            }
            TABULAR_KIND_SPANS => {
                let mut starts = Vec::with_capacity(n_rows);
                let mut ends = Vec::with_capacity(n_rows);
                for (_, cols, _) in &chunks {
                    if let ChunkCol::Spans(st_v, en_v) = &cols[ci] {
                        starts.extend_from_slice(st_v);
                        ends.extend_from_slice(en_v);
                    }
                }
                out.offsets = BlBuf::from_vec(starts);
                out.lengths = BlBuf::from_vec(ends);
            }
            _ => {}
        }
        out_cols[ci] = out;
    }
    TABULAR_STATUS_OK
}

/// Parse a rectangular delimited 2D byte or float64 grid in parallel via Rayon.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_tabular_parse_grid(
    data_ptr: *const u8,
    data_len: usize,
    sep: u8,
    comment_prefix: u8,
    has_header: u8,
    has_row_ids: u8,
    as_float: u8,
    out: *mut BlTabularGridResult,
) {
    if out.is_null() {
        return;
    }
    unsafe {
        *out = BlTabularGridResult::empty();
    }
    if data_len == 0 || data_ptr.is_null() {
        return;
    }
    let data = unsafe { slice_or_empty(data_ptr, data_len) };
    let comment_arr = [comment_prefix];
    let comments: [&[u8]; 1] = [&comment_arr[..]];
    let comment_slice: &[&[u8]] = if comment_prefix != 0 {
        &comments[..]
    } else {
        &[]
    };
    let all_lines = collect_line_spans(data, comment_slice, false, 0);
    if all_lines.is_empty() {
        return;
    }

    let with_hdr = has_header != 0;
    let with_rids = has_row_ids != 0;
    let col_start = usize::from(with_rids);
    let mut tmp_fields: Vec<(usize, usize)> = Vec::new();
    split_fields(data, all_lines[0].0, all_lines[0].1, sep, &mut tmp_fields);
    let n_cols = tmp_fields.len().saturating_sub(col_start);

    let (hdr_buf, hdr_stride) = if with_hdr && n_cols > 0 {
        let mut hdr_spans = Vec::with_capacity(n_cols);
        let mut max_h = 0usize;
        for &(fs, fe) in &tmp_fields[col_start..] {
            let (ts, te) = trim_span(data, fs, fe);
            max_h = max_h.max(te - ts);
            hdr_spans.push((ts, te));
        }
        let stride = max_h.max(1);
        (copy_bytes_matrix(data, &hdr_spans, stride, false), stride)
    } else {
        (BlBuf::empty::<u8>(), 1)
    };

    let data_lines = if with_hdr {
        &all_lines[1..]
    } else {
        &all_lines[..]
    };
    if data_lines.is_empty() {
        unsafe {
            *out = BlTabularGridResult {
                status: TABULAR_STATUS_OK,
                n_rows: 0,
                n_cols,
                header_stride: hdr_stride,
                row_id_stride: 1,
                val_stride: 1,
                headers: hdr_buf,
                row_ids: BlBuf::empty::<u8>(),
                values: BlBuf::empty::<u8>(),
            };
        }
        return;
    }

    if as_float != 0 {
        let chunks = parallel_map_chunks(data_lines.len(), 512, |s, e| {
            let mut rids = Vec::with_capacity(e - s);
            let mut vals = Vec::with_capacity((e - s).saturating_mul(n_cols));
            let mut max_rid = 0usize;
            let mut fields: Vec<(usize, usize)> = Vec::with_capacity(n_cols + col_start);
            for &(ls, le) in &data_lines[s..e] {
                split_fields(data, ls, le, sep, &mut fields);
                if with_rids {
                    if fields.is_empty() {
                        continue;
                    }
                    let (rs, re) = trim_span(data, fields[0].0, fields[0].1);
                    if rs == re {
                        continue;
                    }
                    max_rid = max_rid.max(re - rs);
                    rids.push((rs, re));
                }
                for c in 0..n_cols {
                    let v = if col_start + c < fields.len() {
                        let (fs, fe) = fields[col_start + c];
                        let (ts, te) = trim_span(data, fs, fe);
                        let tok = &data[ts..te];
                        if is_missing_token(tok) {
                            f64::NAN
                        } else {
                            parse_f64_token(tok).unwrap_or(f64::NAN)
                        }
                    } else {
                        f64::NAN
                    };
                    vals.push(v);
                }
            }
            (rids, vals, max_rid)
        });
        let total_rows: usize = if with_rids {
            chunks.iter().map(|(r, _, _)| r.len()).sum()
        } else {
            data_lines.len()
        };
        let mut max_rid = 0usize;
        let mut all_rids = Vec::with_capacity(if with_rids { total_rows } else { 0 });
        let mut all_vals = Vec::with_capacity(total_rows.saturating_mul(n_cols));
        for (r, v, mr) in chunks {
            max_rid = max_rid.max(mr);
            all_rids.extend_from_slice(&r);
            all_vals.extend_from_slice(&v);
        }
        let rid_stride = max_rid.max(1);
        let rid_buf = if with_rids {
            copy_bytes_matrix(data, &all_rids, rid_stride, false)
        } else {
            BlBuf::empty::<u8>()
        };
        unsafe {
            *out = BlTabularGridResult {
                status: TABULAR_STATUS_OK,
                n_rows: total_rows,
                n_cols,
                header_stride: hdr_stride,
                row_id_stride: rid_stride,
                val_stride: 0,
                headers: hdr_buf,
                row_ids: rid_buf,
                values: BlBuf::from_vec(all_vals),
            };
        }
        return;
    }

    let chunks = parallel_map_chunks(data_lines.len(), 512, |s, e| {
        let mut rids = Vec::with_capacity(e - s);
        let mut vals = Vec::with_capacity((e - s).saturating_mul(n_cols));
        let mut max_rid = 0usize;
        let mut max_val = 0usize;
        let mut fields: Vec<(usize, usize)> = Vec::with_capacity(n_cols + col_start);
        for &(ls, le) in &data_lines[s..e] {
            split_fields(data, ls, le, sep, &mut fields);
            if with_rids {
                if fields.is_empty() {
                    continue;
                }
                let (rs, re) = trim_span(data, fields[0].0, fields[0].1);
                if rs == re {
                    continue;
                }
                max_rid = max_rid.max(re - rs);
                rids.push((rs, re));
            }
            for c in 0..n_cols {
                if col_start + c < fields.len() {
                    let (fs, fe) = fields[col_start + c];
                    let (ts, te) = trim_span(data, fs, fe);
                    max_val = max_val.max(te - ts);
                    vals.push((ts, te));
                } else {
                    vals.push((0, 0));
                }
            }
        }
        (rids, vals, max_rid, max_val)
    });

    let total_rows: usize = if with_rids {
        chunks.iter().map(|(r, _, _, _)| r.len()).sum()
    } else {
        data_lines.len()
    };
    let mut max_rid = 0usize;
    let mut max_val = 0usize;
    let mut all_rids = Vec::with_capacity(if with_rids { total_rows } else { 0 });
    let mut all_vals = Vec::with_capacity(total_rows.saturating_mul(n_cols));
    for (r, v, mr, mv) in chunks {
        max_rid = max_rid.max(mr);
        max_val = max_val.max(mv);
        all_rids.extend_from_slice(&r);
        all_vals.extend_from_slice(&v);
    }
    let rid_stride = max_rid.max(1);
    let val_stride = max_val.max(1);
    let rid_buf = if with_rids {
        copy_bytes_matrix(data, &all_rids, rid_stride, false)
    } else {
        BlBuf::empty::<u8>()
    };
    let val_buf = copy_bytes_matrix(data, &all_vals, val_stride, false);
    unsafe {
        *out = BlTabularGridResult {
            status: TABULAR_STATUS_OK,
            n_rows: total_rows,
            n_cols,
            header_stride: hdr_stride,
            row_id_stride: rid_stride,
            val_stride,
            headers: hdr_buf,
            row_ids: rid_buf,
            values: val_buf,
        };
    }
}
