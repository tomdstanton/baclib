//! Shared feature-key ontology (`FK_*`) and `BlAnnotatedParseResult` SoA packers for GFF3 and GenBank.

use crate::soa::buf::BlBuf;

pub const FK_UNKNOWN: u8 = 0;
pub const FK_CDS: u8 = 1;
pub const FK_GENE: u8 = 2;
pub const FK_TRNA: u8 = 3;
pub const FK_RRNA: u8 = 4;
pub const FK_TMRNA: u8 = 5;
pub const FK_NCRNA: u8 = 6;
pub const FK_MISC_RNA: u8 = 7;
pub const FK_REGULATORY: u8 = 8;
pub const FK_REPEAT_REGION: u8 = 9;
pub const FK_MOBILE_ELEMENT: u8 = 10;
pub const FK_IS_ELEMENT: u8 = 11;
pub const FK_MISC_FEATURE: u8 = 12;
pub const FK_SOURCE: u8 = 13;
pub const FK_REGION: u8 = 14;
pub const FK_BGC: u8 = 15;

pub(crate) const FEATURE_KEY_NAMES: [&[u8]; 16] = [
    b"unknown",
    b"CDS",
    b"gene",
    b"tRNA",
    b"rRNA",
    b"tmRNA",
    b"ncRNA",
    b"misc_RNA",
    b"regulatory",
    b"repeat_region",
    b"mobile_element",
    b"IS_element",
    b"misc_feature",
    b"source",
    b"region",
    b"biosynthetic_gene_cluster",
];

#[repr(C)]
pub struct BlAnnotatedParseResult {
    pub status: u8,
    pub n_seqs: usize,
    pub max_seq_id: usize,
    pub seq_ids: BlBuf,
    pub seqs: BlBuf,
    pub seq_offsets: BlBuf,
    pub seq_lengths: BlBuf,
    pub circular: BlBuf,
    pub rec_feat_offsets: BlBuf,
    pub rec_feat_lengths: BlBuf,
    pub n_features: usize,
    pub feat_keys: BlBuf,
    pub starts: BlBuf,
    pub ends: BlBuf,
    pub strands: BlBuf,
    pub feat_qual_offsets: BlBuf,
    pub feat_qual_lengths: BlBuf,
    pub n_quals: usize,
    pub max_qual_key: usize,
    pub qual_keys: BlBuf,
    pub qual_values: BlBuf,
    pub qual_val_offsets: BlBuf,
    pub qual_val_lengths: BlBuf,
}

impl BlAnnotatedParseResult {
    pub(crate) const fn empty(status: u8) -> Self {
        Self {
            status,
            n_seqs: 0,
            max_seq_id: 1,
            seq_ids: BlBuf::empty::<u8>(),
            seqs: BlBuf::empty::<u8>(),
            seq_offsets: BlBuf::empty::<i32>(),
            seq_lengths: BlBuf::empty::<i32>(),
            circular: BlBuf::empty::<u8>(),
            rec_feat_offsets: BlBuf::empty::<i32>(),
            rec_feat_lengths: BlBuf::empty::<i32>(),
            n_features: 0,
            feat_keys: BlBuf::empty::<u8>(),
            starts: BlBuf::empty::<i32>(),
            ends: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
            feat_qual_offsets: BlBuf::empty::<i32>(),
            feat_qual_lengths: BlBuf::empty::<i32>(),
            n_quals: 0,
            max_qual_key: 1,
            qual_keys: BlBuf::empty::<u8>(),
            qual_values: BlBuf::empty::<u8>(),
            qual_val_offsets: BlBuf::empty::<i32>(),
            qual_val_lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct RawFeat {
    pub key: u8,
    pub start: i32,
    pub end: i32,
    pub strand: i8,
    pub quals: Vec<(Vec<u8>, Vec<u8>)>,
}

pub(crate) struct RawRecord {
    pub id: Vec<u8>,
    pub seq: Vec<u8>,
    pub circular: bool,
    pub feats: Vec<RawFeat>,
}

#[inline]
pub(crate) fn trim_ascii_ws(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

pub(crate) fn resolve_feature_key(raw: &[u8], genbank_extra: bool) -> u8 {
    let trimmed = trim_ascii_ws(raw);
    if trimmed.is_empty() || trimmed.len() > 32 {
        return FK_UNKNOWN;
    }
    let mut norm = [0u8; 32];
    for (i, &b) in trimmed.iter().enumerate() {
        norm[i] = match b {
            b'-' | b' ' => b'_',
            b'a'..=b'z' => b - 32,
            _ => b,
        };
    }
    match &norm[..trimmed.len()] {
        b"CDS" => FK_CDS,
        b"GENE" => FK_GENE,
        b"TRNA" => FK_TRNA,
        b"RRNA" => FK_RRNA,
        b"TMRNA" => FK_TMRNA,
        b"NCRNA" => FK_NCRNA,
        b"MISC_RNA" => FK_MISC_RNA,
        b"REGULATORY" => FK_REGULATORY,
        b"REPEAT_REGION" => FK_REPEAT_REGION,
        b"MOBILE_ELEMENT" => FK_MOBILE_ELEMENT,
        b"IS_ELEMENT" => FK_IS_ELEMENT,
        b"MISC_FEATURE" => FK_MISC_FEATURE,
        b"SOURCE" => FK_SOURCE,
        b"REGION" => FK_REGION,
        b"BIOSYNTHETIC_GENE_CLUSTER" => FK_BGC,
        b"REP_ORIGIN" | b"ORIC" | b"ORIT" | b"PROMOTER" | b"RBS" if genbank_extra => FK_REGULATORY,
        _ => FK_UNKNOWN,
    }
}

pub(crate) fn pack_records_into_result(records: Vec<RawRecord>) -> BlAnnotatedParseResult {
    let n_seqs = records.len();
    let mut n_features = 0usize;
    let mut n_quals = 0usize;
    let mut tot_seq_bytes = 0usize;
    let mut tot_qual_val_bytes = 0usize;
    let mut max_seq_id = 1usize;
    let mut max_qual_key = 1usize;

    for rec in &records {
        max_seq_id = max_seq_id.max(rec.id.len());
        tot_seq_bytes += rec.seq.len();
        n_features += rec.feats.len();
        for f in &rec.feats {
            n_quals += f.quals.len();
            for (qk, qv) in &f.quals {
                max_qual_key = max_qual_key.max(qk.len());
                tot_qual_val_bytes += qv.len();
            }
        }
    }

    let mut seq_ids = vec![0u8; n_seqs * max_seq_id];
    let mut seqs = Vec::with_capacity(tot_seq_bytes);
    let mut seq_offsets = Vec::with_capacity(n_seqs);
    let mut seq_lengths = Vec::with_capacity(n_seqs);
    let mut circular = Vec::with_capacity(n_seqs);
    let mut rec_feat_offsets = Vec::with_capacity(n_seqs);
    let mut rec_feat_lengths = Vec::with_capacity(n_seqs);

    let mut feat_keys = Vec::with_capacity(n_features);
    let mut starts = Vec::with_capacity(n_features);
    let mut ends = Vec::with_capacity(n_features);
    let mut strands = Vec::with_capacity(n_features);
    let mut feat_qual_offsets = Vec::with_capacity(n_features);
    let mut feat_qual_lengths = Vec::with_capacity(n_features);

    let mut qual_keys = vec![0u8; n_quals * max_qual_key];
    let mut qual_values = Vec::with_capacity(tot_qual_val_bytes);
    let mut qual_val_offsets = Vec::with_capacity(n_quals);
    let mut qual_val_lengths = Vec::with_capacity(n_quals);

    let mut cur_seq_off = 0i32;
    let mut cur_feat_off = 0i32;
    let mut cur_qual_idx = 0usize;
    let mut cur_qual_val_off = 0i32;

    for (r_idx, rec) in records.into_iter().enumerate() {
        seq_ids[r_idx * max_seq_id..r_idx * max_seq_id + rec.id.len()].copy_from_slice(&rec.id);
        let slen = rec.seq.len() as i32;
        seq_offsets.push(cur_seq_off);
        seq_lengths.push(slen);
        cur_seq_off += slen;
        seqs.extend_from_slice(&rec.seq);
        circular.push(u8::from(rec.circular));

        let flen = rec.feats.len() as i32;
        rec_feat_offsets.push(cur_feat_off);
        rec_feat_lengths.push(flen);
        cur_feat_off += flen;

        for f in rec.feats {
            feat_keys.push(f.key);
            starts.push(f.start);
            ends.push(f.end);
            strands.push(f.strand);
            let qcnt = f.quals.len() as i32;
            feat_qual_offsets.push(cur_qual_idx as i32);
            feat_qual_lengths.push(qcnt);

            for (qk, qv) in f.quals {
                qual_keys[cur_qual_idx * max_qual_key..cur_qual_idx * max_qual_key + qk.len()]
                    .copy_from_slice(&qk);
                let vlen = qv.len() as i32;
                qual_val_offsets.push(cur_qual_val_off);
                qual_val_lengths.push(vlen);
                cur_qual_val_off += vlen;
                qual_values.extend_from_slice(&qv);
                cur_qual_idx += 1;
            }
        }
    }

    BlAnnotatedParseResult {
        status: 0,
        n_seqs,
        max_seq_id,
        seq_ids: BlBuf::from_vec(seq_ids),
        seqs: BlBuf::from_vec(seqs),
        seq_offsets: BlBuf::from_vec(seq_offsets),
        seq_lengths: BlBuf::from_vec(seq_lengths),
        circular: BlBuf::from_vec(circular),
        rec_feat_offsets: BlBuf::from_vec(rec_feat_offsets),
        rec_feat_lengths: BlBuf::from_vec(rec_feat_lengths),
        n_features,
        feat_keys: BlBuf::from_vec(feat_keys),
        starts: BlBuf::from_vec(starts),
        ends: BlBuf::from_vec(ends),
        strands: BlBuf::from_vec(strands),
        feat_qual_offsets: BlBuf::from_vec(feat_qual_offsets),
        feat_qual_lengths: BlBuf::from_vec(feat_qual_lengths),
        n_quals,
        max_qual_key,
        qual_keys: BlBuf::from_vec(qual_keys),
        qual_values: BlBuf::from_vec(qual_values),
        qual_val_offsets: BlBuf::from_vec(qual_val_offsets),
        qual_val_lengths: BlBuf::from_vec(qual_val_lengths),
    }
}

pub(crate) fn pack_features_only_into_result(feats: Vec<RawFeat>) -> BlAnnotatedParseResult {
    let mut res = pack_records_into_result(vec![RawRecord {
        id: Vec::new(),
        seq: Vec::new(),
        circular: false,
        feats,
    }]);
    res.n_seqs = 0;
    res
}
