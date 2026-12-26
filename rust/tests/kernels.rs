//! Integration tests for `baclib-core` C-ABI kernels and lightweight Rust crate backends
//! (`kodama`, native 3-phase Leiden & sparse MCL, `simd-minimizers`, `block-aligner`, vendored `HMMER 3.4`, `wfa`, `pathway`).

use baclib_core::graph::cluster::{
    BlGreedyClustersResult, bl_graphs_cluster_leiden, bl_graphs_cluster_mcl,
};
use baclib_core::graph::pathway::bl_dnf_evaluate;
use baclib_core::io::zstd::npy::{
    bl_npy_reader_free, bl_npy_reader_gather_rows, bl_npy_reader_open, bl_npy_reader_read_slice,
    bl_npy_writer_append, bl_npy_writer_finish, bl_npy_writer_open,
};
use baclib_core::io::zstd::{
    bl_zstd_compress_seekable, bl_zstd_decompress_bytes, bl_zstd_decompress_file,
    bl_zstd_reader_free, bl_zstd_reader_gather_ranges, bl_zstd_reader_open_bytes,
};
use baclib_core::phylo::{BlPhyloTreeResult, bl_phylo_upgma};
use baclib_core::seq::align::hmm::{
    BlHmmHitsResult, BlHmmProfilesResult, bl_hmm_align, bl_hmm_bank_build, bl_hmm_bank_free,
    bl_hmm_format_p7hmm, bl_hmm_from_seqs, bl_hmm_parse_p7hmm,
};
use baclib_core::seq::align::pairwise::{
    BlAlignmentsResult, bl_align_batched, bl_align_scores, bl_align_search, bl_align_zscores,
};
use baclib_core::seq::align::sw_simd::{
    StripedQueryProfile, SwScratch, sw_locate_endpoints, sw_score_only,
};
use baclib_core::seq::gene::{BlGeneFindResult, bl_gene_find_prodigal};
use baclib_core::seq::kmers::seeds::{BlSeedsResult, bl_extract_minimizers, bl_extract_syncmers};
use baclib_core::soa::buf::{BlBuf, BlSeqsView, bl_free_buf};

fn build_dna_tables() -> ([u8; 256], [u8; 256], [u64; 256], [u64; 256]) {
    let mut kmer_lut = [255u8; 256];
    let mut seed_lut = [0u64; 256];
    let mut comp_seed_lut = [0u64; 256];
    let seeds = [
        0x3c8bfbb395c60474u64,
        0x3193c18562a02b4c,
        0x20323ed082572324,
        0x295549f54be24456,
    ];
    for (idx, &b) in b"ACGT".iter().enumerate() {
        kmer_lut[b as usize] = idx as u8;
        kmer_lut[(b + 32) as usize] = idx as u8;
        seed_lut[b as usize] = seeds[idx];
        seed_lut[(b + 32) as usize] = seeds[idx];
        comp_seed_lut[b as usize] = seeds[3 - idx];
        comp_seed_lut[(b + 32) as usize] = seeds[3 - idx];
    }
    let mut comp_lut = [0u8; 256];
    for (i, item) in comp_lut.iter_mut().enumerate() {
        *item = i as u8;
    }
    for (&a, &b) in b"ACGTacgt".iter().zip(b"TGCAtgca".iter()) {
        comp_lut[a as usize] = b;
    }
    (kmer_lut, comp_lut, seed_lut, comp_seed_lut)
}

#[test]
fn kodama_upgma_builds_rooted_csr_tree() {
    let node_offsets = [0u32, 4];
    let node_types = [
        1u32 | (127 << 8) | (1 << 15),
        1u32 | (127 << 8) | (2 << 15),
        1u32 | (127 << 8) | (3 << 15),
        1u32 | (127 << 8) | (4 << 15),
    ];
    let edge_indptr = [0u32, 3, 5, 6, 6];
    let edge_targets = [1u32, 2, 3, 2, 3, 3];
    let distances = [0.2f64, 1.0, 1.0, 1.0, 1.0, 0.4];
    let mut out_no = BlBuf::empty::<u32>();
    let mut out = BlPhyloTreeResult {
        n_nodes: 0,
        node_types: BlBuf::empty::<u32>(),
        edge_indptr: BlBuf::empty::<u32>(),
        edge_targets: BlBuf::empty::<u32>(),
        edge_types: BlBuf::empty::<u32>(),
    };
    unsafe {
        let status = bl_phylo_upgma(
            node_offsets.as_ptr(),
            1,
            node_types.as_ptr(),
            node_types.len(),
            edge_indptr.as_ptr(),
            edge_indptr.len(),
            edge_targets.as_ptr(),
            distances.as_ptr(),
            distances.len(),
            f64::NAN,
            &raw mut out_no,
            &raw mut out,
        );
        assert_eq!(status, 0);
        assert_eq!(out_no.len, 2);
        assert_eq!(out.n_nodes, 7);
        assert_eq!(out.edge_targets.len, 6);
        bl_free_buf(&raw mut out_no);
        bl_free_buf(&raw mut out.node_types);
        bl_free_buf(&raw mut out.edge_indptr);
        bl_free_buf(&raw mut out.edge_targets);
        bl_free_buf(&raw mut out.edge_types);
    }
}

#[test]
fn native_leiden_and_mcl_partition_planted_cliques() {
    let node_offsets = [0u32, 8];
    let indptr = [0u32, 3, 6, 9, 13, 17, 20, 23, 26];
    let targets = [
        1u32, 2, 3, // 0
        0, 2, 3, // 1
        0, 1, 3, // 2
        0, 1, 2, 4, // 3 (bridge to 4)
        3, 5, 6, 7, // 4
        4, 6, 7, // 5
        4, 5, 7, // 6
        4, 5, 6, // 7
    ];
    let edge_types = [1u32; 26];
    let mut out = BlGreedyClustersResult::empty();
    unsafe {
        bl_graphs_cluster_leiden(
            node_offsets.as_ptr(),
            1,
            indptr.as_ptr(),
            indptr.len(),
            targets.as_ptr(),
            edge_types.as_ptr(),
            targets.len(),
            0,
            0,
            1.0,
            0,
            10,
            2,
            0.01,
            1e-6,
            42,
            &raw mut out,
        );
        assert_eq!(out.n_clusters, 2);
        assert_eq!(out.n_members, 8);
        bl_free_buf(&raw mut out.representatives);
        bl_free_buf(&raw mut out.members);
        bl_free_buf(&raw mut out.offsets);
        bl_free_buf(&raw mut out.lengths);

        let mut mcl_out = BlGreedyClustersResult::empty();
        bl_graphs_cluster_mcl(
            node_offsets.as_ptr(),
            1,
            indptr.as_ptr(),
            indptr.len(),
            targets.as_ptr(),
            edge_types.as_ptr(),
            targets.len(),
            0,
            0,
            2.0,
            1.0,
            250,
            1e-4,
            100,
            1e-5,
            &raw mut mcl_out,
        );
        assert_eq!(mcl_out.n_clusters, 2);
        assert_eq!(mcl_out.n_members, 8);
        bl_free_buf(&raw mut mcl_out.representatives);
        bl_free_buf(&raw mut mcl_out.members);
        bl_free_buf(&raw mut mcl_out.offsets);
        bl_free_buf(&raw mut mcl_out.lengths);
    }
}

#[test]
fn simd_minimizers_and_syncmers_extract_dna_seeds() {
    let seq = b"ACGTACGTAGCTAGCTAGCTGATCGATCGATCGATCGTAGCTAGCTAGCTA";
    let offs = [0i32];
    let lens = [seq.len() as i32];
    let view = BlSeqsView {
        seqs: seq.as_ptr(),
        seqs_len: seq.len(),
        offsets: offs.as_ptr(),
        lengths: lens.as_ptr(),
        n_seqs: 1,
    };
    let (kmer_lut, comp_lut, seed_lut, comp_seed_lut) = build_dna_tables();
    let mut out = BlSeedsResult {
        n_seqs: 0,
        total_seeds: 0,
        hashes: BlBuf::empty::<u64>(),
        positions: BlBuf::empty::<u32>(),
        strands: BlBuf::empty::<i8>(),
        offsets: BlBuf::empty::<i32>(),
        lengths: BlBuf::empty::<i32>(),
    };
    unsafe {
        bl_extract_minimizers(
            view,
            15,
            5,
            1,
            0,
            4,
            2,
            kmer_lut.as_ptr(),
            comp_lut.as_ptr(),
            seed_lut.as_ptr(),
            comp_seed_lut.as_ptr(),
            &raw mut out,
        );
        assert!(out.total_seeds > 0);
        bl_free_buf(&raw mut out.hashes);
        bl_free_buf(&raw mut out.positions);
        bl_free_buf(&raw mut out.strands);
        bl_free_buf(&raw mut out.offsets);
        bl_free_buf(&raw mut out.lengths);

        bl_extract_syncmers(
            view,
            15,
            5,
            0,
            0,
            4,
            2,
            kmer_lut.as_ptr(),
            comp_lut.as_ptr(),
            seed_lut.as_ptr(),
            comp_seed_lut.as_ptr(),
            &raw mut out,
        );
        assert!(out.total_seeds > 0);
        bl_free_buf(&raw mut out.hashes);
        bl_free_buf(&raw mut out.positions);
        bl_free_buf(&raw mut out.strands);
        bl_free_buf(&raw mut out.offsets);
        bl_free_buf(&raw mut out.lengths);

        let rc_dna: Vec<u8> = seq
            .iter()
            .rev()
            .map(|&b| match b {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' => b'A',
                _ => b'N',
            })
            .collect();
        let rc_view = BlSeqsView {
            seqs: rc_dna.as_ptr(),
            seqs_len: rc_dna.len(),
            offsets: offs.as_ptr(),
            lengths: lens.as_ptr(),
            n_seqs: 1,
        };
        let mut out_rc = BlSeedsResult::empty(0);
        bl_extract_syncmers(
            view,
            15,
            5,
            1,
            0,
            4,
            2,
            kmer_lut.as_ptr(),
            comp_lut.as_ptr(),
            seed_lut.as_ptr(),
            comp_seed_lut.as_ptr(),
            &raw mut out,
        );
        bl_extract_syncmers(
            rc_view,
            15,
            5,
            1,
            0,
            4,
            2,
            kmer_lut.as_ptr(),
            comp_lut.as_ptr(),
            seed_lut.as_ptr(),
            comp_seed_lut.as_ptr(),
            &raw mut out_rc,
        );
        assert!(out.total_seeds > 0);
        assert_eq!(out.total_seeds, out_rc.total_seeds);
        let h_f = core::slice::from_raw_parts(out.hashes.ptr as *const u64, out.total_seeds);
        let h_r = core::slice::from_raw_parts(out_rc.hashes.ptr as *const u64, out_rc.total_seeds);
        let st_f = core::slice::from_raw_parts(out.strands.ptr as *const i8, out.total_seeds);
        let st_r = core::slice::from_raw_parts(out_rc.strands.ptr as *const i8, out_rc.total_seeds);
        for i in 0..out.total_seeds {
            assert_eq!(h_f[i], h_r[out.total_seeds - 1 - i]);
            assert_eq!(st_f[i], -st_r[out.total_seeds - 1 - i]);
        }
        bl_free_buf(&raw mut out.hashes);
        bl_free_buf(&raw mut out.positions);
        bl_free_buf(&raw mut out.strands);
        bl_free_buf(&raw mut out.offsets);
        bl_free_buf(&raw mut out.lengths);
        bl_free_buf(&raw mut out_rc.hashes);
        bl_free_buf(&raw mut out_rc.positions);
        bl_free_buf(&raw mut out_rc.strands);
        bl_free_buf(&raw mut out_rc.offsets);
        bl_free_buf(&raw mut out_rc.lengths);
    }
}

#[test]
fn block_aligner_wfa_hmmer_and_dnf_roundtrip() {
    let q_dna = b"ACGTACGTATGTACGTACGT";
    let t_dna = b"ACGTACGTACGTACGTACGT";
    let qo = [0i32];
    let ql = [q_dna.len() as i32];
    let to = [0i32];
    let tl = [t_dna.len() as i32];
    let qv = BlSeqsView {
        seqs: q_dna.as_ptr(),
        seqs_len: q_dna.len(),
        offsets: qo.as_ptr(),
        lengths: ql.as_ptr(),
        n_seqs: 1,
    };
    let tv = BlSeqsView {
        seqs: t_dna.as_ptr(),
        seqs_len: t_dna.len(),
        offsets: to.as_ptr(),
        lengths: tl.as_ptr(),
        n_seqs: 1,
    };
    let (_, comp_lut, _, _) = build_dna_tables();
    let mut lut = [-4i8; 256 * 256];
    for &a in b"ACGT" {
        for &b in b"ACGT" {
            lut[(a as usize) * 256 + (b as usize)] = if a == b { 2 } else { -4 };
        }
    }

    for mode in [1i32, 2i32] {
        let mut res = unsafe { std::mem::zeroed::<BlAlignmentsResult>() };
        unsafe {
            bl_align_batched(
                qv,
                tv,
                1,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                lut.as_ptr(),
                comp_lut.as_ptr(),
                4,
                2,
                0,
                32,
                50,
                mode,
                1,
                0,
                1,
                &raw mut res,
            );
            assert_eq!(res.n_pairs, 1);
            let scores = std::slice::from_raw_parts(res.scores.ptr.cast::<i32>(), 1);
            assert_eq!(scores[0], 19 * 2 - 4);
            bl_free_buf(&raw mut res.query_indices);
            bl_free_buf(&raw mut res.target_indices);
            bl_free_buf(&raw mut res.scores);
            bl_free_buf(&raw mut res.matches);
            bl_free_buf(&raw mut res.mismatches);
            bl_free_buf(&raw mut res.gaps);
            bl_free_buf(&raw mut res.mapq);
            bl_free_buf(&raw mut res.query_intervals.starts);
            bl_free_buf(&raw mut res.query_intervals.ends);
            bl_free_buf(&raw mut res.query_intervals.strands);
            bl_free_buf(&raw mut res.target_intervals.starts);
            bl_free_buf(&raw mut res.target_intervals.ends);
            bl_free_buf(&raw mut res.target_intervals.strands);
            bl_free_buf(&raw mut res.cigars.ops);
            bl_free_buf(&raw mut res.cigars.offsets);
            bl_free_buf(&raw mut res.cigars.lengths);
        }
    }

    // Vendored HMMER 3.4 single-sequence BLOSUM62 HMM + cached `HmmerBank` + 4-domain tandem repeat scan
    let dom = b"GLDSIRAVELAAALEEEFGVSVPDDDLFFELGGHSLAAVRLLSRIRKELGVELPLRLLFEAPTI";
    let linker = b"GGGGSSSSAAAATTTTGGGGSSSSAAAA";
    let mut tandem = Vec::new();
    tandem.extend_from_slice(linker);
    for _ in 0..4 {
        tandem.extend_from_slice(dom);
        tandem.extend_from_slice(linker);
    }
    let pid = b"pcp";
    let pid_offs = [0i32];
    let pid_lens = [pid.len() as i32];
    let qo_p = [0i32];
    let ql_p = [dom.len() as i32];
    let q_pv = BlSeqsView {
        seqs: dom.as_ptr(),
        seqs_len: dom.len(),
        offsets: qo_p.as_ptr(),
        lengths: ql_p.as_ptr(),
        n_seqs: 1,
    };
    let to_p = [0i32];
    let tl_p = [tandem.len() as i32];
    let t_pv = BlSeqsView {
        seqs: tandem.as_ptr(),
        seqs_len: tandem.len(),
        offsets: to_p.as_ptr(),
        lengths: tl_p.as_ptr(),
        n_seqs: 1,
    };
    let mut prof_res = unsafe { std::mem::zeroed::<BlHmmProfilesResult>() };
    let mut hits_res = unsafe { std::mem::zeroed::<BlHmmHitsResult>() };
    unsafe {
        bl_hmm_from_seqs(
            q_pv,
            pid.as_ptr(),
            pid.len(),
            pid_offs.as_ptr(),
            pid_lens.as_ptr(),
            &raw mut prof_res,
        );
        assert_eq!(prof_res.ok, 1);
        assert_eq!(prof_res.n_models, 1);
        assert_eq!(prof_res.stats.len, 12);

        let bank = bl_hmm_bank_build(
            prof_res.n_models,
            prof_res.total_len,
            prof_res.offsets.ptr.cast::<i32>(),
            prof_res.lengths.ptr.cast::<i32>(),
            prof_res.match_emissions.ptr.cast::<f32>(),
            prof_res.insert_emissions.ptr.cast::<f32>(),
            prof_res.transitions.ptr.cast::<f32>(),
            prof_res.entry_insert_emissions.ptr.cast::<f32>(),
            prof_res.entry_transitions.ptr.cast::<f32>(),
            prof_res.compo.ptr.cast::<f32>(),
            prof_res.stats.ptr.cast::<f32>(),
            42,
        );
        assert!(!bank.is_null());

        bl_hmm_align(
            bank,
            prof_res.n_models,
            prof_res.total_len,
            prof_res.offsets.ptr.cast::<i32>(),
            prof_res.lengths.ptr.cast::<i32>(),
            prof_res.match_emissions.ptr.cast::<f32>(),
            prof_res.insert_emissions.ptr.cast::<f32>(),
            prof_res.transitions.ptr.cast::<f32>(),
            prof_res.entry_insert_emissions.ptr.cast::<f32>(),
            prof_res.entry_transitions.ptr.cast::<f32>(),
            prof_res.compo.ptr.cast::<f32>(),
            prof_res.stats.ptr.cast::<f32>(),
            t_pv,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            1,
            1e-3,
            1e-3,
            0.0,
            0.0,
            0.02,
            1e-3,
            1e-5,
            1,
            1,
            1,
            1,
            42,
            &raw mut hits_res,
        );
        bl_hmm_bank_free(bank);
        assert_eq!(hits_res.n_hits, 4);
        let ts_s =
            std::slice::from_raw_parts(hits_res.target_intervals.starts.ptr.cast::<i32>(), 4);
        let te_s = std::slice::from_raw_parts(hits_res.target_intervals.ends.ptr.cast::<i32>(), 4);
        let es_s =
            std::slice::from_raw_parts(hits_res.envelope_intervals.starts.ptr.cast::<i32>(), 4);
        let ee_s =
            std::slice::from_raw_parts(hits_res.envelope_intervals.ends.ptr.cast::<i32>(), 4);
        for d in 0..4 {
            assert!(es_s[d] <= ts_s[d] && ee_s[d] >= te_s[d]);
        }

        let bad_hmm = b"NOT_A_VALID_HMM";
        let mut bad_res = std::mem::zeroed::<BlHmmProfilesResult>();
        bl_hmm_parse_p7hmm(bad_hmm.as_ptr(), bad_hmm.len(), &raw mut bad_res);
        assert_eq!(bad_res.ok, 0);

        let mut fmt_buf = BlBuf::empty::<u8>();
        let fmt_ok = bl_hmm_format_p7hmm(
            prof_res.n_models,
            prof_res.total_len,
            prof_res.ids_buf.ptr,
            prof_res.ids_buf.len,
            std::ptr::null(),
            0,
            prof_res.offsets.ptr.cast::<i32>(),
            prof_res.lengths.ptr.cast::<i32>(),
            prof_res.match_emissions.ptr.cast::<f32>(),
            prof_res.insert_emissions.ptr.cast::<f32>(),
            prof_res.transitions.ptr.cast::<f32>(),
            prof_res.entry_insert_emissions.ptr.cast::<f32>(),
            prof_res.entry_transitions.ptr.cast::<f32>(),
            prof_res.compo.ptr.cast::<f32>(),
            prof_res.stats.ptr.cast::<f32>(),
            42,
            &raw mut fmt_buf,
        );
        assert_eq!(fmt_ok, 1);
        assert!(fmt_buf.len > 100);
        let mut rt_res = std::mem::zeroed::<BlHmmProfilesResult>();
        bl_hmm_parse_p7hmm(fmt_buf.ptr, fmt_buf.len, &raw mut rt_res);
        assert_eq!(rt_res.ok, 1);
        assert_eq!(rt_res.n_models, 1);
        assert_eq!(rt_res.total_len, prof_res.total_len);
        bl_free_buf(&raw mut fmt_buf);
        bl_free_buf(&raw mut rt_res.ids_buf);
        bl_free_buf(&raw mut rt_res.ids_offs);
        bl_free_buf(&raw mut rt_res.ids_lens);
        bl_free_buf(&raw mut rt_res.acc_buf);
        bl_free_buf(&raw mut rt_res.acc_offs);
        bl_free_buf(&raw mut rt_res.acc_lens);
        bl_free_buf(&raw mut rt_res.match_emissions);
        bl_free_buf(&raw mut rt_res.insert_emissions);
        bl_free_buf(&raw mut rt_res.transitions);
        bl_free_buf(&raw mut rt_res.entry_insert_emissions);
        bl_free_buf(&raw mut rt_res.entry_transitions);
        bl_free_buf(&raw mut rt_res.compo);
        bl_free_buf(&raw mut rt_res.stats);
        bl_free_buf(&raw mut rt_res.offsets);
        bl_free_buf(&raw mut rt_res.lengths);

        bl_free_buf(&raw mut prof_res.ids_buf);
        bl_free_buf(&raw mut prof_res.ids_offs);
        bl_free_buf(&raw mut prof_res.ids_lens);
        bl_free_buf(&raw mut prof_res.acc_buf);
        bl_free_buf(&raw mut prof_res.acc_offs);
        bl_free_buf(&raw mut prof_res.acc_lens);
        bl_free_buf(&raw mut prof_res.match_emissions);
        bl_free_buf(&raw mut prof_res.insert_emissions);
        bl_free_buf(&raw mut prof_res.transitions);
        bl_free_buf(&raw mut prof_res.entry_insert_emissions);
        bl_free_buf(&raw mut prof_res.entry_transitions);
        bl_free_buf(&raw mut prof_res.compo);
        bl_free_buf(&raw mut prof_res.stats);
        bl_free_buf(&raw mut prof_res.offsets);
        bl_free_buf(&raw mut prof_res.lengths);

        bl_free_buf(&raw mut hits_res.query_indices);
        bl_free_buf(&raw mut hits_res.target_indices);
        bl_free_buf(&raw mut hits_res.bit_scores);
        bl_free_buf(&raw mut hits_res.null2_bits);
        bl_free_buf(&raw mut hits_res.seq_bit_scores);
        bl_free_buf(&raw mut hits_res.pvalues);
        bl_free_buf(&raw mut hits_res.evalues);
        bl_free_buf(&raw mut hits_res.seq_evalues);
        bl_free_buf(&raw mut hits_res.c_evalues);
        bl_free_buf(&raw mut hits_res.mean_posteriors);
        bl_free_buf(&raw mut hits_res.scores);
        bl_free_buf(&raw mut hits_res.matches);
        bl_free_buf(&raw mut hits_res.mismatches);
        bl_free_buf(&raw mut hits_res.gaps);
        bl_free_buf(&raw mut hits_res.query_intervals.starts);
        bl_free_buf(&raw mut hits_res.query_intervals.ends);
        bl_free_buf(&raw mut hits_res.query_intervals.strands);
        bl_free_buf(&raw mut hits_res.target_intervals.starts);
        bl_free_buf(&raw mut hits_res.target_intervals.ends);
        bl_free_buf(&raw mut hits_res.target_intervals.strands);
        bl_free_buf(&raw mut hits_res.envelope_intervals.starts);
        bl_free_buf(&raw mut hits_res.envelope_intervals.ends);
        bl_free_buf(&raw mut hits_res.envelope_intervals.strands);
        bl_free_buf(&raw mut hits_res.cigars.ops);
        bl_free_buf(&raw mut hits_res.cigars.offsets);
        bl_free_buf(&raw mut hits_res.cigars.lengths);
    }

    // Pathway DNF evaluator smoke check
    let rxn_c = [0u32, 1];
    let c_sub = [0u32, 2];
    let subs = [0u32, 1];
    let mask = [1u8, 1];
    let mut active = [0u8; 1];
    unsafe {
        bl_dnf_evaluate(
            1,
            rxn_c.as_ptr(),
            c_sub.as_ptr(),
            1,
            subs.as_ptr(),
            2,
            mask.as_ptr(),
            2,
            active.as_mut_ptr(),
        );
    }
    assert_eq!(active[0], 1);
}

#[test]
fn prodigal_meta_kernel_predicts_planted_cds() {
    let mut contig = b"TTTAAAAGGAGGTGATAAATG".to_vec();
    for _ in 0..120 {
        contig.extend_from_slice(b"GCTGAA");
    }
    contig.extend_from_slice(b"TAATTTAAACCC");
    let offs = [0i32];
    let lens = [contig.len() as i32];
    let view = BlSeqsView {
        seqs: contig.as_ptr(),
        seqs_len: contig.len(),
        offsets: offs.as_ptr(),
        lengths: lens.as_ptr(),
        n_seqs: 1,
    };
    let (_, comp_lut, _, _) = build_dna_tables();
    let mut out = unsafe { std::mem::zeroed::<BlGeneFindResult>() };
    unsafe {
        bl_gene_find_prodigal(
            view,
            comp_lut.as_ptr(),
            std::ptr::null(),
            1,
            0,
            0,
            50,
            11,
            90,
            60,
            60,
            0,
            4.35,
            std::ptr::null(),
            0,
            &raw mut out,
        );
        assert_eq!(out.ok, 1);
        assert!(out.n_genes >= 1);
        bl_free_buf(&raw mut out.starts);
        bl_free_buf(&raw mut out.ends);
        bl_free_buf(&raw mut out.strands);
        bl_free_buf(&raw mut out.contig_indices);
        bl_free_buf(&raw mut out.partial_5p);
        bl_free_buf(&raw mut out.partial_3p);
        bl_free_buf(&raw mut out.translation_tables);
        bl_free_buf(&raw mut out.scores);
        bl_free_buf(&raw mut out.cds_seqs);
        bl_free_buf(&raw mut out.cds_offsets);
        bl_free_buf(&raw mut out.cds_lengths);
    }
}

fn reference_gotoh_local(
    q: &[u8],
    t: &[u8],
    lut: &[i8; 65536],
    gap_open: i32,
    gap_extend: i32,
) -> i32 {
    if q.is_empty() || t.is_empty() {
        return 0;
    }
    let m = q.len();
    let n = t.len();
    let gap_oe = gap_open + gap_extend;
    let neg_inf = i32::MIN / 4;
    let mut h = vec![0i32; (m + 1) * (n + 1)];
    let mut e = vec![neg_inf; (m + 1) * (n + 1)];
    let mut f = vec![neg_inf; (m + 1) * (n + 1)];
    let mut best = 0i32;

    for i in 1..=m {
        let qb = q[i - 1].to_ascii_uppercase();
        let qc = if qb.is_ascii_uppercase() { qb } else { b'X' };
        for j in 1..=n {
            let tb = t[j - 1].to_ascii_uppercase();
            let tc = if tb.is_ascii_uppercase() { tb } else { b'X' };
            let sub = i32::from(lut[((qc as usize) << 8) | (tc as usize)]);
            let idx = i * (n + 1) + j;
            let left = i * (n + 1) + (j - 1);
            let up = (i - 1) * (n + 1) + j;
            let diag = (i - 1) * (n + 1) + (j - 1);

            e[idx] = (h[left] - gap_oe).max(e[left] - gap_extend);
            f[idx] = (h[up] - gap_oe).max(f[up] - gap_extend);
            let v = 0.max(h[diag] + sub).max(e[idx]).max(f[idx]);
            h[idx] = v;
            if v > best {
                best = v;
            }
        }
    }
    best
}

#[test]
fn farrar_striped_sw_exact_parity_overflow_and_zscores() {
    // 1. Protein-like matrix covering all 26 letters in `[-4, +9]` (`u8` biased path + `u8 -> i16` overflow).
    let mut aa_lut = [-2i8; 65536];
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    for &a in b"ABCDEFGHIJKLMNOPQRSTUVWXYZ" {
        for &b in b"ABCDEFGHIJKLMNOPQRSTUVWXYZ" {
            let sc = if a == b {
                if a == b'W' || a == b'C' { 9 } else { 5 }
            } else if (a == b'I' && b == b'V') || (a == b'V' && b == b'I') {
                3
            } else if a == b'X' || b == b'X' {
                -1
            } else {
                -3
            };
            aa_lut[((a as usize) << 8) | (b as usize)] = sc;
            aa_lut[(((a | 0x20) as usize) << 8) | (b as usize)] = sc;
            aa_lut[((a as usize) << 8) | ((b | 0x20) as usize)] = sc;
            aa_lut[(((a | 0x20) as usize) << 8) | ((b | 0x20) as usize)] = sc;
        }
    }

    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_seq = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                alphabet[((state >> 32) as usize) % alphabet.len()]
            })
            .collect()
    };

    let mut sc = SwScratch::new();
    // Test across SIMD lane boundaries (`1, 7, 15, 16, 17, 31, 32, 33, 65`) and saturation (`len = 90` identical -> score >= 450).
    for &q_len in &[1usize, 7, 15, 16, 17, 31, 32, 33, 65] {
        let q = next_seq(q_len);
        let prof = StripedQueryProfile::new(&q, &aa_lut);
        assert!(prof.can_use_u8);
        for &t_len in &[1usize, 15, 16, 17, 32, 33, 70] {
            let mut t = next_seq(t_len);
            if q_len >= 12 && t_len >= 16 {
                // Inject gapped homologous island to exercise Lazy-F + E transitions
                t[2..8].copy_from_slice(&q[1..7]);
                t[9..13].copy_from_slice(&q[7..11]);
            }
            let expected = reference_gotoh_local(&q, &t, &aa_lut, 11, 1);
            let got = sw_score_only(&prof, &t, 11, 1, &mut sc);
            assert_eq!(got, expected, "mismatch for q_len={q_len}, t_len={t_len}");
            let (ep_sc, qs, qe, ts, te) =
                sw_locate_endpoints(&prof, &aa_lut, &q, &t, 11, 1, &mut sc);
            assert_eq!(ep_sc, expected);
            if expected > 0 {
                assert!(qs < qe && qe <= q_len && ts < te && te <= t_len);
                let sub_sc = reference_gotoh_local(&q[qs..qe], &t[ts..te], &aa_lut, 11, 1);
                assert_eq!(sub_sc, expected);
            }
        }
    }

    // Force `u8` saturation (`score > 255`) and verify seamless `i16` retry exactness.
    let long_q = next_seq(96);
    let mut long_t = next_seq(120);
    long_t[10..50].copy_from_slice(&long_q[5..45]);
    long_t[53..93].copy_from_slice(&long_q[45..85]);
    let prof_long = StripedQueryProfile::new(&long_q, &aa_lut);
    let exp_long = reference_gotoh_local(&long_q, &long_t, &aa_lut, 11, 1);
    assert!(exp_long > 300);
    assert_eq!(sw_score_only(&prof_long, &long_t, 11, 1, &mut sc), exp_long);

    // 2. DNA `-128` matrix (`can_use_u8 == false` -> direct `i16` path) + C-ABI `scores`/`search`/`zscores`.
    let mut dna_lut = [-128i8; 65536];
    for &a in b"ACGT" {
        for &b in b"ACGT" {
            let v = if a == b { 2 } else { -3 };
            dna_lut[((a as usize) << 8) | (b as usize)] = v;
            dna_lut[(((a | 0x20) as usize) << 8) | (b as usize)] = v;
        }
    }
    let dq = b"ACGTACGTGGGGCCCCAAAATTTT";
    let dt = b"TTTTACGTACGTGGGGCCCCAAAATTTTGGGG";
    let dprof = StripedQueryProfile::new(dq, &dna_lut);
    assert!(!dprof.can_use_u8);
    assert_eq!(
        sw_score_only(&dprof, dt, 4, 1, &mut sc),
        reference_gotoh_local(dq, dt, &dna_lut, 4, 1)
    );

    // C-ABI `bl_align_scores`, `bl_align_search`, and `bl_align_zscores` smoke check
    let (_, comp_lut, _, _) = build_dna_tables();
    let q_offs = [0i32];
    let q_lens = [long_q.len() as i32];
    let q_view = BlSeqsView {
        seqs: long_q.as_ptr(),
        seqs_len: long_q.len(),
        offsets: q_offs.as_ptr(),
        lengths: q_lens.as_ptr(),
        n_seqs: 1,
    };
    let decoy = next_seq(120);
    let mut t_concat = long_t.clone();
    t_concat.extend_from_slice(&decoy);
    let t_offs = [0i32, long_t.len() as i32];
    let t_lens = [long_t.len() as i32, decoy.len() as i32];
    let t_view = BlSeqsView {
        seqs: t_concat.as_ptr(),
        seqs_len: t_concat.len(),
        offsets: t_offs.as_ptr(),
        lengths: t_lens.as_ptr(),
        n_seqs: 2,
    };

    let mut mat_scores = [0i32; 2];
    let min_floors = [50i32];
    let mut aln_res = BlAlignmentsResult::empty();
    unsafe {
        bl_align_scores(
            q_view,
            t_view,
            1,
            2,
            0,
            std::ptr::null(),
            std::ptr::null(),
            aa_lut.as_ptr(),
            comp_lut.as_ptr(),
            11,
            1,
            0,
            mat_scores.as_mut_ptr(),
        );
        assert_eq!(mat_scores[0], exp_long);
        assert!(mat_scores[0] > mat_scores[1]);

        bl_align_search(
            q_view,
            t_view,
            min_floors.as_ptr(),
            1,
            1,
            3.0,
            32,
            42,
            0,
            aa_lut.as_ptr(),
            comp_lut.as_ptr(),
            11,
            1,
            20,
            32,
            100,
            1,
            0,
            0,
            &raw mut aln_res,
        );
        assert_eq!(aln_res.n_pairs, 1);

        let qi = [0u32];
        let ti = [0u32];
        let obs = [exp_long];
        let mut zs = [0.0f32; 1];
        bl_align_zscores(
            q_view,
            t_view,
            qi.as_ptr(),
            ti.as_ptr(),
            obs.as_ptr(),
            1,
            aa_lut.as_ptr(),
            comp_lut.as_ptr(),
            11,
            1,
            0,
            32,
            42,
            zs.as_mut_ptr(),
        );
        assert!(zs[0] > 5.0);

        bl_free_buf(&raw mut aln_res.query_indices);
        bl_free_buf(&raw mut aln_res.target_indices);
        bl_free_buf(&raw mut aln_res.scores);
        bl_free_buf(&raw mut aln_res.matches);
        bl_free_buf(&raw mut aln_res.mismatches);
        bl_free_buf(&raw mut aln_res.gaps);
        bl_free_buf(&raw mut aln_res.mapq);
        bl_free_buf(&raw mut aln_res.query_intervals.starts);
        bl_free_buf(&raw mut aln_res.query_intervals.ends);
        bl_free_buf(&raw mut aln_res.query_intervals.strands);
        bl_free_buf(&raw mut aln_res.target_intervals.starts);
        bl_free_buf(&raw mut aln_res.target_intervals.ends);
        bl_free_buf(&raw mut aln_res.target_intervals.strands);
        bl_free_buf(&raw mut aln_res.cigars.ops);
        bl_free_buf(&raw mut aln_res.cigars.offsets);
        bl_free_buf(&raw mut aln_res.cigars.lengths);
    }
}

#[test]
fn test_seekable_zstd_parallel_decode_and_range_gather() {
    let mut raw = Vec::with_capacity(70_000);
    for i in 0u32..17_500 {
        raw.extend_from_slice(&i.wrapping_mul(2_654_435_761).to_le_bytes());
    }

    let mut comp = BlBuf::empty::<u8>();
    let mut decomp = BlBuf::empty::<u8>();
    let mut gathered = BlBuf::empty::<u8>();
    unsafe {
        let ok_c = bl_zstd_compress_seekable(raw.as_ptr(), raw.len(), 3, 2048, &raw mut comp);
        assert_eq!(ok_c, 1);
        let comp_slice = core::slice::from_raw_parts(comp.ptr, comp.len);
        assert!(comp_slice.len() > 9);
        assert_eq!(
            &comp_slice[comp_slice.len() - 4..],
            &0x8F92EAB1u32.to_le_bytes()
        );

        let ok_d = bl_zstd_decompress_bytes(comp.ptr, comp.len, &raw mut decomp);
        assert_eq!(ok_d, 1);
        let dec_slice = core::slice::from_raw_parts(decomp.ptr, decomp.len);
        assert_eq!(dec_slice, raw.as_slice());

        let mut n_frames = 0u32;
        let mut uncomp_sz = 0u64;
        let mut comp_sz = 0u64;
        let rdr = bl_zstd_reader_open_bytes(
            comp.ptr,
            comp.len,
            &raw mut n_frames,
            &raw mut uncomp_sz,
            &raw mut comp_sz,
        );
        assert!(!rdr.is_null());
        assert!(n_frames >= 30);
        assert_eq!(uncomp_sz as usize, raw.len());

        let offs = [65_000u64, 2040, 0, 2040];
        let lens = [1500u32, 300, 64, 300];
        let ok_g =
            bl_zstd_reader_gather_ranges(rdr, offs.as_ptr(), lens.as_ptr(), 4, &raw mut gathered);
        assert_eq!(ok_g, 1);
        let g_slice = core::slice::from_raw_parts(gathered.ptr, gathered.len);
        let mut expected = Vec::new();
        for (&o, &l) in offs.iter().zip(lens.iter()) {
            expected.extend_from_slice(&raw[o as usize..o as usize + l as usize]);
        }
        assert_eq!(g_slice, expected.as_slice());

        bl_zstd_reader_free(rdr);
        bl_free_buf(&raw mut comp);
        bl_free_buf(&raw mut decomp);
        bl_free_buf(&raw mut gathered);
    }
}

#[test]
fn test_streaming_npy_zst_raw_frame0_and_gathers() {
    let tmp = std::env::temp_dir().join(format!("baclib_test_npy_{}.npy.zst", std::process::id()));
    let path_str = tmp.to_str().unwrap();
    let descr = b"<i4";
    let inner = [4u64];

    let mut all_vals = Vec::<i32>::new();
    for r in 0..300i32 {
        all_vals.extend_from_slice(&[r * 10, r * 10 + 1, r * 10 + 2, r * 10 + 3]);
    }

    unsafe {
        let w = bl_npy_writer_open(
            path_str.as_ptr(),
            path_str.len(),
            descr.as_ptr(),
            descr.len(),
            inner.as_ptr(),
            1,
            4,
            1,
            3,
            1024,
        );
        assert!(!w.is_null());
        for chunk in all_vals.chunks(100 * 4) {
            let bytes = core::slice::from_raw_parts(chunk.as_ptr().cast::<u8>(), chunk.len() * 4);
            assert_eq!(bl_npy_writer_append(w, bytes.as_ptr(), bytes.len(), 100), 1);
        }
        assert_eq!(bl_npy_writer_finish(w), 1);

        let mut full_dec = BlBuf::empty::<u8>();
        assert_eq!(
            bl_zstd_decompress_file(path_str.as_ptr(), path_str.len(), &raw mut full_dec),
            1
        );
        let full_bytes = core::slice::from_raw_parts(full_dec.ptr, full_dec.len);
        assert_eq!(&full_bytes[0..8], b"\x93NUMPY\x01\x00");
        assert_eq!(full_bytes.len(), 128 + 300 * 16);
        bl_free_buf(&raw mut full_dec);

        let mut n_rows = 0u64;
        let mut elem_sz = 0usize;
        let mut row_stride = 0usize;
        let mut is_comp = 0u8;
        let mut descr_buf = BlBuf::empty::<u8>();
        let mut dims_buf = BlBuf::empty::<u8>();
        let rdr = bl_npy_reader_open(
            path_str.as_ptr(),
            path_str.len(),
            &raw mut n_rows,
            &raw mut elem_sz,
            &raw mut row_stride,
            &raw mut is_comp,
            &raw mut descr_buf,
            &raw mut dims_buf,
        );
        assert!(!rdr.is_null());
        assert_eq!(n_rows, 300);
        assert_eq!(elem_sz, 4);
        assert_eq!(row_stride, 16);
        assert_eq!(is_comp, 1);

        let mut sl_buf = BlBuf::empty::<u8>();
        assert_eq!(bl_npy_reader_read_slice(rdr, 10, 5, &raw mut sl_buf), 1);
        let sl_i32 = core::slice::from_raw_parts(sl_buf.ptr.cast::<i32>(), sl_buf.len / 4);
        assert_eq!(sl_i32, &all_vals[40..60]);

        let idx = [-1i64, 42, 0, 42];
        let mut g_buf = BlBuf::empty::<u8>();
        assert_eq!(
            bl_npy_reader_gather_rows(rdr, idx.as_ptr(), idx.len(), &raw mut g_buf),
            1
        );
        let g_i32 = core::slice::from_raw_parts(g_buf.ptr.cast::<i32>(), g_buf.len / 4);
        assert_eq!(&g_i32[0..4], &all_vals[299 * 4..300 * 4]);
        assert_eq!(&g_i32[4..8], &all_vals[42 * 4..43 * 4]);
        assert_eq!(&g_i32[8..12], &all_vals[0..4]);
        assert_eq!(&g_i32[12..16], &all_vals[42 * 4..43 * 4]);

        bl_npy_reader_free(rdr);
        bl_free_buf(&raw mut descr_buf);
        bl_free_buf(&raw mut dims_buf);
        bl_free_buf(&raw mut sl_buf);
        bl_free_buf(&raw mut g_buf);
    }
    let _ = std::fs::remove_file(&tmp);
}
