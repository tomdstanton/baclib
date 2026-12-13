/* Thread-safe C ABI bridge to vendored Easel-free HMMER 3.4 SIMD kernels (BSD-3-Clause). */
#include "hmmer_bridge.h"
#include "easel.h"
#include "hmmer.h"

#define BACLIB_CIGAR_I  1u
#define BACLIB_CIGAR_D  2u
#define BACLIB_CIGAR_EQ 7u
#define BACLIB_CIGAR_X  8u

/* Per-domain trace metrics packed inside P7_ALIDISPLAY->mem by our lean p7_alidisplay_Create */
typedef struct {
  float    mean_post;
  int32_t  matches;
  int32_t  mismatches;
  int32_t  gaps;
  uint32_t n_cigar_ops;
  /* followed immediately in memory by uint32_t cigar_ops[n_cigar_ops] when emit_cigar != 0 */
} baclib_ali_meta_t;

/* Thread-local flag telling p7_alidisplay_Create whether to materialize packed CIGAR words */
#if defined(_MSC_VER)
static __declspec(thread) int tls_emit_cigar = 0;
#else
static _Thread_local int tls_emit_cigar = 0;
#endif

static inline void push_rle_cigar(uint32_t *ops, uint32_t *n_ops, uint32_t op) {
  if (*n_ops > 0 && (ops[*n_ops - 1] & 0xFu) == op) {
    uint32_t prev_len = ops[*n_ops - 1] >> 4;
    ops[*n_ops - 1] = ((prev_len + 1u) << 4) | op;
  } else {
    ops[*n_ops] = (1u << 4) | op;
    (*n_ops)++;
  }
}

/* Lean zero-string replacement for HMMER's 2,200-LOC ASCII p7_alidisplay.c */
P7_ALIDISPLAY *
p7_alidisplay_Create(const P7_TRACE *tr, int which, const P7_OPROFILE *om, const ESL_SQ *sq, const ESL_SQ *ntsq) {
  P7_ALIDISPLAY     *ad = NULL;
  baclib_ali_meta_t *meta = NULL;
  uint32_t          *cig = NULL;
  int                z1, z2, z, span, status;
  int32_t            matches = 0, mismatches = 0, gaps = 0;
  double             post_sum = 0.0;
  int32_t            post_cnt = 0;
  uint32_t           n_ops = 0;
  size_t             cap_bytes;
  const char        *sym = om->abc->sym;
  (void)ntsq;

  if (tr->ndom > 0) {
    for (z1 = tr->tfrom[which]; z1 < tr->N; z1++) if (tr->st[z1] == p7T_M) break;
    if (z1 == tr->N) return NULL;
    for (z2 = tr->tto[which]; z2 >= 0; z2--) if (tr->st[z2] == p7T_M) break;
    if (z2 == -1) return NULL;
  } else {
    for (z1 = 0; which >= 0 && z1 < tr->N; z1++) if (tr->st[z1] == p7T_B) which--;
    if (z1 == tr->N) return NULL;
    for (; z1 < tr->N; z1++) if (tr->st[z1] == p7T_M) break;
    if (z1 == tr->N) return NULL;
    for (z2 = z1; z2 < tr->N; z2++) if (tr->st[z2] == p7T_E) break;
    for (; z2 >= 0; z2--) if (tr->st[z2] == p7T_M) break;
    if (z2 == -1) return NULL;
  }

  span = z2 - z1 + 1;
  if (span <= 0) return NULL;

  ESL_ALLOC(ad, sizeof(P7_ALIDISPLAY));
  memset(ad, 0, sizeof(*ad));
  cap_bytes = sizeof(baclib_ali_meta_t) + (tls_emit_cigar ? ((size_t)span * sizeof(uint32_t)) : 0u);
  ESL_ALLOC(ad->mem, cap_bytes);
  ad->memsize = (int)cap_bytes;

  meta = (baclib_ali_meta_t *)ad->mem;
  cig  = (uint32_t *)(ad->mem + sizeof(baclib_ali_meta_t));

  for (z = z1; z <= z2; z++) {
    int st = tr->st[z];
    int k  = tr->k[z];
    int i  = tr->i[z];
    if (st == p7T_M) {
      char cons_c = (char)toupper((unsigned char)om->consensus[k]);
      ESL_DSQ x   = sq->dsq[i];
      char tgt_c  = (x < om->abc->Kp) ? (char)toupper((unsigned char)sym[x]) : 'X';
      if (tr->pp != NULL) {
        post_sum += (double)tr->pp[z];
        post_cnt++;
      }
      if (cons_c == tgt_c) {
        matches++;
        if (tls_emit_cigar) push_rle_cigar(cig, &n_ops, BACLIB_CIGAR_EQ);
      } else {
        mismatches++;
        if (tls_emit_cigar) push_rle_cigar(cig, &n_ops, BACLIB_CIGAR_X);
      }
    } else if (st == p7T_D) {
      gaps++;
      if (tls_emit_cigar) push_rle_cigar(cig, &n_ops, BACLIB_CIGAR_I);
    } else if (st == p7T_I) {
      gaps++;
      if (tr->pp != NULL) {
        post_sum += (double)tr->pp[z];
        post_cnt++;
      }
      if (tls_emit_cigar) push_rle_cigar(cig, &n_ops, BACLIB_CIGAR_D);
    }
  }

  meta->matches     = matches;
  meta->mismatches  = mismatches;
  meta->gaps        = gaps;
  meta->mean_post   = (post_cnt > 0) ? (float)(post_sum / (double)post_cnt) : 0.0f;
  if (meta->mean_post < 0.0f) meta->mean_post = 0.0f;
  if (meta->mean_post > 1.0f) meta->mean_post = 1.0f;
  meta->n_cigar_ops = n_ops;

  ad->N       = span;
  ad->hmmfrom = tr->k[z1];
  ad->hmmto   = tr->k[z2];
  ad->M       = om->M;
  ad->sqfrom  = tr->i[z1];
  ad->sqto    = tr->i[z2];
  ad->L       = sq->n;
  return ad;

ERROR:
  (void)status;
  if (ad != NULL) {
    free(ad->mem);
    free(ad);
  }
  return NULL;
}

void p7_alidisplay_Destroy(P7_ALIDISPLAY *ad) {
  if (ad == NULL) return;
  free(ad->mem);
  free(ad);
}

#define BACLIB_MAX_LUT_LEN 16384
static int     g_lut_ready = 0;
static float   g_null1_lut[BACLIB_MAX_LUT_LEN + 1];
static uint8_t g_tjb_b_lut[BACLIB_MAX_LUT_LEN + 1];

void hmmer_global_init(void) {
  int L;
  float scale_b;
  (void)esl_alphabet_GetAmino();
  p7_FLogsumInit();
  if (!g_lut_ready) {
    scale_b = (float)(3.0 / eslCONST_LOG2);
    g_null1_lut[0] = 0.0f;
    g_tjb_b_lut[0] = 0;
    for (L = 1; L <= BACLIB_MAX_LUT_LEN; L++) {
      float p1 = (float)L / (float)(L + 1);
      float sc = -1.0f * roundf(scale_b * logf(3.0f / (float)(L + 3)));
      g_null1_lut[L] = (float)((double)L * log((double)p1) + log(1.0 - (double)p1));
      g_tjb_b_lut[L] = (sc > 255.0f) ? 255u : (uint8_t)sc;
    }
    g_lut_ready = 1;
  }
}

/* Convert baclib transition order [0:MM, 1:IM, 2:MI, 3:DM, 4:II, 5:MD, 6:DD]
 * into HMMER3 P7_HMM transition order [0:MM, 1:MI, 2:MD, 3:IM, 4:II, 5:DM, 6:DD].
 */
static inline void copy_baclib_trans_to_p7(const float *b, float *dst) {
  dst[p7H_MM] = b[0];
  dst[p7H_MI] = b[2];
  dst[p7H_MD] = b[5];
  dst[p7H_IM] = b[1];
  dst[p7H_II] = b[4];
  dst[p7H_DM] = b[3];
  dst[p7H_DD] = b[6];
}

static P7_HMM *build_p7_hmm_from_soa(
    int M,
    const float *match_em,
    const float *ins_em,
    const float *trans_baclib,
    const float *entry_ins,
    const float *entry_trans_baclib,
    const float *compo_opt,
    const float *stats12_opt) {
  const ESL_ALPHABET *abc = esl_alphabet_GetAmino();
  P7_HMM *hmm = NULL;
  int k;

  if (M <= 0) return NULL;
  hmm = p7_hmm_Create(M, abc);
  if (hmm == NULL) return NULL;
  if (p7_hmm_SetName(hmm, "m") != eslOK) {
    p7_hmm_Destroy(hmm);
    return NULL;
  }

  copy_baclib_trans_to_p7(entry_trans_baclib, hmm->t[0]);
  hmm->t[0][p7H_DM] = 1.0f;
  hmm->t[0][p7H_DD] = 0.0f;
  memcpy(hmm->ins[0], entry_ins, 20 * sizeof(float));

  for (k = 1; k <= M; k++) {
    memcpy(hmm->mat[k], &match_em[(k - 1) * 20], 20 * sizeof(float));
    memcpy(hmm->ins[k], &ins_em[(k - 1) * 20], 20 * sizeof(float));
    copy_baclib_trans_to_p7(&trans_baclib[(k - 1) * 7], hmm->t[k]);
  }
  /* Enforce Plan7 terminal node-M invariants */
  hmm->t[M][p7H_MD] = 0.0f;
  hmm->t[M][p7H_DD] = 0.0f;
  hmm->t[M][p7H_DM] = 1.0f;

  if (p7_hmm_SetConsensus(hmm, NULL) != eslOK) {
    p7_hmm_Destroy(hmm);
    return NULL;
  }

  if (compo_opt != NULL && isfinite(compo_opt[0]) && compo_opt[0] >= 0.0f) {
    memcpy(hmm->compo, compo_opt, 20 * sizeof(float));
    hmm->flags |= p7H_COMPO;
  } else {
    if (p7_hmm_SetComposition(hmm) != eslOK) {
      p7_hmm_Destroy(hmm);
      return NULL;
    }
  }

  if (stats12_opt != NULL) {
    /* stats12 layout:
     * [0:fwd_lambda, 1:fwd_tau, 2:ga_seq, 3:ga_dom, 4:tc_seq, 5:tc_dom, 6:nc_seq, 7:nc_dom,
     *  8:msv_mu, 9:msv_lambda, 10:vit_mu, 11:vit_lambda]
     */
    if (isfinite(stats12_opt[2]) && isfinite(stats12_opt[3])) {
      hmm->cutoff[p7_GA1] = stats12_opt[2];
      hmm->cutoff[p7_GA2] = stats12_opt[3];
      hmm->flags |= p7H_GA;
    }
    if (isfinite(stats12_opt[4]) && isfinite(stats12_opt[5])) {
      hmm->cutoff[p7_TC1] = stats12_opt[4];
      hmm->cutoff[p7_TC2] = stats12_opt[5];
      hmm->flags |= p7H_TC;
    }
    if (isfinite(stats12_opt[6]) && isfinite(stats12_opt[7])) {
      hmm->cutoff[p7_NC1] = stats12_opt[6];
      hmm->cutoff[p7_NC2] = stats12_opt[7];
      hmm->flags |= p7H_NC;
    }
    if (isfinite(stats12_opt[0]) && stats12_opt[0] > 0.0f &&
        isfinite(stats12_opt[1]) &&
        isfinite(stats12_opt[8]) && isfinite(stats12_opt[9]) && stats12_opt[9] > 0.0f &&
        isfinite(stats12_opt[10]) && isfinite(stats12_opt[11]) && stats12_opt[11] > 0.0f) {
      hmm->evparam[p7_FLAMBDA] = stats12_opt[0];
      hmm->evparam[p7_FTAU]    = stats12_opt[1];
      hmm->evparam[p7_MMU]     = stats12_opt[8];
      hmm->evparam[p7_MLAMBDA] = stats12_opt[9];
      hmm->evparam[p7_VMU]     = stats12_opt[10];
      hmm->evparam[p7_VLAMBDA] = stats12_opt[11];
      hmm->flags |= p7H_STATS;
    }
  }
  return hmm;
}

int hmmer_calibrate_model(
    int M,
    const float *match_em,
    const float *ins_em,
    const float *trans_baclib,
    const float *entry_ins,
    const float *entry_trans_baclib,
    uint32_t seed,
    float *inout_compo,
    float *inout_stats12) {
  P7_HMM         *hmm = NULL;
  ESL_RANDOMNESS *rng = NULL;
  P7_BG          *bg  = NULL;
  int             need_ev = 0;
  int             rc = -1;

  hmmer_global_init();
  hmm = build_p7_hmm_from_soa(
      M, match_em, ins_em, trans_baclib, entry_ins, entry_trans_baclib, inout_compo, inout_stats12);
  if (hmm == NULL) return -1;

  memcpy(inout_compo, hmm->compo, 20 * sizeof(float));

  need_ev = !(hmm->flags & p7H_STATS);
  if (need_ev) {
    double lambda = 0.0, mmu = 0.0, vmu = 0.0, ftau = 0.0;
    P7_PROFILE  *gm = NULL;
    P7_OPROFILE *om = NULL;
    const ESL_ALPHABET *abc = esl_alphabet_GetAmino();

    rng = esl_randomness_CreateFast(seed == 0 ? 42u : seed);
    bg  = p7_bg_Create(abc);
    gm  = p7_profile_Create(hmm->M, abc);
    om  = p7_oprofile_Create(hmm->M, abc);
    if (rng == NULL || bg == NULL || gm == NULL || om == NULL) {
      p7_oprofile_Destroy(om);
      p7_profile_Destroy(gm);
      goto CLEANUP;
    }
    if (p7_ProfileConfig(hmm, bg, gm, 200, p7_LOCAL) != eslOK ||
        p7_oprofile_Convert(gm, om) != eslOK ||
        p7_Lambda(hmm, bg, &lambda) != eslOK ||
        p7_MSVMu(rng, om, bg, 200, 200, lambda, &mmu) != eslOK ||
        p7_ViterbiMu(rng, om, bg, 200, 200, lambda, &vmu) != eslOK) {
      p7_oprofile_Destroy(om);
      p7_profile_Destroy(gm);
      goto CLEANUP;
    }
    /* Preserve caller-supplied fwd_lambda / fwd_tau ONLY if caller also didn't ask for full calibration;
     * when MSV/Vit are missing, simulate ftau cleanly via p7_Tau so all 3 stages share consistent scale!
     */
    if (p7_Tau(rng, om, bg, 100, 200, lambda, 0.04, &ftau) != eslOK) {
      p7_oprofile_Destroy(om);
      p7_profile_Destroy(gm);
      goto CLEANUP;
    }
    inout_stats12[0]  = (float)lambda;
    inout_stats12[1]  = (float)ftau;
    inout_stats12[8]  = (float)mmu;
    inout_stats12[9]  = (float)lambda;
    inout_stats12[10] = (float)vmu;
    inout_stats12[11] = (float)lambda;

    p7_oprofile_Destroy(om);
    p7_profile_Destroy(gm);
  }
  rc = 0;

CLEANUP:
  p7_bg_Destroy(bg);
  esl_randomness_Destroy(rng);
  p7_hmm_Destroy(hmm);
  return rc;
}

/* Immutable Bank of Striped SIMD P7_OPROFILEs */
struct hmmer_bank_s {
  size_t        n_models;
  P7_OPROFILE **oms;
};

hmmer_bank_t *hmmer_bank_create(
    size_t n_models,
    const int32_t *offsets,
    const int32_t *lengths,
    const float *match_em,
    const float *ins_em,
    const float *trans_baclib,
    const float *entry_ins,
    const float *entry_trans_baclib,
    const float *compo,
    const float *stats12) {
  const ESL_ALPHABET *abc;
  hmmer_bank_t *bank = NULL;
  P7_BG        *bg   = NULL;
  ESL_RANDOMNESS *rng = NULL;
  size_t i;

  hmmer_global_init();
  abc = esl_alphabet_GetAmino();

  bank = (hmmer_bank_t *)calloc(1, sizeof(hmmer_bank_t));
  if (bank == NULL) return NULL;
  bank->n_models = n_models;
  if (n_models == 0) return bank;

  bank->oms = (P7_OPROFILE **)calloc(n_models, sizeof(P7_OPROFILE *));
  bg        = p7_bg_Create(abc);
  if (bank->oms == NULL || bg == NULL) {
    p7_bg_Destroy(bg);
    hmmer_bank_destroy(bank);
    return NULL;
  }

  for (i = 0; i < n_models; i++) {
    int32_t off = offsets[i];
    int32_t M   = lengths[i];
    float   local_compo[20];
    float   local_stats[12];
    P7_HMM     *hmm = NULL;
    P7_PROFILE *gm  = NULL;
    P7_OPROFILE *om = NULL;

    if (M <= 0) continue;
    memcpy(local_compo, &compo[i * 20], 20 * sizeof(float));
    memcpy(local_stats, &stats12[i * 12], 12 * sizeof(float));

    hmm = build_p7_hmm_from_soa(
        M,
        &match_em[(size_t)off * 20],
        &ins_em[(size_t)off * 20],
        &trans_baclib[(size_t)off * 7],
        &entry_ins[i * 20],
        &entry_trans_baclib[i * 7],
        local_compo,
        local_stats);
    if (hmm == NULL) {
      p7_bg_Destroy(bg);
      esl_randomness_Destroy(rng);
      hmmer_bank_destroy(bank);
      return NULL;
    }

    gm = p7_profile_Create(M, abc);
    om = p7_oprofile_Create(M, abc);
    if (gm == NULL || om == NULL ||
        p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL) != eslOK ||
        p7_oprofile_Convert(gm, om) != eslOK) {
      p7_oprofile_Destroy(om);
      p7_profile_Destroy(gm);
      p7_hmm_Destroy(hmm);
      p7_bg_Destroy(bg);
      esl_randomness_Destroy(rng);
      hmmer_bank_destroy(bank);
      return NULL;
    }

    if (!(hmm->flags & p7H_STATS)) {
      double lambda = 0.0, mmu = 0.0, vmu = 0.0, ftau = 0.0;
      if (rng == NULL) rng = esl_randomness_CreateFast(42u);
      esl_randomness_Init(rng, 42u);
      if (rng == NULL ||
          p7_Lambda(hmm, bg, &lambda) != eslOK ||
          p7_MSVMu(rng, om, bg, 200, 200, lambda, &mmu) != eslOK ||
          p7_ViterbiMu(rng, om, bg, 200, 200, lambda, &vmu) != eslOK ||
          p7_Tau(rng, om, bg, 100, 200, lambda, 0.04, &ftau) != eslOK) {
        p7_oprofile_Destroy(om);
        p7_profile_Destroy(gm);
        p7_hmm_Destroy(hmm);
        p7_bg_Destroy(bg);
        esl_randomness_Destroy(rng);
        hmmer_bank_destroy(bank);
        return NULL;
      }
      om->evparam[p7_FLAMBDA] = (float)lambda;
      om->evparam[p7_FTAU]    = (float)ftau;
      om->evparam[p7_MMU]     = (float)mmu;
      om->evparam[p7_MLAMBDA] = (float)lambda;
      om->evparam[p7_VMU]     = (float)vmu;
      om->evparam[p7_VLAMBDA] = (float)lambda;
    }

    p7_profile_Destroy(gm);
    p7_hmm_Destroy(hmm);
    bank->oms[i] = om;
  }

  esl_randomness_Destroy(rng);
  p7_bg_Destroy(bg);
  return bank;
}

void hmmer_bank_destroy(hmmer_bank_t *bank) {
  size_t i;
  if (bank == NULL) return;
  if (bank->oms != NULL) {
    for (i = 0; i < bank->n_models; i++) {
      p7_oprofile_Destroy(bank->oms[i]);
    }
    free(bank->oms);
  }
  free(bank);
}

size_t hmmer_bank_len(const hmmer_bank_t *bank) {
  return (bank == NULL) ? 0u : bank->n_models;
}

/* Per-Thread Reusable Pipeline Workspace */
struct hmmer_ws_s {
  P7_BG           *bg;
  P7_OMX          *oxf;
  P7_OMX          *oxb;
  P7_OMX          *fwd;
  P7_OMX          *bck;
  ESL_RANDOMNESS  *rng;
  P7_DOMAINDEF    *ddef;
  uint32_t         last_q_idx;
  double           last_f1;
  float            msv_min_bits;

  hmmer_hit_rec_t *hits;
  size_t           n_hits;
  size_t           cap_hits;

  uint32_t        *cigar_ops;
  size_t           n_cigar_ops;
  size_t           cap_cigar_ops;
};

hmmer_ws_t *hmmer_ws_create(uint32_t seed) {
  const ESL_ALPHABET *abc;
  hmmer_ws_t *ws;

  hmmer_global_init();
  abc = esl_alphabet_GetAmino();
  ws = (hmmer_ws_t *)calloc(1, sizeof(hmmer_ws_t));
  if (ws == NULL) return NULL;

  ws->bg   = p7_bg_Create(abc);
  ws->oxf  = p7_omx_Create(100, 0, 400);
  ws->oxb  = p7_omx_Create(100, 0, 400);
  ws->fwd  = p7_omx_Create(100, 100, 100);
  ws->bck  = p7_omx_Create(100, 100, 100);
  ws->rng  = esl_randomness_CreateFast(seed == 0 ? 42u : seed);
  ws->ddef = (ws->rng != NULL) ? p7_domaindef_Create(ws->rng) : NULL;
  if (ws->ddef != NULL) {
    ws->ddef->do_reseeding = (seed == 0) ? FALSE : TRUE;
  }
  ws->last_q_idx   = UINT32_MAX;
  ws->last_f1      = -999.0;
  ws->msv_min_bits = -1e30f;

  if (ws->bg == NULL || ws->oxf == NULL || ws->oxb == NULL ||
      ws->fwd == NULL || ws->bck == NULL || ws->rng == NULL || ws->ddef == NULL) {
    hmmer_ws_destroy(ws);
    return NULL;
  }
  return ws;
}

void hmmer_ws_destroy(hmmer_ws_t *ws) {
  if (ws == NULL) return;
  p7_domaindef_Destroy(ws->ddef);
  esl_randomness_Destroy(ws->rng);
  p7_omx_Destroy(ws->bck);
  p7_omx_Destroy(ws->fwd);
  p7_omx_Destroy(ws->oxb);
  p7_omx_Destroy(ws->oxf);
  p7_bg_Destroy(ws->bg);
  free(ws->hits);
  free(ws->cigar_ops);
  free(ws);
}

void hmmer_ws_reset_results(hmmer_ws_t *ws) {
  if (ws == NULL) return;
  ws->n_hits      = 0;
  ws->n_cigar_ops = 0;
}

static int ws_push_hit(
    hmmer_ws_t *ws,
    const hmmer_hit_rec_t *rec,
    const uint32_t *cig_ptr,
    uint32_t cig_len) {
  uint32_t cig_off = (uint32_t)ws->n_cigar_ops;
  if (cig_len > 0 && cig_ptr != NULL) {
    size_t need_c = ws->n_cigar_ops + (size_t)cig_len;
    if (need_c > ws->cap_cigar_ops) {
      size_t new_cap = (ws->cap_cigar_ops == 0) ? 256u : ws->cap_cigar_ops * 2u;
      uint32_t *grown;
      while (new_cap < need_c) new_cap *= 2u;
      grown = (uint32_t *)realloc(ws->cigar_ops, new_cap * sizeof(uint32_t));
      if (grown == NULL) return -1;
      ws->cigar_ops     = grown;
      ws->cap_cigar_ops = new_cap;
    }
    memcpy(&ws->cigar_ops[ws->n_cigar_ops], cig_ptr, (size_t)cig_len * sizeof(uint32_t));
    ws->n_cigar_ops += (size_t)cig_len;
  }

  if (ws->n_hits == ws->cap_hits) {
    size_t new_cap = (ws->cap_hits == 0) ? 128u : ws->cap_hits * 2u;
    hmmer_hit_rec_t *grown = (hmmer_hit_rec_t *)realloc(ws->hits, new_cap * sizeof(hmmer_hit_rec_t));
    if (grown == NULL) return -1;
    ws->hits     = grown;
    ws->cap_hits = new_cap;
  }
  ws->hits[ws->n_hits]         = *rec;
  ws->hits[ws->n_hits].cig_off = cig_off;
  ws->hits[ws->n_hits].cig_len = cig_len;
  ws->n_hits++;
  return 0;
}

int hmmer_ws_score_pair(
    hmmer_ws_t *ws,
    const hmmer_bank_t *bank,
    uint32_t q_idx,
    uint32_t t_idx,
    const uint8_t *dsq,
    int32_t L,
    double f1,
    double f2,
    double f3,
    int do_bias_filter,
    int do_null2,
    int multi_domain,
    int emit_cigar,
    double max_seq_lnp,
    float min_seq_bits,
    double max_dom_lnp,
    float min_dom_bits) {
  const P7_OPROFILE *base_om;
  P7_OPROFILE        om;
  ESL_SQ             sq;
  float              usc = 0.0f, vfsc = 0.0f, fwdsc = 0.0f;
  float              nullsc = 0.0f, filtersc = 0.0f, seqbias = 0.0f;
  float              seq_score, sum_score;
  double             P, seq_lnp;
  int                Ld, d, d2, best_d, status;
  char               empty_str[1] = {'\0'};

  if (ws == NULL || bank == NULL || q_idx >= bank->n_models || L <= 0 || L > 100000) return 0;
  base_om = bank->oms[q_idx];
  if (base_om == NULL) return 0;

  /* Shallow stack clone sharing all read-only SIMD stripe arrays (`rbv`, `sbv`, `rwv`, `twv`, `rfv`, `tfv`) */
  om       = *base_om;
  om.clone = 1;

  /* Configure composition bias filter + precompute exact MSV bit floor once per query model change */
  if (ws->last_q_idx != q_idx || ws->last_f1 != f1) {
    if (do_bias_filter && ws->last_q_idx != q_idx) {
      p7_bg_SetFilter(ws->bg, om.M, om.compo);
    }
    ws->last_q_idx = q_idx;
    ws->last_f1    = f1;
    if (f1 <= 0.0) {
      ws->msv_min_bits = 1e30f;
    } else if (f1 >= 1.0) {
      ws->msv_min_bits = -1e30f;
    } else {
      double y = -log(-log(1.0 - f1));
      ws->msv_min_bits = (float)((double)om.evparam[p7_MMU] + y / (double)om.evparam[p7_MLAMBDA]) - 1e-3f;
    }
  }

  /* Fast O(1) LUT setup for `nullsc` and `om.tjb_b` (deferring ReconfigRestLength until MSV + Bias pass!) */
  if (L <= BACLIB_MAX_LUT_LEN) {
    nullsc   = g_null1_lut[L];
    om.tjb_b = g_tjb_b_lut[L];
  } else {
    p7_bg_SetLength(ws->bg, L);
    p7_bg_NullOne(ws->bg, dsq, L, &nullsc);
    p7_oprofile_ReconfigMSVLength(&om, L);
  }

  if (p7_omx_GrowTo(ws->oxf, om.M, 0, L) != eslOK) return -1;

  /* Stage 1: 16-lane uint8 MSVFilter */
  p7_MSVFilter(dsq, L, &om, ws->oxf, &usc);
  seq_score = (usc - nullsc) * (float)eslCONST_LOG2R;
  if (seq_score < ws->msv_min_bits) return 0;
  P = esl_gumbel_surv((double)seq_score, (double)om.evparam[p7_MMU], (double)om.evparam[p7_MLAMBDA]);
  if (P > f1) return 0;

  p7_bg_SetLength(ws->bg, L);

  /* Stage 1b: 2-state Composition Bias Filter */
  if (do_bias_filter) {
    p7_bg_FilterScore(ws->bg, dsq, L, &filtersc);
    seq_score = (usc - filtersc) * (float)eslCONST_LOG2R;
    if (seq_score < ws->msv_min_bits) return 0;
    P = esl_gumbel_surv((double)seq_score, (double)om.evparam[p7_MMU], (double)om.evparam[p7_MLAMBDA]);
    if (P > f1) return 0;
  } else {
    filtersc = nullsc;
  }

  /* Configure Vit/Fwd length transitions ONLY for the ~1% of pairs surviving MSV + Bias */
  p7_oprofile_ReconfigRestLength(&om, L);

  /* Stage 2: 8-lane int16 ViterbiFilter */
  if (P > f2) {
    p7_ViterbiFilter(dsq, L, &om, ws->oxf, &vfsc);
    seq_score = (vfsc - filtersc) * (float)eslCONST_LOG2R;
    P = esl_gumbel_surv((double)seq_score, (double)om.evparam[p7_VMU], (double)om.evparam[p7_VLAMBDA]);
    if (P > f2) return 0;
  }

  /* Stage 3: 4-lane float32 ForwardParser */
  p7_ForwardParser(dsq, L, &om, ws->oxf, &fwdsc);
  seq_score = (fwdsc - filtersc) * (float)eslCONST_LOG2R;
  P = esl_exp_surv((double)seq_score, (double)om.evparam[p7_FTAU], (double)om.evparam[p7_FLAMBDA]);
  if (P > f3) return 0;

  /* Conservative pre-Domaindef Forward upper bound:
   *  1. Full-sequence score: `seqbias = log(1 + omega * exp(sum n2sc)) >= 0`, so
   *     `seq_score = (fwdsc - nullsc - seqbias) / ln(2) <= (fwdsc - nullsc) / ln(2)`.
   *  2. Multi-domain sum score: in Plan7 `P7_OPROFILE`, non-homologous `N/C/J` states have
   *     `0.0` log-odds emission and strictly negative transition log-probs, so the sum of
   *     retained positive-envelope sub-paths plus null1 complement `(L - Ld) * log(p1)`
   *     is bounded above by `fwdsc` up to single-precision rescaling/logsum rounding.
   * Adding `+ 2.0f` bits provides >10^4x float32 rounding slack while skipping BackwardParser +
   * stochastic traceback on twilight hits that cannot reach `min_seq_bits` / `max_seq_lnp`.
   */
  {
    float ub_bits = ((fwdsc - nullsc) * (float)eslCONST_LOG2R) + 2.0f;
    if (ub_bits < min_seq_bits) return 0;
    if (esl_exp_logsurv((double)ub_bits, (double)om.evparam[p7_FTAU], (double)om.evparam[p7_FLAMBDA]) > max_seq_lnp) {
      return 0;
    }
  }

  /* Stage 4: BackwardParser + Posterior Multi-Domain Definition (`p7_domaindef`) */
  if (p7_omx_GrowTo(ws->oxb, om.M, 0, L) != eslOK) return -1;
  p7_BackwardParser(dsq, L, &om, ws->oxf, ws->oxb, NULL);

  memset(&sq, 0, sizeof(sq));
  sq.name   = empty_str;
  sq.acc    = empty_str;
  sq.desc   = empty_str;
  sq.source = empty_str;
  sq.dsq    = (ESL_DSQ *)dsq;
  sq.n      = L;
  sq.start  = 1;
  sq.end    = L;
  sq.W      = L;
  sq.L      = L;
  sq.abc    = om.abc;

  p7_domaindef_Reuse(ws->ddef);
  tls_emit_cigar = emit_cigar;
  status = p7_domaindef_ByPosteriorHeuristics(
      &sq, NULL, &om, ws->oxf, ws->oxb, ws->fwd, ws->bck, ws->ddef, ws->bg, FALSE, NULL, NULL, NULL);
  if (status != eslOK || ws->ddef->nregions == 0 || ws->ddef->nenvelopes == 0 || ws->ddef->ndom == 0) {
    p7_domaindef_Reuse(ws->ddef);
    return 0;
  }

  /* Null2-corrected per-sequence score + sum-of-domains reconstruction score (verbatim p7_Pipeline lines 777-831) */
  if (do_null2) {
    seqbias = esl_vec_FSum(ws->ddef->n2sc, L + 1);
    seqbias = p7_FLogsum(0.0f, logf(ws->bg->omega) + seqbias);
  } else {
    seqbias = 0.0f;
  }
  seq_score = (fwdsc - (nullsc + seqbias)) / (float)eslCONST_LOG2;

  sum_score = 0.0f;
  seqbias   = 0.0f;
  Ld        = 0;
  if (do_null2) {
    for (d = 0; d < ws->ddef->ndom; d++) {
      if (ws->ddef->dcl[d].envsc - ws->ddef->dcl[d].domcorrection > 0.0f) {
        sum_score += ws->ddef->dcl[d].envsc;
        Ld        += (int)(ws->ddef->dcl[d].jenv - ws->ddef->dcl[d].ienv + 1);
        seqbias   += ws->ddef->dcl[d].domcorrection;
      }
    }
    seqbias = p7_FLogsum(0.0f, logf(ws->bg->omega) + seqbias);
  } else {
    for (d = 0; d < ws->ddef->ndom; d++) {
      if (ws->ddef->dcl[d].envsc > 0.0f) {
        sum_score += ws->ddef->dcl[d].envsc;
        Ld        += (int)(ws->ddef->dcl[d].jenv - ws->ddef->dcl[d].ienv + 1);
      }
    }
  }
  sum_score += (float)(L - Ld) * logf((float)L / (float)(L + 3));
  sum_score  = (sum_score - (nullsc + seqbias)) / (float)eslCONST_LOG2;
  if (Ld > 0 && sum_score > seq_score) {
    seq_score = sum_score;
  }

  seq_lnp = esl_exp_logsurv((double)seq_score, (double)om.evparam[p7_FTAU], (double)om.evparam[p7_FLAMBDA]);
  if (seq_lnp > max_seq_lnp || seq_score < min_seq_bits) {
    p7_domaindef_Reuse(ws->ddef);
    return 0;
  }

  /* Score individual domains (verbatim p7_Pipeline lines 878-887) */
  best_d = 0;
  for (d = 0; d < ws->ddef->ndom; d++) {
    P7_DOMAIN *dom = &ws->ddef->dcl[d];
    int dom_len = (int)(dom->jenv - dom->ienv + 1);
    float raw_nats = dom->envsc + (float)(L - dom_len) * logf((float)L / (float)(L + 3));
    dom->dombias  = do_null2 ? p7_FLogsum(0.0f, logf(ws->bg->omega) + dom->domcorrection) : 0.0f;
    dom->bitscore = (raw_nats - (nullsc + dom->dombias)) / (float)eslCONST_LOG2;
    dom->lnP      = esl_exp_logsurv((double)dom->bitscore, (double)om.evparam[p7_FTAU], (double)om.evparam[p7_FLAMBDA]);
    dom->is_reported = 1;
    if (dom->bitscore > ws->ddef->dcl[best_d].bitscore) best_d = d;
  }

  /* Workaround #h74 (p7_tophits_RemoveDuplicates): suppress duplicate identical alignments across envelopes */
  for (d = 0; d < ws->ddef->ndom; d++) {
    P7_DOMAIN *di = &ws->ddef->dcl[d];
    if (!di->is_reported || di->ad == NULL) continue;
    for (d2 = d + 1; d2 < ws->ddef->ndom; d2++) {
      P7_DOMAIN *dj = &ws->ddef->dcl[d2];
      if (!dj->is_reported || dj->ad == NULL) continue;
      if (di->iali == dj->iali && di->jali == dj->jali &&
          di->ad->hmmfrom == dj->ad->hmmfrom && di->ad->hmmto == dj->ad->hmmto) {
        if (di->bitscore >= dj->bitscore) dj->is_reported = 0;
        else                              { di->is_reported = 0; break; }
      }
    }
  }

  for (d = 0; d < ws->ddef->ndom; d++) {
    const P7_DOMAIN         *dom;
    const P7_ALIDISPLAY     *ad;
    const baclib_ali_meta_t *meta;
    const uint32_t          *cig_ptr;
    hmmer_hit_rec_t          rec;

    if (!multi_domain && d != best_d) continue;
    dom = &ws->ddef->dcl[d];
    if (!dom->is_reported || dom->ad == NULL) continue;
    if (dom->lnP > max_dom_lnp || dom->bitscore < min_dom_bits) continue;

    ad   = dom->ad;
    meta = (const baclib_ali_meta_t *)ad->mem;
    cig_ptr = (emit_cigar && meta->n_cigar_ops > 0)
                  ? (const uint32_t *)(ad->mem + sizeof(baclib_ali_meta_t))
                  : NULL;

    rec.q_idx         = q_idx;
    rec.t_idx         = t_idx;
    rec.bit_score     = dom->bitscore;
    rec.null2_bits    = dom->dombias / (float)eslCONST_LOG2;
    rec.seq_bit_score = seq_score;
    rec.dom_lnp       = dom->lnP;
    rec.seq_lnp       = seq_lnp;
    rec.mean_post     = meta->mean_post;
    rec.matches       = meta->matches;
    rec.mismatches    = meta->mismatches;
    rec.gaps          = meta->gaps;
    rec.q_start       = ad->hmmfrom - 1;
    rec.q_end         = ad->hmmto;
    rec.t_start       = (int32_t)ad->sqfrom - 1;
    rec.t_end         = (int32_t)ad->sqto;
    rec.env_start     = (int32_t)dom->ienv - 1;
    rec.env_end       = (int32_t)dom->jenv;
    rec.cig_off       = 0;
    rec.cig_len       = 0;

    if (ws_push_hit(ws, &rec, cig_ptr, emit_cigar ? meta->n_cigar_ops : 0u) != 0) {
      p7_domaindef_Reuse(ws->ddef);
      return -1;
    }
  }

  p7_domaindef_Reuse(ws->ddef);
  return 1;
}

size_t hmmer_ws_num_hits(const hmmer_ws_t *ws) {
  return (ws == NULL) ? 0u : ws->n_hits;
}

const hmmer_hit_rec_t *hmmer_ws_hits_ptr(const hmmer_ws_t *ws) {
  return (ws == NULL) ? NULL : ws->hits;
}

size_t hmmer_ws_num_cigar_ops(const hmmer_ws_t *ws) {
  return (ws == NULL) ? 0u : ws->n_cigar_ops;
}

const uint32_t *hmmer_ws_cigar_ops_ptr(const hmmer_ws_t *ws) {
  return (ws == NULL) ? NULL : ws->cigar_ops;
}
