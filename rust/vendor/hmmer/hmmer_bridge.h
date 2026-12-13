/* Thread-safe C ABI bridge to vendored Easel-free HMMER 3.4 SIMD kernels (BSD-3-Clause). */
#ifndef BACLIB_HMMER_BRIDGE_H_
#define BACLIB_HMMER_BRIDGE_H_

#include <stddef.h>
#include <stdint.h>

typedef struct hmmer_bank_s hmmer_bank_t;
typedef struct hmmer_ws_s   hmmer_ws_t;

typedef struct {
  uint32_t q_idx;
  uint32_t t_idx;
  float    bit_score;
  float    null2_bits;
  float    seq_bit_score;
  double   dom_lnp;
  double   seq_lnp;
  float    mean_post;
  int32_t  matches;
  int32_t  mismatches;
  int32_t  gaps;
  int32_t  q_start;
  int32_t  q_end;
  int32_t  t_start;
  int32_t  t_end;
  int32_t  env_start;
  int32_t  env_end;
  uint32_t cig_off;
  uint32_t cig_len;
} hmmer_hit_rec_t;

void hmmer_global_init(void);

int hmmer_calibrate_model(
    int M,
    const float *match_em,
    const float *ins_em,
    const float *trans_baclib,
    const float *entry_ins,
    const float *entry_trans_baclib,
    uint32_t seed,
    float *inout_compo,
    float *inout_stats12);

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
    const float *stats12);

void   hmmer_bank_destroy(hmmer_bank_t *bank);
size_t hmmer_bank_len(const hmmer_bank_t *bank);

hmmer_ws_t *hmmer_ws_create(uint32_t seed);
void        hmmer_ws_destroy(hmmer_ws_t *ws);
void        hmmer_ws_reset_results(hmmer_ws_t *ws);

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
    float min_dom_bits);

size_t                 hmmer_ws_num_hits(const hmmer_ws_t *ws);
const hmmer_hit_rec_t *hmmer_ws_hits_ptr(const hmmer_ws_t *ws);
size_t                 hmmer_ws_num_cigar_ops(const hmmer_ws_t *ws);
const uint32_t        *hmmer_ws_cigar_ops_ptr(const hmmer_ws_t *ws);

#endif /* BACLIB_HMMER_BRIDGE_H_ */
