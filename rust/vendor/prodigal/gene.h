/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#ifndef PRODIGAL_GENE_H_
#define PRODIGAL_GENE_H_

#include <stdint.h>
#include "dprog.h"
#include "metagenomic.h"
#include "node.h"
#include "training.h"

struct _gene {
  int begin;      /* 1-based inclusive left coordinate */
  int end;        /* 1-based inclusive right coordinate */
  int start_ndx;  /* Index of 5' start node in nodes array */
  int stop_ndx;   /* Index of 3' stop node in nodes array */
};

struct _prodigal_gene_out {
  int start_0;         /* 0-based inclusive start = begin - 1 */
  int end_0;           /* 0-based half-open end = end */
  int8_t strand;       /* +1 or -1 */
  uint8_t partial_5p;  /* 1 if 5' start node is an edge node */
  uint8_t partial_3p;  /* 1 if 3' stop node is an edge node */
  uint8_t trans_table; /* NCBI genetic code table used (1, 4, or 11) */
  float score;         /* cscore + sscore */
};

struct _prodigal_workspace {
  struct _node *nodes;
  int nodes_cap;
  struct _gene *genes;
  int genes_cap;
  struct _prodigal_gene_out *out_genes;
  int out_cap;
  struct _prodigal_dp_buf dp;
};

void prodigal_ws_init(struct _prodigal_workspace *ws, int simd_mode);
void prodigal_ws_free(struct _prodigal_workspace *ws);

int add_genes_dyn(struct _gene **glist_ptr, int *gcap_ptr,
                  const struct _node *nod, int nn, int dbeg);
void tweak_final_starts(struct _gene *genes, int ng, const struct _node *nod,
                        int nn, const struct _training *tinf, int max_overlap);

int prodigal_train_sequence(const unsigned char *seq,
                            const unsigned char *rseq, int slen, double gc,
                            int closed, const mask *mlist, int nm,
                            const struct _prodigal_cfg *cfg, int trans_table,
                            int force_nonsd, double start_weight,
                            int simd_mode, struct _training *out_tinf);

int prodigal_predict_single(struct _prodigal_workspace *ws,
                            const unsigned char *seq,
                            const unsigned char *rseq, int slen, int closed,
                            const mask *mlist, int nm,
                            const struct _prodigal_cfg *cfg,
                            const struct _training *tinf);

int prodigal_predict_meta(struct _prodigal_workspace *ws,
                          const unsigned char *seq,
                          const unsigned char *rseq, int slen, double gc,
                          int closed, const mask *mlist, int nm,
                          const struct _prodigal_cfg *cfg,
                          const struct _metagenomic_bin *meta_bins);

int prodigal_predict_meta_bin(struct _prodigal_workspace *ws,
                              const unsigned char *seq,
                              const unsigned char *rseq, int slen, int closed,
                              const mask *mlist, int nm,
                              const struct _prodigal_cfg *cfg,
                              const struct _training *tinf,
                              double *out_path_score);

#endif
