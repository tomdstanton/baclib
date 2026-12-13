/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#ifndef PRODIGAL_NODE_H_
#define PRODIGAL_NODE_H_

#include <math.h>
#include <stdint.h>
#include "sequence.h"
#include "training.h"

#define STT_NOD 100000
#define MIN_GENE 90
#define MIN_EDGE_GENE 60
#define MAX_SAM_OVLP 60
#define ST_WINDOW 60
#define OPER_DIST 60
#define EDGE_BONUS 0.74
#define EDGE_UPS -1.00
#define META_PEN 7.5

struct _motif {
  int ndx;
  int len;
  int spacer;
  int spacendx;
  double score;
};

struct _node {
  struct _motif mot;
  double gc_score[3];
  double cscore;
  double uscore;
  double tscore;
  double rscore;
  double sscore;
  double score;
  int star_ptr[3];
  int traceb;
  int tracef;
  int ndx;
  int stop_val;
  int type;
  int edge;
  int strand;
  int gc_bias;
  int rbs[2];
  int ov_mark;
  int elim;
};

int add_nodes_dyn(const unsigned char *seq, const unsigned char *rseq, int slen,
                  struct _node **nodes_ptr, int *nodes_cap, int closed,
                  const mask *mlist, int nm, const struct _training *tinf,
                  const struct _prodigal_cfg *cfg);
void reset_node_scores(struct _node *nod, int nn);
int compare_nodes(const void *v1, const void *v2);

void record_overlapping_starts(struct _node *nod, int nn,
                               const struct _training *tinf, int flag,
                               int max_overlap);
int record_gc_bias(const int *gc, struct _node *nod, int nn,
                   struct _training *tinf);

int calc_dicodon_gene(struct _training *tinf, const unsigned char *seq,
                      const unsigned char *rseq, int slen,
                      const struct _node *nod, int dbeg);

void score_nodes(const unsigned char *seq, const unsigned char *rseq, int slen,
                 struct _node *nod, int nn, const struct _training *tinf,
                 int closed, int is_meta);
void raw_coding_score(const unsigned char *seq, const unsigned char *rseq,
                      int slen, struct _node *nod, int nn,
                      const struct _training *tinf);
void rbs_score(const unsigned char *seq, const unsigned char *rseq, int slen,
               struct _node *nod, int nn, const struct _training *tinf);
void score_upstream_composition(const unsigned char *seq, int slen,
                                struct _node *nod,
                                const struct _training *tinf);

void determine_sd_usage(struct _training *tinf);

double intergenic_mod(const struct _node *n1, const struct _node *n2,
                      const struct _training *tinf);

void train_starts_sd(const unsigned char *seq, const unsigned char *rseq,
                     int slen, struct _node *nod, int nn,
                     struct _training *tinf);
int train_starts_nonsd(const unsigned char *seq, const unsigned char *rseq,
                       int slen, struct _node *nod, int nn,
                       struct _training *tinf);

void count_upstream_composition(const unsigned char *seq, int slen, int strand,
                                int pos, struct _training *tinf);

void build_coverage_map(double real[4][4][4096], int good[4][4][4096],
                        double ng, int stage);
void find_best_upstream_motif(const struct _training *tinf,
                              const unsigned char *seq,
                              const unsigned char *rseq, int slen,
                              struct _node *nod, int stage);
void update_motif_counts(double mcnt[4][4][4096], double *zero,
                         const unsigned char *seq, const unsigned char *rseq,
                         int slen, const struct _node *nod, int stage);

int cross_mask(int x, int y, const mask *mlist, int nm);

double dmax(double x, double y);
double dmin(double x, double y);

#endif
