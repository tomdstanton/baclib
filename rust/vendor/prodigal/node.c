/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include "node.h"

static int ensure_node_cap(struct _node **nodes_ptr, int *nodes_cap, int need) {
  int new_cap;
  struct _node *grown;
  if (need <= *nodes_cap) return 0;
  new_cap = (*nodes_cap > 0) ? *nodes_cap : 256;
  while (new_cap < need) {
    if (new_cap > 1073741823) return -1;
    new_cap *= 2;
  }
  grown = (struct _node *)realloc(*nodes_ptr,
                                  (size_t)new_cap * sizeof(struct _node));
  if (grown == NULL) return -1;
  *nodes_ptr = grown;
  *nodes_cap = new_cap;
  return 0;
}

static inline void init_added_node(struct _node *nd, int ndx, int type,
                                   int strand, int stop_val, int edge) {
  memset(nd, 0, sizeof(struct _node));
  nd->ndx = ndx;
  nd->type = type;
  nd->strand = strand;
  nd->stop_val = stop_val;
  nd->edge = edge;
  nd->traceb = -1;
  nd->tracef = -1;
  nd->ov_mark = -1;
  nd->star_ptr[0] = -1;
  nd->star_ptr[1] = -1;
  nd->star_ptr[2] = -1;
}

int add_nodes_dyn(const unsigned char *seq, const unsigned char *rseq, int slen,
                  struct _node **nodes_ptr, int *nodes_cap, int closed,
                  const mask *mlist, int nm, const struct _training *tinf,
                  const struct _prodigal_cfg *cfg) {
  int i, nn = 0, last[3], saw_start[3], min_dist[3];
  int slmod = 0;
  int min_gene = cfg->min_gene;
  int min_edge = cfg->min_edge_gene;
  struct _node *nodes;

  if (slen < 3) return 0;
  if (ensure_node_cap(nodes_ptr, nodes_cap, (slen / 8) + 64) != 0) return -1;
  nodes = *nodes_ptr;

  /* Forward strand nodes */
  slmod = slen % 3;
  for (i = 0; i < 3; i++) {
    last[(i + slmod) % 3] = slen + i;
    saw_start[i % 3] = 0;
    min_dist[i % 3] = min_edge;
    if (closed == 0) {
      while (last[(i + slmod) % 3] + 2 > slen - 1) last[(i + slmod) % 3] -= 3;
    }
  }
  for (i = slen - 3; i >= 0; i--) {
    if (is_stop(seq, i, tinf) == 1) {
      if (saw_start[i % 3] == 1) {
        if (nn + 4 > *nodes_cap) {
          if (ensure_node_cap(nodes_ptr, nodes_cap, nn + 64) != 0) return -1;
          nodes = *nodes_ptr;
        }
        init_added_node(&nodes[nn], last[i % 3], STOP, 1, i,
                        (last[i % 3] >= slen - 2 ||
                         is_stop(seq, last[i % 3], tinf) == 0)
                            ? 1
                            : 0);
        nn++;
      }
      min_dist[i % 3] = min_gene;
      last[i % 3] = i;
      saw_start[i % 3] = 0;
      continue;
    }
    if (last[i % 3] >= slen) continue;

    if (nn + 4 > *nodes_cap) {
      if (ensure_node_cap(nodes_ptr, nodes_cap, nn + 64) != 0) return -1;
      nodes = *nodes_ptr;
    }

    if (is_start(seq, i, tinf) == 1 && ((last[i % 3] - i + 3) >= min_dist[i % 3])
        && cross_mask(i, last[i % 3], mlist, nm) == 0) {
      int st_kind = is_atg(seq, i) ? ATG : (is_gtg(seq, i) ? GTG : TTG);
      init_added_node(&nodes[nn], i, st_kind, 1, last[i % 3], 0);
      saw_start[i % 3] = 1;
      nn++;
    } else if (i <= 2 && closed == 0 && ((last[i % 3] - i) > min_edge) &&
               cross_mask(i, last[i % 3], mlist, nm) == 0) {
      init_added_node(&nodes[nn], i, ATG, 1, last[i % 3], 1);
      saw_start[i % 3] = 1;
      nn++;
    }
  }
  if (nn + 4 > *nodes_cap) {
    if (ensure_node_cap(nodes_ptr, nodes_cap, nn + 16) != 0) return -1;
    nodes = *nodes_ptr;
  }
  for (i = 0; i < 3; i++) {
    if (saw_start[i % 3] == 1) {
      init_added_node(&nodes[nn], last[i % 3], STOP, 1, i - 6,
                      (last[i % 3] >= slen - 2 ||
                       is_stop(seq, last[i % 3], tinf) == 0)
                          ? 1
                          : 0);
      nn++;
    }
  }

  /* Reverse strand nodes */
  for (i = 0; i < 3; i++) {
    last[(i + slmod) % 3] = slen + i;
    saw_start[i % 3] = 0;
    min_dist[i % 3] = min_edge;
    if (closed == 0) {
      while (last[(i + slmod) % 3] + 2 > slen - 1) last[(i + slmod) % 3] -= 3;
    }
  }
  for (i = slen - 3; i >= 0; i--) {
    if (is_stop(rseq, i, tinf) == 1) {
      if (saw_start[i % 3] == 1) {
        if (nn + 4 > *nodes_cap) {
          if (ensure_node_cap(nodes_ptr, nodes_cap, nn + 64) != 0) return -1;
          nodes = *nodes_ptr;
        }
        init_added_node(&nodes[nn], slen - last[i % 3] - 1, STOP, -1,
                        slen - i - 1,
                        (last[i % 3] >= slen - 2 ||
                         is_stop(rseq, last[i % 3], tinf) == 0)
                            ? 1
                            : 0);
        nn++;
      }
      min_dist[i % 3] = min_gene;
      last[i % 3] = i;
      saw_start[i % 3] = 0;
      continue;
    }
    if (last[i % 3] >= slen) continue;

    if (nn + 4 > *nodes_cap) {
      if (ensure_node_cap(nodes_ptr, nodes_cap, nn + 64) != 0) return -1;
      nodes = *nodes_ptr;
    }

    if (is_start(rseq, i, tinf) == 1 &&
        ((last[i % 3] - i + 3) >= min_dist[i % 3]) &&
        cross_mask(slen - last[i % 3] - 1, slen - i - 1, mlist, nm) == 0) {
      int st_kind = is_atg(rseq, i) ? ATG : (is_gtg(rseq, i) ? GTG : TTG);
      init_added_node(&nodes[nn], slen - i - 1, st_kind, -1,
                      slen - last[i % 3] - 1, 0);
      saw_start[i % 3] = 1;
      nn++;
    } else if (i <= 2 && closed == 0 && ((last[i % 3] - i) > min_edge) &&
               cross_mask(slen - last[i % 3] - 1, slen - i - 1, mlist, nm) ==
                   0) {
      init_added_node(&nodes[nn], slen - i - 1, ATG, -1,
                      slen - last[i % 3] - 1, 1);
      saw_start[i % 3] = 1;
      nn++;
    }
  }
  if (nn + 4 > *nodes_cap) {
    if (ensure_node_cap(nodes_ptr, nodes_cap, nn + 16) != 0) return -1;
    nodes = *nodes_ptr;
  }
  for (i = 0; i < 3; i++) {
    if (saw_start[i % 3] == 1) {
      init_added_node(&nodes[nn], slen - last[i % 3] - 1, STOP, -1,
                      slen - i + 5,
                      (last[i % 3] >= slen - 2 ||
                       is_stop(rseq, last[i % 3], tinf) == 0)
                          ? 1
                          : 0);
      nn++;
    }
  }
  return nn;
}

void reset_node_scores(struct _node *nod, int nn) {
  int i, j;
  for (i = 0; i < nn; i++) {
    for (j = 0; j < 3; j++) {
      nod[i].star_ptr[j] = 0;
      nod[i].gc_score[j] = 0.0;
    }
    for (j = 0; j < 2; j++) nod[i].rbs[j] = 0;
    nod[i].score = 0.0;
    nod[i].cscore = 0.0;
    nod[i].sscore = 0.0;
    nod[i].rscore = 0.0;
    nod[i].tscore = 0.0;
    nod[i].uscore = 0.0;
    nod[i].traceb = -1;
    nod[i].tracef = -1;
    nod[i].ov_mark = -1;
    nod[i].elim = 0;
    nod[i].gc_bias = 0;
    memset(&nod[i].mot, 0, sizeof(struct _motif));
  }
}

void record_overlapping_starts(struct _node *nod, int nn,
                               const struct _training *tinf, int flag,
                               int max_overlap) {
  int i, j;
  double max_sc;

  for (i = 0; i < nn; i++) {
    for (j = 0; j < 3; j++) nod[i].star_ptr[j] = -1;
    if (nod[i].type != STOP || nod[i].edge == 1) continue;
    if (nod[i].strand == 1) {
      max_sc = -100.0;
      for (j = i + 3; j >= 0; j--) {
        if (j >= nn || nod[j].ndx > nod[i].ndx + 2) continue;
        if (nod[j].ndx + max_overlap < nod[i].ndx) break;
        if (nod[j].strand == 1 && nod[j].type != STOP) {
          if (nod[j].stop_val <= nod[i].ndx) continue;
          if (flag == 0 && nod[i].star_ptr[(nod[j].ndx) % 3] == -1) {
            nod[i].star_ptr[(nod[j].ndx) % 3] = j;
          } else if (flag == 1 &&
                     (nod[j].cscore + nod[j].sscore +
                          intergenic_mod(&nod[i], &nod[j], tinf) >
                      max_sc)) {
            nod[i].star_ptr[(nod[j].ndx) % 3] = j;
            max_sc = nod[j].cscore + nod[j].sscore +
                     intergenic_mod(&nod[i], &nod[j], tinf);
          }
        }
      }
    } else {
      max_sc = -100.0;
      for (j = i - 3; j < nn; j++) {
        if (j < 0 || nod[j].ndx < nod[i].ndx - 2) continue;
        if (nod[j].ndx - max_overlap > nod[i].ndx) break;
        if (nod[j].strand == -1 && nod[j].type != STOP) {
          if (nod[j].stop_val >= nod[i].ndx) continue;
          if (flag == 0 && nod[i].star_ptr[(nod[j].ndx) % 3] == -1) {
            nod[i].star_ptr[(nod[j].ndx) % 3] = j;
          } else if (flag == 1 &&
                     (nod[j].cscore + nod[j].sscore +
                          intergenic_mod(&nod[j], &nod[i], tinf) >
                      max_sc)) {
            nod[i].star_ptr[(nod[j].ndx) % 3] = j;
            max_sc = nod[j].cscore + nod[j].sscore +
                     intergenic_mod(&nod[j], &nod[i], tinf);
          }
        }
      }
    }
  }
}

int record_gc_bias(const int *gc, struct _node *nod, int nn,
                   struct _training *tinf) {
  int i, j, ctr[3][3], last[3] = {0, 0, 0}, frmod, fr, mfr, len;
  double tot = 0.0;

  if (nn == 0) return 0;
  for (i = 0; i < 3; i++) {
    for (j = 0; j < 3; j++) ctr[i][j] = 0;
  }
  for (i = nn - 1; i >= 0; i--) {
    fr = (nod[i].ndx) % 3;
    frmod = 3 - fr;
    if (nod[i].strand == 1 && nod[i].type == STOP) {
      for (j = 0; j < 3; j++) ctr[fr][j] = 0;
      last[fr] = nod[i].ndx;
      ctr[fr][(gc[nod[i].ndx] + frmod) % 3] = 1;
    } else if (nod[i].strand == 1) {
      for (j = last[fr] - 3; j >= nod[i].ndx; j -= 3)
        ctr[fr][(gc[j] + frmod) % 3]++;
      mfr = max_fr(ctr[fr][0], ctr[fr][1], ctr[fr][2]);
      nod[i].gc_bias = mfr;
      for (j = 0; j < 3; j++) {
        nod[i].gc_score[j] = (3.0 * ctr[fr][j]);
        nod[i].gc_score[j] /= (1.0 * (nod[i].stop_val - nod[i].ndx + 3));
      }
      last[fr] = nod[i].ndx;
    }
  }
  for (i = 0; i < nn; i++) {
    fr = (nod[i].ndx) % 3;
    frmod = fr;
    if (nod[i].strand == -1 && nod[i].type == STOP) {
      for (j = 0; j < 3; j++) ctr[fr][j] = 0;
      last[fr] = nod[i].ndx;
      ctr[fr][((3 - gc[nod[i].ndx]) + frmod) % 3] = 1;
    } else if (nod[i].strand == -1) {
      for (j = last[fr] + 3; j <= nod[i].ndx; j += 3)
        ctr[fr][((3 - gc[j]) + frmod) % 3]++;
      mfr = max_fr(ctr[fr][0], ctr[fr][1], ctr[fr][2]);
      nod[i].gc_bias = mfr;
      for (j = 0; j < 3; j++) {
        nod[i].gc_score[j] = (3.0 * ctr[fr][j]);
        nod[i].gc_score[j] /= (1.0 * (nod[i].ndx - nod[i].stop_val + 3));
      }
      last[fr] = nod[i].ndx;
    }
  }

  for (i = 0; i < 3; i++) tinf->bias[i] = 0.0;
  for (i = 0; i < nn; i++) {
    if (nod[i].type != STOP) {
      len = abs(nod[i].stop_val - nod[i].ndx) + 1;
      tinf->bias[nod[i].gc_bias] +=
          (nod[i].gc_score[nod[i].gc_bias] * len) / 1000.0;
    }
  }
  tot = tinf->bias[0] + tinf->bias[1] + tinf->bias[2];
  if (tot <= 0.0) return 0;
  for (i = 0; i < 3; i++) tinf->bias[i] *= (3.0 / tot);
  return 1;
}

int calc_dicodon_gene(struct _training *tinf, const unsigned char *seq,
                      const unsigned char *rseq, int slen,
                      const struct _node *nod, int dbeg) {
  int i, path, counts[4096], glob = 0;
  int left = -1, right = -1, in_gene = 0;
  double prob[4096], bg[4096];

  if (dbeg == -1) return 0;
  for (i = 0; i < 4096; i++) {
    counts[i] = 0;
    prob[i] = 0.0;
    bg[i] = 0.0;
  }
  if (calc_mer_bg(6, seq, rseq, slen, bg) != 0) return -1;
  path = dbeg;
  while (path != -1) {
    if (nod[path].strand == -1 && nod[path].type != STOP) {
      in_gene = -1;
      left = slen - nod[path].ndx - 1;
    }
    if (nod[path].strand == 1 && nod[path].type == STOP) {
      in_gene = 1;
      right = nod[path].ndx + 2;
    }
    if (in_gene == -1 && nod[path].strand == -1 && nod[path].type == STOP) {
      right = slen - nod[path].ndx + 1;
      for (i = left; i < right - 5; i += 3) {
        counts[mer_ndx(6, rseq, i)]++;
        glob++;
      }
      in_gene = 0;
    }
    if (in_gene == 1 && nod[path].strand == 1 && nod[path].type != STOP) {
      left = nod[path].ndx;
      for (i = left; i < right - 5; i += 3) {
        counts[mer_ndx(6, seq, i)]++;
        glob++;
      }
      in_gene = 0;
    }
    path = nod[path].traceb;
  }
  if (glob == 0) return 0;
  for (i = 0; i < 4096; i++) {
    prob[i] = (counts[i] * 1.0) / (glob * 1.0);
    if (prob[i] == 0 && bg[i] != 0) tinf->gene_dc[i] = -5.0;
    else if (bg[i] == 0) tinf->gene_dc[i] = 0.0;
    else tinf->gene_dc[i] = log(prob[i] / bg[i]);
    if (tinf->gene_dc[i] > 5.0) tinf->gene_dc[i] = 5.0;
    if (tinf->gene_dc[i] < -5.0) tinf->gene_dc[i] = -5.0;
  }
  return 1;
}

void score_nodes(const unsigned char *seq, const unsigned char *rseq, int slen,
                 struct _node *nod, int nn, const struct _training *tinf,
                 int closed, int is_meta) {
  int i, j, orf_len;
  double negf, posf, rbs1, rbs2, sd_score, edge_gene, min_meta_len;

  raw_coding_score(seq, rseq, slen, nod, nn, tinf);

  if (tinf->uses_sd == 1) {
    rbs_score(seq, rseq, slen, nod, nn, tinf);
  } else {
    for (i = 0; i < nn; i++) {
      if (nod[i].type == STOP || nod[i].edge == 1) continue;
      find_best_upstream_motif(tinf, seq, rseq, slen, &nod[i], 2);
    }
  }

  for (i = 0; i < nn; i++) {
    if (nod[i].type == STOP) continue;

    edge_gene = 0;
    if (nod[i].edge == 1) edge_gene++;
    if ((nod[i].strand == 1 &&
         (nod[i].stop_val >= slen - 2 ||
          is_stop(seq, nod[i].stop_val, tinf) == 0)) ||
        (nod[i].strand == -1 &&
         (slen - 1 - nod[i].stop_val >= slen - 2 ||
          is_stop(rseq, slen - 1 - nod[i].stop_val, tinf) == 0))) {
      edge_gene++;
    }

    if (nod[i].edge == 1) {
      nod[i].tscore = EDGE_BONUS * tinf->st_wt / edge_gene;
      nod[i].uscore = 0.0;
      nod[i].rscore = 0.0;
    } else {
      nod[i].tscore = tinf->type_wt[nod[i].type] * tinf->st_wt;

      rbs1 = tinf->rbs_wt[nod[i].rbs[0]];
      rbs2 = tinf->rbs_wt[nod[i].rbs[1]];
      sd_score = dmax(rbs1, rbs2) * tinf->st_wt;
      if (tinf->uses_sd == 1) {
        nod[i].rscore = sd_score;
      } else {
        nod[i].rscore = tinf->st_wt * nod[i].mot.score;
        if (nod[i].rscore < sd_score && tinf->no_mot > -0.5)
          nod[i].rscore = sd_score;
      }

      if (nod[i].strand == 1)
        score_upstream_composition(seq, slen, &nod[i], tinf);
      else
        score_upstream_composition(rseq, slen, &nod[i], tinf);

      if (closed == 0 && nod[i].ndx <= 2 && nod[i].strand == 1) {
        nod[i].uscore += EDGE_UPS * tinf->st_wt;
      } else if (closed == 0 && nod[i].ndx >= slen - 3 &&
                 nod[i].strand == -1) {
        nod[i].uscore += EDGE_UPS * tinf->st_wt;
      } else if (i < 500 && nod[i].strand == 1) {
        for (j = i - 1; j >= 0; j--) {
          if (nod[j].edge == 1 && nod[i].stop_val == nod[j].stop_val) {
            nod[i].uscore += EDGE_UPS * tinf->st_wt;
            break;
          }
        }
      } else if (i >= nn - 500 && nod[i].strand == -1) {
        for (j = i + 1; j < nn; j++) {
          if (nod[j].edge == 1 && nod[i].stop_val == nod[j].stop_val) {
            nod[i].uscore += EDGE_UPS * tinf->st_wt;
            break;
          }
        }
      }
    }

    /* Convert starts at base 1 and slen to edge genes if closed = 0 */
    if (((nod[i].ndx <= 2 && nod[i].strand == 1) ||
         (nod[i].ndx >= slen - 3 && nod[i].strand == -1)) &&
        nod[i].edge == 0 && closed == 0) {
      edge_gene++;
      nod[i].edge = 1;
      nod[i].tscore = 0.0;
      nod[i].uscore = EDGE_BONUS * tinf->st_wt / edge_gene;
      nod[i].rscore = 0.0;
    }

    if (nod[i].edge == 0 && edge_gene == 1)
      nod[i].uscore -= 0.5 * EDGE_BONUS * tinf->st_wt;

    orf_len = abs(nod[i].ndx - nod[i].stop_val);
    if (edge_gene == 0 && orf_len < 250) {
      negf = 250.0 / (float)orf_len;
      posf = (float)orf_len / 250.0;
      if (nod[i].rscore < 0) nod[i].rscore *= negf;
      if (nod[i].uscore < 0) nod[i].uscore *= negf;
      if (nod[i].tscore < 0) nod[i].tscore *= negf;
      if (nod[i].rscore > 0) nod[i].rscore *= posf;
      if (nod[i].uscore > 0) nod[i].uscore *= posf;
      if (nod[i].tscore > 0) nod[i].tscore *= posf;
    }

    if (is_meta == 1 && slen < 3000 && edge_gene == 0 &&
        (nod[i].cscore < 5.0 || orf_len < 120)) {
      nod[i].cscore -= META_PEN * dmax(0.0, (3000 - slen) / 2700.0);
    }

    nod[i].sscore = nod[i].tscore + nod[i].rscore + nod[i].uscore;

    if (nod[i].cscore < 0.0) {
      if (edge_gene > 0 && nod[i].edge == 0) {
        if (is_meta == 0 || slen > 1500) nod[i].sscore -= tinf->st_wt;
        else nod[i].sscore -= (10.31 - 0.004 * slen);
      } else if (is_meta == 1 && slen < 3000 && nod[i].edge == 1) {
        min_meta_len = sqrt((double)slen) * 5.0;
        if (orf_len >= min_meta_len) {
          if (nod[i].cscore >= 0) nod[i].cscore = -1.0;
          nod[i].sscore = 0.0;
          nod[i].uscore = 0.0;
        }
      } else {
        nod[i].sscore -= 0.5;
      }
    } else if (nod[i].cscore < 5.0 && is_meta == 1 && orf_len < 120 &&
               nod[i].sscore < 0.0) {
      nod[i].sscore -= tinf->st_wt;
    }
  }
}

void raw_coding_score(const unsigned char *seq, const unsigned char *rseq,
                      int slen, struct _node *nod, int nn,
                      const struct _training *tinf) {
  int i, j, last[3] = {0, 0, 0}, fr;
  double score[3], lfac, lfac_max, lfac_min, no_stop, gsize = 0.0;

  if (tinf->trans_table != 11) {
    no_stop = ((1 - tinf->gc) * (1 - tinf->gc) * tinf->gc) / 8.0;
    no_stop += ((1 - tinf->gc) * (1 - tinf->gc) * (1 - tinf->gc)) / 8.0;
    no_stop = 1 - no_stop;
  } else {
    no_stop = ((1 - tinf->gc) * (1 - tinf->gc) * tinf->gc) / 4.0;
    no_stop += ((1 - tinf->gc) * (1 - tinf->gc) * (1 - tinf->gc)) / 8.0;
    no_stop = 1 - no_stop;
  }
  lfac_max = log((1 - pow(no_stop, 1000.0)) / pow(no_stop, 1000.0));
  lfac_min = log((1 - pow(no_stop, 80)) / pow(no_stop, 80));

  for (i = 0; i < 3; i++) score[i] = 0.0;
  for (i = nn - 1; i >= 0; i--) {
    fr = (nod[i].ndx) % 3;
    if (nod[i].strand == 1 && nod[i].type == STOP) {
      last[fr] = nod[i].ndx;
      score[fr] = 0.0;
    } else if (nod[i].strand == 1) {
      for (j = last[fr] - 3; j >= nod[i].ndx; j -= 3) {
        if (j + 5 < slen) score[fr] += tinf->gene_dc[mer_ndx(6, seq, j)];
      }
      nod[i].cscore = score[fr];
      last[fr] = nod[i].ndx;
    }
  }
  for (i = 0; i < 3; i++) score[i] = 0.0;
  for (i = 0; i < nn; i++) {
    fr = (nod[i].ndx) % 3;
    if (nod[i].strand == -1 && nod[i].type == STOP) {
      last[fr] = nod[i].ndx;
      score[fr] = 0.0;
    } else if (nod[i].strand == -1) {
      for (j = last[fr] + 3; j <= nod[i].ndx; j += 3) {
        int rpos = slen - j - 1;
        if (rpos >= 0 && rpos + 5 < slen)
          score[fr] += tinf->gene_dc[mer_ndx(6, rseq, rpos)];
      }
      nod[i].cscore = score[fr];
      last[fr] = nod[i].ndx;
    }
  }

  for (i = 0; i < 3; i++) score[i] = -10000.0;
  for (i = 0; i < nn; i++) {
    fr = (nod[i].ndx) % 3;
    if (nod[i].strand == 1 && nod[i].type == STOP) score[fr] = -10000.0;
    else if (nod[i].strand == 1) {
      if (nod[i].cscore > score[fr]) score[fr] = nod[i].cscore;
      else nod[i].cscore -= (score[fr] - nod[i].cscore);
    }
  }
  for (i = 0; i < 3; i++) score[i] = -10000.0;
  for (i = nn - 1; i >= 0; i--) {
    fr = (nod[i].ndx) % 3;
    if (nod[i].strand == -1 && nod[i].type == STOP) score[fr] = -10000.0;
    else if (nod[i].strand == -1) {
      if (nod[i].cscore > score[fr]) score[fr] = nod[i].cscore;
      else nod[i].cscore -= (score[fr] - nod[i].cscore);
    }
  }

  for (i = 0; i < 3; i++) score[i] = -10000.0;
  for (i = 0; i < nn; i++) {
    fr = (nod[i].ndx) % 3;
    if (nod[i].strand == 1 && nod[i].type == STOP) score[fr] = -10000.0;
    else if (nod[i].strand == 1) {
      gsize = ((float)(abs(nod[i].stop_val - nod[i].ndx) + 3.0)) / 3.0;
      if (gsize > 1000.0) {
        lfac = (lfac_max - lfac_min) * (gsize - 80) / 920.0;
      } else {
        lfac = log((1 - pow(no_stop, gsize)) / pow(no_stop, gsize)) - lfac_min;
      }
      if (lfac > score[fr]) score[fr] = lfac;
      else lfac -= dmax(dmin(score[fr] - lfac, lfac), 0);
      if (lfac > 3.0 && nod[i].cscore < 0.5 * lfac) nod[i].cscore = 0.5 * lfac;
      nod[i].cscore += lfac;
    }
  }
  for (i = 0; i < 3; i++) score[i] = -10000.0;
  for (i = nn - 1; i >= 0; i--) {
    fr = (nod[i].ndx) % 3;
    if (nod[i].strand == -1 && nod[i].type == STOP) score[fr] = -10000.0;
    else if (nod[i].strand == -1) {
      gsize = ((float)(abs(nod[i].stop_val - nod[i].ndx) + 3.0)) / 3.0;
      if (gsize > 1000.0) {
        lfac = (lfac_max - lfac_min) * (gsize - 80) / 920.0;
      } else {
        lfac = log((1 - pow(no_stop, gsize)) / pow(no_stop, gsize)) - lfac_min;
      }
      if (lfac > score[fr]) score[fr] = lfac;
      else lfac -= dmax(dmin(score[fr] - lfac, lfac), 0);
      if (lfac > 3.0 && nod[i].cscore < 0.5 * lfac) nod[i].cscore = 0.5 * lfac;
      nod[i].cscore += lfac;
    }
  }
}

void determine_sd_usage(struct _training *tinf) {
  tinf->uses_sd = 1;
  if (tinf->rbs_wt[0] >= 0.0) tinf->uses_sd = 0;
  if (tinf->rbs_wt[16] < 1.0 && tinf->rbs_wt[13] < 1.0 &&
      tinf->rbs_wt[15] < 1.0 &&
      (tinf->rbs_wt[0] >= -0.5 ||
       (tinf->rbs_wt[22] < 2.0 && tinf->rbs_wt[24] < 2.0 &&
        tinf->rbs_wt[27] < 2.0))) {
    tinf->uses_sd = 0;
  }
}

void rbs_score(const unsigned char *seq, const unsigned char *rseq, int slen,
               struct _node *nod, int nn, const struct _training *tinf) {
  int i, j;
  int cur_sc[2];

  for (i = 0; i < nn; i++) {
    if (nod[i].type == STOP || nod[i].edge == 1) continue;
    nod[i].rbs[0] = 0;
    nod[i].rbs[1] = 0;
    if (nod[i].strand == 1) {
      for (j = nod[i].ndx - 20; j <= nod[i].ndx - 6; j++) {
        if (j < 0) continue;
        cur_sc[0] = shine_dalgarno_exact(seq, j, nod[i].ndx, tinf->rbs_wt);
        cur_sc[1] = shine_dalgarno_mm(seq, j, nod[i].ndx, tinf->rbs_wt);
        if (cur_sc[0] > nod[i].rbs[0]) nod[i].rbs[0] = cur_sc[0];
        if (cur_sc[1] > nod[i].rbs[1]) nod[i].rbs[1] = cur_sc[1];
      }
    } else if (nod[i].strand == -1) {
      for (j = slen - nod[i].ndx - 21; j <= slen - nod[i].ndx - 7; j++) {
        if (j < 0 || j > slen - 1) continue;
        cur_sc[0] =
            shine_dalgarno_exact(rseq, j, slen - 1 - nod[i].ndx, tinf->rbs_wt);
        cur_sc[1] =
            shine_dalgarno_mm(rseq, j, slen - 1 - nod[i].ndx, tinf->rbs_wt);
        if (cur_sc[0] > nod[i].rbs[0]) nod[i].rbs[0] = cur_sc[0];
        if (cur_sc[1] > nod[i].rbs[1]) nod[i].rbs[1] = cur_sc[1];
      }
    }
  }
}

void train_starts_sd(const unsigned char *seq, const unsigned char *rseq,
                     int slen, struct _node *nod, int nn,
                     struct _training *tinf) {
  int i, j, fr, rbs[3], type[3], bndx[3], max_rb;
  double sum, wt, rbg[28], rreal[28], best[3], sthresh = 35.0;
  double tbg[3], treal[3];

  wt = tinf->st_wt;
  for (j = 0; j < 3; j++) tinf->type_wt[j] = 0.0;
  for (j = 0; j < 28; j++) tinf->rbs_wt[j] = 0.0;
  for (i = 0; i < 32; i++) {
    for (j = 0; j < 4; j++) tinf->ups_comp[i][j] = 0.0;
  }

  for (i = 0; i < 3; i++) tbg[i] = 0.0;
  for (i = 0; i < nn; i++) {
    if (nod[i].type == STOP) continue;
    tbg[nod[i].type] += 1.0;
  }
  sum = 0.0;
  for (i = 0; i < 3; i++) sum += tbg[i];
  if (sum > 0.0) {
    for (i = 0; i < 3; i++) tbg[i] /= sum;
  }

  for (i = 0; i < 10; i++) {
    for (j = 0; j < 28; j++) rbg[j] = 0.0;
    for (j = 0; j < nn; j++) {
      if (nod[j].type == STOP || nod[j].edge == 1) continue;
      if (tinf->rbs_wt[nod[j].rbs[0]] > tinf->rbs_wt[nod[j].rbs[1]] + 1.0 ||
          nod[j].rbs[1] == 0)
        max_rb = nod[j].rbs[0];
      else if (tinf->rbs_wt[nod[j].rbs[0]] <
                   tinf->rbs_wt[nod[j].rbs[1]] - 1.0 ||
               nod[j].rbs[0] == 0)
        max_rb = nod[j].rbs[1];
      else
        max_rb = (int)dmax(nod[j].rbs[0], nod[j].rbs[1]);
      rbg[max_rb] += 1.0;
    }
    sum = 0.0;
    for (j = 0; j < 28; j++) sum += rbg[j];
    if (sum > 0.0) {
      for (j = 0; j < 28; j++) rbg[j] /= sum;
    }

    for (j = 0; j < 28; j++) rreal[j] = 0.0;
    for (j = 0; j < 3; j++) treal[j] = 0.0;

    for (j = 0; j < 3; j++) {
      best[j] = 0.0;
      bndx[j] = -1;
      rbs[j] = 0;
      type[j] = 0;
    }
    for (j = 0; j < nn; j++) {
      if (nod[j].type != STOP && nod[j].edge == 1) continue;
      fr = (nod[j].ndx) % 3;
      if (nod[j].type == STOP && nod[j].strand == 1) {
        if (bndx[fr] >= 0 && best[fr] >= sthresh &&
            nod[bndx[fr]].ndx % 3 == fr) {
          rreal[rbs[fr]] += 1.0;
          treal[type[fr]] += 1.0;
          if (i == 9)
            count_upstream_composition(seq, slen, 1, nod[bndx[fr]].ndx, tinf);
        }
        best[fr] = 0.0;
        bndx[fr] = -1;
        rbs[fr] = 0;
        type[fr] = 0;
      } else if (nod[j].strand == 1) {
        if (tinf->rbs_wt[nod[j].rbs[0]] > tinf->rbs_wt[nod[j].rbs[1]] + 1.0 ||
            nod[j].rbs[1] == 0)
          max_rb = nod[j].rbs[0];
        else if (tinf->rbs_wt[nod[j].rbs[0]] <
                     tinf->rbs_wt[nod[j].rbs[1]] - 1.0 ||
                 nod[j].rbs[0] == 0)
          max_rb = nod[j].rbs[1];
        else
          max_rb = (int)dmax(nod[j].rbs[0], nod[j].rbs[1]);
        if (nod[j].cscore + wt * tinf->rbs_wt[max_rb] +
                wt * tinf->type_wt[nod[j].type] >=
            best[fr]) {
          best[fr] = nod[j].cscore + wt * tinf->rbs_wt[max_rb] +
                     wt * tinf->type_wt[nod[j].type];
          bndx[fr] = j;
          type[fr] = nod[j].type;
          rbs[fr] = max_rb;
        }
      }
    }

    for (j = 0; j < 3; j++) {
      best[j] = 0.0;
      bndx[j] = -1;
      rbs[j] = 0;
      type[j] = 0;
    }
    for (j = nn - 1; j >= 0; j--) {
      if (nod[j].type != STOP && nod[j].edge == 1) continue;
      fr = (nod[j].ndx) % 3;
      if (nod[j].type == STOP && nod[j].strand == -1) {
        if (bndx[fr] >= 0 && best[fr] >= sthresh &&
            nod[bndx[fr]].ndx % 3 == fr) {
          rreal[rbs[fr]] += 1.0;
          treal[type[fr]] += 1.0;
          if (i == 9)
            count_upstream_composition(rseq, slen, -1, nod[bndx[fr]].ndx, tinf);
        }
        best[fr] = 0.0;
        bndx[fr] = -1;
        rbs[fr] = 0;
        type[fr] = 0;
      } else if (nod[j].strand == -1) {
        if (tinf->rbs_wt[nod[j].rbs[0]] > tinf->rbs_wt[nod[j].rbs[1]] + 1.0 ||
            nod[j].rbs[1] == 0)
          max_rb = nod[j].rbs[0];
        else if (tinf->rbs_wt[nod[j].rbs[0]] <
                     tinf->rbs_wt[nod[j].rbs[1]] - 1.0 ||
                 nod[j].rbs[0] == 0)
          max_rb = nod[j].rbs[1];
        else
          max_rb = (int)dmax(nod[j].rbs[0], nod[j].rbs[1]);
        if (nod[j].cscore + wt * tinf->rbs_wt[max_rb] +
                wt * tinf->type_wt[nod[j].type] >=
            best[fr]) {
          best[fr] = nod[j].cscore + wt * tinf->rbs_wt[max_rb] +
                     wt * tinf->type_wt[nod[j].type];
          bndx[fr] = j;
          type[fr] = nod[j].type;
          rbs[fr] = max_rb;
        }
      }
    }

    sum = 0.0;
    for (j = 0; j < 28; j++) sum += rreal[j];
    if (sum == 0.0) {
      for (j = 0; j < 28; j++) tinf->rbs_wt[j] = 0.0;
    } else {
      for (j = 0; j < 28; j++) {
        rreal[j] /= sum;
        if (rbg[j] != 0) tinf->rbs_wt[j] = log(rreal[j] / rbg[j]);
        else tinf->rbs_wt[j] = -4.0;
        if (tinf->rbs_wt[j] > 4.0) tinf->rbs_wt[j] = 4.0;
        if (tinf->rbs_wt[j] < -4.0) tinf->rbs_wt[j] = -4.0;
      }
    }
    sum = 0.0;
    for (j = 0; j < 3; j++) sum += treal[j];
    if (sum == 0.0) {
      for (j = 0; j < 3; j++) tinf->type_wt[j] = 0.0;
    } else {
      for (j = 0; j < 3; j++) {
        treal[j] /= sum;
        if (tbg[j] != 0) tinf->type_wt[j] = log(treal[j] / tbg[j]);
        else tinf->type_wt[j] = -4.0;
        if (tinf->type_wt[j] > 4.0) tinf->type_wt[j] = 4.0;
        if (tinf->type_wt[j] < -4.0) tinf->type_wt[j] = -4.0;
      }
    }
    if (sum <= (double)nn / 2000.0) sthresh /= 2.0;
  }

  for (i = 0; i < 32; i++) {
    sum = 0.0;
    for (j = 0; j < 4; j++) sum += tinf->ups_comp[i][j];
    if (sum == 0.0) {
      for (j = 0; j < 4; j++) tinf->ups_comp[i][j] = 0.0;
    } else {
      for (j = 0; j < 4; j++) {
        tinf->ups_comp[i][j] /= sum;
        if (tinf->gc > 0.1 && tinf->gc < 0.9) {
          if (j == 0 || j == 3)
            tinf->ups_comp[i][j] =
                log(tinf->ups_comp[i][j] * 2.0 / (1.0 - tinf->gc));
          else
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / tinf->gc);
        } else if (tinf->gc <= 0.1) {
          if (j == 0 || j == 3)
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.90);
          else
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.10);
        } else {
          if (j == 0 || j == 3)
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.10);
          else
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.90);
        }
        if (tinf->ups_comp[i][j] > 4.0) tinf->ups_comp[i][j] = 4.0;
        if (tinf->ups_comp[i][j] < -4.0) tinf->ups_comp[i][j] = -4.0;
      }
    }
  }
}

int train_starts_nonsd(const unsigned char *seq, const unsigned char *rseq,
                       int slen, struct _node *nod, int nn,
                       struct _training *tinf) {
  int i, j, k, l, fr, bndx[3], stage;
  double sum, ngenes, wt = tinf->st_wt, best[3], sthresh = 35.0;
  double tbg[3], treal[3], zbg, zreal;

  /* Heap-allocate the 1.25 MB motif tables so 512 KB worker stacks never overflow */
  int (*mgood)[4][4096] = (int (*)[4][4096])calloc(4, sizeof(*mgood));
  double (*mbg)[4][4096] = (double (*)[4][4096])calloc(4, sizeof(*mbg));
  double (*mreal)[4][4096] = (double (*)[4][4096])calloc(4, sizeof(*mreal));
  if (mgood == NULL || mbg == NULL || mreal == NULL) {
    free(mgood);
    free(mbg);
    free(mreal);
    return -1;
  }

  for (i = 0; i < 32; i++) {
    for (j = 0; j < 4; j++) tinf->ups_comp[i][j] = 0.0;
  }

  for (i = 0; i < 3; i++) tinf->type_wt[i] = 0.0;
  for (i = 0; i < 3; i++) tbg[i] = 0.0;
  for (i = 0; i < nn; i++) {
    if (nod[i].type == STOP) continue;
    tbg[nod[i].type] += 1.0;
  }
  sum = 0.0;
  for (i = 0; i < 3; i++) sum += tbg[i];
  if (sum > 0.0) {
    for (i = 0; i < 3; i++) tbg[i] /= sum;
  }

  for (i = 0; i < 20; i++) {
    if (i < 4) stage = 0;
    else if (i < 12) stage = 1;
    else stage = 2;

    memset(mbg, 0, 4 * sizeof(*mbg));
    zbg = 0.0;
    for (j = 0; j < nn; j++) {
      if (nod[j].type == STOP || nod[j].edge == 1) continue;
      find_best_upstream_motif(tinf, seq, rseq, slen, &nod[j], stage);
      update_motif_counts(mbg, &zbg, seq, rseq, slen, &nod[j], stage);
    }
    sum = 0.0;
    for (j = 0; j < 4; j++) {
      for (k = 0; k < 4; k++) {
        for (l = 0; l < 4096; l++) sum += mbg[j][k][l];
      }
    }
    sum += zbg;
    if (sum > 0.0) {
      for (j = 0; j < 4; j++) {
        for (k = 0; k < 4; k++) {
          for (l = 0; l < 4096; l++) mbg[j][k][l] /= sum;
        }
      }
      zbg /= sum;
    }

    memset(mreal, 0, 4 * sizeof(*mreal));
    zreal = 0.0;
    for (j = 0; j < 3; j++) treal[j] = 0.0;
    ngenes = 0.0;

    for (j = 0; j < 3; j++) {
      best[j] = 0.0;
      bndx[j] = -1;
    }
    for (j = 0; j < nn; j++) {
      if (nod[j].type != STOP && nod[j].edge == 1) continue;
      fr = (nod[j].ndx) % 3;
      if (nod[j].type == STOP && nod[j].strand == 1) {
        if (bndx[fr] >= 0 && best[fr] >= sthresh) {
          ngenes += 1.0;
          treal[nod[bndx[fr]].type] += 1.0;
          update_motif_counts(mreal, &zreal, seq, rseq, slen, &nod[bndx[fr]],
                              stage);
          if (i == 19)
            count_upstream_composition(seq, slen, 1, nod[bndx[fr]].ndx, tinf);
        }
        best[fr] = 0.0;
        bndx[fr] = -1;
      } else if (nod[j].strand == 1) {
        if (nod[j].cscore + wt * nod[j].mot.score +
                wt * tinf->type_wt[nod[j].type] >=
            best[fr]) {
          best[fr] = nod[j].cscore + wt * nod[j].mot.score +
                     wt * tinf->type_wt[nod[j].type];
          bndx[fr] = j;
        }
      }
    }

    for (j = 0; j < 3; j++) {
      best[j] = 0.0;
      bndx[j] = -1;
    }
    for (j = nn - 1; j >= 0; j--) {
      if (nod[j].type != STOP && nod[j].edge == 1) continue;
      fr = (nod[j].ndx) % 3;
      if (nod[j].type == STOP && nod[j].strand == -1) {
        if (bndx[fr] >= 0 && best[fr] >= sthresh) {
          ngenes += 1.0;
          treal[nod[bndx[fr]].type] += 1.0;
          update_motif_counts(mreal, &zreal, seq, rseq, slen, &nod[bndx[fr]],
                              stage);
          if (i == 19)
            count_upstream_composition(rseq, slen, -1, nod[bndx[fr]].ndx, tinf);
        }
        best[fr] = 0.0;
        bndx[fr] = -1;
      } else if (nod[j].strand == -1) {
        if (nod[j].cscore + wt * nod[j].mot.score +
                wt * tinf->type_wt[nod[j].type] >=
            best[fr]) {
          best[fr] = nod[j].cscore + wt * nod[j].mot.score +
                     wt * tinf->type_wt[nod[j].type];
          bndx[fr] = j;
        }
      }
    }

    if (stage < 2) build_coverage_map(mreal, mgood, ngenes, stage);
    sum = 0.0;
    for (j = 0; j < 4; j++) {
      for (k = 0; k < 4; k++) {
        for (l = 0; l < 4096; l++) sum += mreal[j][k][l];
      }
    }
    sum += zreal;
    if (sum == 0.0) {
      for (j = 0; j < 4; j++) {
        for (k = 0; k < 4; k++) {
          for (l = 0; l < 4096; l++) tinf->mot_wt[j][k][l] = 0.0;
        }
      }
      tinf->no_mot = 0.0;
    } else {
      for (j = 0; j < 4; j++) {
        for (k = 0; k < 4; k++) {
          for (l = 0; l < 4096; l++) {
            if (mgood[j][k][l] == 0) {
              zreal += mreal[j][k][l];
              zbg += mreal[j][k][l];
              mreal[j][k][l] = 0.0;
              mbg[j][k][l] = 0.0;
            }
            mreal[j][k][l] /= sum;
            if (mbg[j][k][l] != 0)
              tinf->mot_wt[j][k][l] = log(mreal[j][k][l] / mbg[j][k][l]);
            else
              tinf->mot_wt[j][k][l] = -4.0;
            if (tinf->mot_wt[j][k][l] > 4.0) tinf->mot_wt[j][k][l] = 4.0;
            if (tinf->mot_wt[j][k][l] < -4.0) tinf->mot_wt[j][k][l] = -4.0;
          }
        }
      }
      zreal /= sum;
      if (zbg != 0) tinf->no_mot = log(zreal / zbg);
      else tinf->no_mot = -4.0;
      if (tinf->no_mot > 4.0) tinf->no_mot = 4.0;
      if (tinf->no_mot < -4.0) tinf->no_mot = -4.0;
    }

    sum = 0.0;
    for (j = 0; j < 3; j++) sum += treal[j];
    if (sum == 0.0) {
      for (j = 0; j < 3; j++) tinf->type_wt[j] = 0.0;
    } else {
      for (j = 0; j < 3; j++) {
        treal[j] /= sum;
        if (tbg[j] != 0) tinf->type_wt[j] = log(treal[j] / tbg[j]);
        else tinf->type_wt[j] = -4.0;
        if (tinf->type_wt[j] > 4.0) tinf->type_wt[j] = 4.0;
        if (tinf->type_wt[j] < -4.0) tinf->type_wt[j] = -4.0;
      }
    }
    if (sum <= (double)nn / 2000.0) sthresh /= 2.0;
  }

  for (i = 0; i < 32; i++) {
    sum = 0.0;
    for (j = 0; j < 4; j++) sum += tinf->ups_comp[i][j];
    if (sum == 0.0) {
      for (j = 0; j < 4; j++) tinf->ups_comp[i][j] = 0.0;
    } else {
      for (j = 0; j < 4; j++) {
        tinf->ups_comp[i][j] /= sum;
        if (tinf->gc > 0.1 && tinf->gc < 0.9) {
          if (j == 0 || j == 3)
            tinf->ups_comp[i][j] =
                log(tinf->ups_comp[i][j] * 2.0 / (1.0 - tinf->gc));
          else
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / tinf->gc);
        } else if (tinf->gc <= 0.1) {
          if (j == 0 || j == 3)
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.90);
          else
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.10);
        } else {
          if (j == 0 || j == 3)
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.10);
          else
            tinf->ups_comp[i][j] = log(tinf->ups_comp[i][j] * 2.0 / 0.90);
        }
        if (tinf->ups_comp[i][j] > 4.0) tinf->ups_comp[i][j] = 4.0;
        if (tinf->ups_comp[i][j] < -4.0) tinf->ups_comp[i][j] = -4.0;
      }
    }
  }

  free(mgood);
  free(mbg);
  free(mreal);
  return 0;
}

void count_upstream_composition(const unsigned char *seq, int slen, int strand,
                                int pos, struct _training *tinf) {
  int i, start, count = 0;
  start = (strand == 1) ? pos : (slen - 1 - pos);
  for (i = 1; i < 45; i++) {
    if (i > 2 && i < 15) continue;
    if (start - i >= 0 && start - i < slen)
      tinf->ups_comp[count][mer_ndx(1, seq, start - i)]++;
    count++;
  }
}

void score_upstream_composition(const unsigned char *seq, int slen,
                                struct _node *nod,
                                const struct _training *tinf) {
  int i, start, count = 0;
  start = (nod->strand == 1) ? nod->ndx : (slen - 1 - nod->ndx);
  nod->uscore = 0.0;
  for (i = 1; i < 45; i++) {
    if (i > 2 && i < 15) continue;
    if (start - i < 0 || start - i >= slen) continue;
    nod->uscore +=
        0.4 * tinf->st_wt * tinf->ups_comp[count][mer_ndx(1, seq, start - i)];
    count++;
  }
}

void find_best_upstream_motif(const struct _training *tinf,
                              const unsigned char *seq,
                              const unsigned char *rseq, int slen,
                              struct _node *nod, int stage) {
  int i, j, start, spacer, spacendx, index;
  int max_spacer = 0, max_spacendx = 0, max_len = 0, max_ndx = 0;
  double max_sc = -100.0, score = 0.0;
  const unsigned char *wseq;

  if (nod->type == STOP || nod->edge == 1) return;
  if (nod->strand == 1) {
    wseq = seq;
    start = nod->ndx;
  } else {
    wseq = rseq;
    start = slen - 1 - nod->ndx;
  }

  for (i = 3; i >= 0; i--) {
    for (j = start - 18 - i; j <= start - 6 - i; j++) {
      if (j < 0 || j + i + 3 > slen) continue;
      spacer = start - j - i - 3;
      if (j <= start - 16 - i) spacendx = 3;
      else if (j <= start - 14 - i) spacendx = 2;
      else if (j >= start - 7 - i) spacendx = 1;
      else spacendx = 0;
      index = mer_ndx(i + 3, wseq, j);
      score = tinf->mot_wt[i][spacendx][index];
      if (score > max_sc) {
        max_sc = score;
        max_spacendx = spacendx;
        max_spacer = spacer;
        max_ndx = index;
        max_len = i + 3;
      }
    }
  }

  if (stage == 2 && (max_sc == -4.0 || max_sc < tinf->no_mot + 0.69)) {
    nod->mot.ndx = 0;
    nod->mot.len = 0;
    nod->mot.spacendx = 0;
    nod->mot.spacer = 0;
    nod->mot.score = tinf->no_mot;
  } else {
    nod->mot.ndx = max_ndx;
    nod->mot.len = max_len;
    nod->mot.spacendx = max_spacendx;
    nod->mot.spacer = max_spacer;
    nod->mot.score = max_sc;
  }
}

void update_motif_counts(double mcnt[4][4][4096], double *zero,
                         const unsigned char *seq, const unsigned char *rseq,
                         int slen, const struct _node *nod, int stage) {
  int i, j, k, start, spacendx;
  const unsigned char *wseq;
  const struct _motif *mot = &nod->mot;

  if (nod->type == STOP || nod->edge == 1) return;
  if (mot->len == 0) {
    *zero += 1.0;
    return;
  }

  if (nod->strand == 1) {
    wseq = seq;
    start = nod->ndx;
  } else {
    wseq = rseq;
    start = slen - 1 - nod->ndx;
  }

  if (stage == 0) {
    for (i = 3; i >= 0; i--) {
      for (j = start - 18 - i; j <= start - 6 - i; j++) {
        if (j < 0 || j + i + 3 > slen) continue;
        for (k = 0; k < 4; k++) mcnt[i][k][mer_ndx(i + 3, wseq, j)] += 1.0;
      }
    }
  } else if (stage == 1) {
    mcnt[mot->len - 3][mot->spacendx][mot->ndx] += 1.0;
    for (i = 0; i < mot->len - 3; i++) {
      for (j = start - (mot->spacer) - (mot->len);
           j <= start - (mot->spacer) - (i + 3); j++) {
        if (j < 0 || j + i + 3 > slen) continue;
        if (j <= start - 16 - i) spacendx = 3;
        else if (j <= start - 14 - i) spacendx = 2;
        else if (j >= start - 7 - i) spacendx = 1;
        else spacendx = 0;
        mcnt[i][spacendx][mer_ndx(i + 3, wseq, j)] += 1.0;
      }
    }
  } else if (stage == 2) {
    mcnt[mot->len - 3][mot->spacendx][mot->ndx] += 1.0;
  }
}

void build_coverage_map(double real[4][4][4096], int good[4][4][4096],
                        double ng, int stage) {
  int i, j, k, l, tmp, decomp[3];
  double thresh = 0.2;
  (void)stage;

  for (i = 0; i < 4; i++) {
    for (j = 0; j < 4; j++) {
      for (k = 0; k < 4096; k++) good[i][j][k] = 0;
    }
  }
  if (ng <= 0.0) return;

  for (i = 0; i < 4; i++) {
    for (j = 0; j < 64; j++) {
      if (real[0][i][j] / ng >= thresh) {
        for (k = 0; k < 4; k++) good[0][k][j] = 1;
      }
    }
  }

  for (i = 0; i < 4; i++) {
    for (j = 0; j < 256; j++) {
      decomp[0] = (j & 252) >> 2;
      decomp[1] = j & 63;
      if (good[0][i][decomp[0]] == 0 || good[0][i][decomp[1]] == 0) continue;
      good[1][i][j] = 1;
    }
  }

  for (i = 0; i < 4; i++) {
    for (j = 0; j < 1024; j++) {
      decomp[0] = (j & 1008) >> 4;
      decomp[1] = (j & 252) >> 2;
      decomp[2] = j & 63;
      if (good[0][i][decomp[0]] == 0 || good[0][i][decomp[1]] == 0 ||
          good[0][i][decomp[2]] == 0)
        continue;
      good[2][i][j] = 1;
      tmp = j;
      for (k = 0; k <= 16; k += 16) {
        tmp = tmp ^ k;
        for (l = 0; l <= 32; l += 32) {
          tmp = tmp ^ l;
          if (good[2][i][tmp] == 0) good[2][i][tmp] = 2;
        }
      }
    }
  }

  for (i = 0; i < 4; i++) {
    for (j = 0; j < 4096; j++) {
      decomp[0] = (j & 4092) >> 2;
      decomp[1] = j & 1023;
      if (good[2][i][decomp[0]] == 0 || good[2][i][decomp[1]] == 0) continue;
      if (good[2][i][decomp[0]] == 1 && good[2][i][decomp[1]] == 1)
        good[3][i][j] = 1;
      else
        good[3][i][j] = 2;
    }
  }
}

double intergenic_mod(const struct _node *n1, const struct _node *n2,
                      const struct _training *tinf) {
  int dist;
  double rval = 0.0, ovlp = 0.0;
  if ((n1->strand == 1 && n2->strand == 1 &&
       (n1->ndx + 2 == n2->ndx || n1->ndx - 1 == n2->ndx)) ||
      (n1->strand == -1 && n2->strand == -1 &&
       (n1->ndx + 2 == n2->ndx || n1->ndx - 1 == n2->ndx))) {
    if (n1->strand == 1 && n2->rscore < 0) rval -= n2->rscore;
    if (n1->strand == -1 && n1->rscore < 0) rval -= n1->rscore;
    if (n1->strand == 1 && n2->uscore < 0) rval -= n2->uscore;
    if (n1->strand == -1 && n1->uscore < 0) rval -= n1->uscore;
  }
  dist = abs(n1->ndx - n2->ndx);
  if (n1->strand == 1 && n2->strand == 1 && n1->ndx + 2 >= n2->ndx) ovlp = 1;
  else if (n1->strand == -1 && n2->strand == -1 && n1->ndx >= n2->ndx + 2)
    ovlp = 1;
  if (dist > 3 * OPER_DIST || n1->strand != n2->strand) {
    rval -= 0.15 * tinf->st_wt;
  } else if ((dist <= OPER_DIST && ovlp == 0) || dist < 0.25 * OPER_DIST) {
    rval += (2.0 - (double)(dist) / OPER_DIST) * 0.15 * tinf->st_wt;
  }
  return rval;
}

int cross_mask(int x, int y, const mask *mlist, int nm) {
  int lo = 0, hi = nm;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (mlist[mid].end < x) lo = mid + 1;
    else hi = mid;
  }
  return (lo < nm && mlist[lo].begin <= y) ? 1 : 0;
}

double dmin(double x, double y) { return (x < y) ? x : y; }

double dmax(double x, double y) { return (x > y) ? x : y; }

int compare_nodes(const void *v1, const void *v2) {
  const struct _node *n1 = (const struct _node *)v1;
  const struct _node *n2 = (const struct _node *)v2;
  if (n1->ndx < n2->ndx) return -1;
  if (n1->ndx > n2->ndx) return 1;
  if (n1->strand > n2->strand) return -1;
  if (n1->strand < n2->strand) return 1;
  return 0;
}
