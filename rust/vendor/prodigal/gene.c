/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include "gene.h"

void prodigal_ws_init(struct _prodigal_workspace *ws, int simd_mode) {
  memset(ws, 0, sizeof(*ws));
  ws->dp.simd_mode = simd_mode;
}

void prodigal_ws_free(struct _prodigal_workspace *ws) {
  free(ws->nodes);
  free(ws->genes);
  free(ws->out_genes);
  prodigal_dp_buf_free(&ws->dp);
  memset(ws, 0, sizeof(*ws));
}

static int ensure_out_cap(struct _prodigal_workspace *ws, int need) {
  int new_cap;
  struct _prodigal_gene_out *grown;
  if (need <= ws->out_cap) return 0;
  new_cap = (ws->out_cap > 0) ? ws->out_cap : 256;
  while (new_cap < need) {
    if (new_cap > 1073741823) return -1;
    new_cap *= 2;
  }
  grown = (struct _prodigal_gene_out *)realloc(
      ws->out_genes, (size_t)new_cap * sizeof(struct _prodigal_gene_out));
  if (grown == NULL) return -1;
  ws->out_genes = grown;
  ws->out_cap = new_cap;
  return 0;
}

int add_genes_dyn(struct _gene **glist_ptr, int *gcap_ptr,
                  const struct _node *nod, int nn, int dbeg) {
  int path, ctr, need;
  struct _gene *glist;

  if (dbeg == -1 || nn <= 0) return 0;
  need = (nn / 2) + 4;
  if (need > *gcap_ptr) {
    int new_cap = (*gcap_ptr > 0) ? *gcap_ptr : 256;
    while (new_cap < need) new_cap *= 2;
    glist = (struct _gene *)realloc(*glist_ptr,
                                    (size_t)new_cap * sizeof(struct _gene));
    if (glist == NULL) return -1;
    *glist_ptr = glist;
    *gcap_ptr = new_cap;
  } else {
    glist = *glist_ptr;
  }

  path = dbeg;
  ctr = 0;
  while (nod[path].traceb != -1) path = nod[path].traceb;

  while (path != -1) {
    if (nod[path].elim == 1) {
      path = nod[path].tracef;
      continue;
    }
    if (nod[path].strand == 1 && nod[path].type != STOP) {
      glist[ctr].begin = nod[path].ndx + 1;
      glist[ctr].start_ndx = path;
    }
    if (nod[path].strand == -1 && nod[path].type == STOP) {
      glist[ctr].begin = nod[path].ndx - 1;
      glist[ctr].stop_ndx = path;
    }
    if (nod[path].strand == 1 && nod[path].type == STOP) {
      glist[ctr].end = nod[path].ndx + 3;
      glist[ctr].stop_ndx = path;
      ctr++;
    }
    if (nod[path].strand == -1 && nod[path].type != STOP) {
      glist[ctr].end = nod[path].ndx + 1;
      glist[ctr].start_ndx = path;
      ctr++;
    }
    path = nod[path].tracef;
  }
  return ctr;
}

void tweak_final_starts(struct _gene *genes, int ng, const struct _node *nod,
                        int nn, const struct _training *tinf, int max_overlap) {
  int i, j, ndx, mndx, maxndx[2];
  double sc, igm, tigm, maxsc[2], maxigm[2];

  for (i = 0; i < ng; i++) {
    ndx = genes[i].start_ndx;
    sc = nod[ndx].sscore + nod[ndx].cscore;
    igm = 0.0;
    if (i > 0 && nod[ndx].strand == 1 &&
        nod[genes[i - 1].start_ndx].strand == 1)
      igm = intergenic_mod(&nod[genes[i - 1].stop_ndx], &nod[ndx], tinf);
    if (i > 0 && nod[ndx].strand == 1 &&
        nod[genes[i - 1].start_ndx].strand == -1)
      igm = intergenic_mod(&nod[genes[i - 1].start_ndx], &nod[ndx], tinf);
    if (i < ng - 1 && nod[ndx].strand == -1 &&
        nod[genes[i + 1].start_ndx].strand == 1)
      igm = intergenic_mod(&nod[ndx], &nod[genes[i + 1].start_ndx], tinf);
    if (i < ng - 1 && nod[ndx].strand == -1 &&
        nod[genes[i + 1].start_ndx].strand == -1)
      igm = intergenic_mod(&nod[ndx], &nod[genes[i + 1].stop_ndx], tinf);

    maxndx[0] = -1;
    maxndx[1] = -1;
    maxsc[0] = 0.0;
    maxsc[1] = 0.0;
    maxigm[0] = 0.0;
    maxigm[1] = 0.0;
    for (j = ndx - 100; j < ndx + 100; j++) {
      if (j < 0 || j >= nn || j == ndx) continue;
      if (nod[j].type == STOP || nod[j].stop_val != nod[ndx].stop_val) continue;

      tigm = 0.0;
      if (i > 0 && nod[j].strand == 1 &&
          nod[genes[i - 1].start_ndx].strand == 1) {
        if (nod[genes[i - 1].stop_ndx].ndx - nod[j].ndx > max_overlap) continue;
        tigm = intergenic_mod(&nod[genes[i - 1].stop_ndx], &nod[j], tinf);
      }
      if (i > 0 && nod[j].strand == 1 &&
          nod[genes[i - 1].start_ndx].strand == -1) {
        if (nod[genes[i - 1].start_ndx].ndx - nod[j].ndx >= 0) continue;
        tigm = intergenic_mod(&nod[genes[i - 1].start_ndx], &nod[j], tinf);
      }
      if (i < ng - 1 && nod[j].strand == -1 &&
          nod[genes[i + 1].start_ndx].strand == 1) {
        if (nod[j].ndx - nod[genes[i + 1].start_ndx].ndx >= 0) continue;
        tigm = intergenic_mod(&nod[j], &nod[genes[i + 1].start_ndx], tinf);
      }
      if (i < ng - 1 && nod[j].strand == -1 &&
          nod[genes[i + 1].start_ndx].strand == -1) {
        if (nod[j].ndx - nod[genes[i + 1].stop_ndx].ndx > max_overlap) continue;
        tigm = intergenic_mod(&nod[j], &nod[genes[i + 1].stop_ndx], tinf);
      }

      if (maxndx[0] == -1) {
        maxndx[0] = j;
        maxsc[0] = nod[j].cscore + nod[j].sscore;
        maxigm[0] = tigm;
      } else if (nod[j].cscore + nod[j].sscore + tigm > maxsc[0]) {
        maxndx[1] = maxndx[0];
        maxsc[1] = maxsc[0];
        maxigm[1] = maxigm[0];
        maxndx[0] = j;
        maxsc[0] = nod[j].cscore + nod[j].sscore;
        maxigm[0] = tigm;
      } else if (maxndx[1] == -1 ||
                 nod[j].cscore + nod[j].sscore + tigm > maxsc[1]) {
        maxndx[1] = j;
        maxsc[1] = nod[j].cscore + nod[j].sscore;
        maxigm[1] = tigm;
      }
    }

    for (j = 0; j < 2; j++) {
      mndx = maxndx[j];
      if (mndx == -1) continue;

      if (nod[mndx].tscore < nod[ndx].tscore &&
          maxsc[j] - nod[mndx].tscore >=
              sc - nod[ndx].tscore + tinf->st_wt &&
          nod[mndx].rscore > nod[ndx].rscore &&
          nod[mndx].uscore > nod[ndx].uscore &&
          nod[mndx].cscore > nod[ndx].cscore &&
          abs(nod[mndx].ndx - nod[ndx].ndx) > 15) {
        maxsc[j] += nod[ndx].tscore - nod[mndx].tscore;
      } else if (abs(nod[mndx].ndx - nod[ndx].ndx) <= 15 &&
                 nod[mndx].rscore + nod[mndx].tscore >
                     nod[ndx].rscore + nod[ndx].tscore &&
                 nod[ndx].edge == 0 && nod[mndx].edge == 0) {
        if (nod[ndx].cscore > nod[mndx].cscore)
          maxsc[j] += nod[ndx].cscore - nod[mndx].cscore;
        if (nod[ndx].uscore > nod[mndx].uscore)
          maxsc[j] += nod[ndx].uscore - nod[mndx].uscore;
        if (igm > maxigm[j]) maxsc[j] += igm - maxigm[j];
      } else {
        maxsc[j] = -1000.0;
      }
    }

    mndx = -1;
    for (j = 0; j < 2; j++) {
      if (maxndx[j] == -1) continue;
      if (mndx == -1 && maxsc[j] + maxigm[j] > sc + igm)
        mndx = j;
      else if (mndx >= 0 && maxsc[j] + maxigm[j] > maxsc[mndx] + maxigm[mndx])
        mndx = j;
    }
    if (mndx != -1 && nod[maxndx[mndx]].strand == 1) {
      genes[i].start_ndx = maxndx[mndx];
      genes[i].begin = nod[maxndx[mndx]].ndx + 1;
    } else if (mndx != -1 && nod[maxndx[mndx]].strand == -1) {
      genes[i].start_ndx = maxndx[mndx];
      genes[i].end = nod[maxndx[mndx]].ndx + 1;
    }
  }
}

static int snapshot_genes(struct _prodigal_workspace *ws, int ng,
                          uint8_t trans_table) {
  int k;
  if (ensure_out_cap(ws, ng) != 0) return -1;
  for (k = 0; k < ng; k++) {
    const struct _gene *g = &ws->genes[k];
    const struct _node *st = &ws->nodes[g->start_ndx];
    const struct _node *sp = &ws->nodes[g->stop_ndx];
    ws->out_genes[k].start_0 = g->begin - 1;
    ws->out_genes[k].end_0 = g->end;
    ws->out_genes[k].strand = (int8_t)st->strand;
    ws->out_genes[k].partial_5p = (uint8_t)(st->edge != 0);
    ws->out_genes[k].partial_3p = (uint8_t)(sp->edge != 0);
    ws->out_genes[k].trans_table = trans_table;
    ws->out_genes[k].score = (float)(st->cscore + st->sscore);
  }
  return ng;
}

int prodigal_train_sequence(const unsigned char *seq,
                            const unsigned char *rseq, int slen, double gc,
                            int closed, const mask *mlist, int nm,
                            const struct _prodigal_cfg *cfg, int trans_table,
                            int force_nonsd, double start_weight,
                            int simd_mode, struct _training *out_tinf) {
  struct _node *nodes = NULL;
  int nodes_cap = 0, nn, ipath, rc;
  int *gc_frame = NULL;
  struct _prodigal_dp_buf dp;

  memset(out_tinf, 0, sizeof(*out_tinf));
  out_tinf->gc = gc;
  out_tinf->trans_table = trans_table;
  out_tinf->st_wt = start_weight;

  memset(&dp, 0, sizeof(dp));
  dp.simd_mode = simd_mode;

  nn = add_nodes_dyn(seq, rseq, slen, &nodes, &nodes_cap, closed, mlist, nm,
                     out_tinf, cfg);
  if (nn <= 0) {
    free(nodes);
    return (nn < 0) ? -1 : 0;
  }
  qsort(nodes, (size_t)nn, sizeof(struct _node), &compare_nodes);
  if (prodigal_dp_buf_ensure(&dp, nn) != 0) {
    free(nodes);
    prodigal_dp_buf_free(&dp);
    return -1;
  }
  prodigal_dp_buf_index(&dp, nodes, nn);

  gc_frame = calc_most_gc_frame(seq, slen);
  if (gc_frame == NULL) {
    free(nodes);
    prodigal_dp_buf_free(&dp);
    return -1;
  }
  rc = record_gc_bias(gc_frame, nodes, nn, out_tinf);
  free(gc_frame);
  if (rc <= 0) {
    free(nodes);
    prodigal_dp_buf_free(&dp);
    return 0;
  }

  record_overlapping_starts(nodes, nn, out_tinf, 0, cfg->max_overlap);
  ipath = dprog_simd(nodes, nn, out_tinf, 0, &dp);
  if (ipath == -1) {
    free(nodes);
    prodigal_dp_buf_free(&dp);
    return 0;
  }

  rc = calc_dicodon_gene(out_tinf, seq, rseq, slen, nodes, ipath);
  if (rc <= 0) {
    free(nodes);
    prodigal_dp_buf_free(&dp);
    return rc;
  }
  raw_coding_score(seq, rseq, slen, nodes, nn, out_tinf);

  rbs_score(seq, rseq, slen, nodes, nn, out_tinf);
  train_starts_sd(seq, rseq, slen, nodes, nn, out_tinf);
  determine_sd_usage(out_tinf);
  if (force_nonsd == 1) out_tinf->uses_sd = 0;
  if (out_tinf->uses_sd == 0) {
    if (train_starts_nonsd(seq, rseq, slen, nodes, nn, out_tinf) != 0) {
      free(nodes);
      prodigal_dp_buf_free(&dp);
      return -1;
    }
  }

  free(nodes);
  prodigal_dp_buf_free(&dp);
  return 1;
}

int prodigal_predict_single(struct _prodigal_workspace *ws,
                            const unsigned char *seq,
                            const unsigned char *rseq, int slen, int closed,
                            const mask *mlist, int nm,
                            const struct _prodigal_cfg *cfg,
                            const struct _training *tinf) {
  int nn, ipath, ng;

  nn = add_nodes_dyn(seq, rseq, slen, &ws->nodes, &ws->nodes_cap, closed,
                     mlist, nm, tinf, cfg);
  if (nn <= 0) return nn;
  qsort(ws->nodes, (size_t)nn, sizeof(struct _node), &compare_nodes);
  if (prodigal_dp_buf_ensure(&ws->dp, nn) != 0) return -1;
  prodigal_dp_buf_index(&ws->dp, ws->nodes, nn);

  score_nodes(seq, rseq, slen, ws->nodes, nn, tinf, closed, 0);
  record_overlapping_starts(ws->nodes, nn, tinf, 1, cfg->max_overlap);
  ipath = dprog_simd(ws->nodes, nn, tinf, 1, &ws->dp);
  if (ipath == -1) return 0;
  eliminate_bad_genes(ws->nodes, ipath, tinf);
  ng = add_genes_dyn(&ws->genes, &ws->genes_cap, ws->nodes, nn, ipath);
  if (ng <= 0) return ng;
  tweak_final_starts(ws->genes, ng, ws->nodes, nn, tinf, cfg->max_overlap);
  return snapshot_genes(ws, ng, (uint8_t)tinf->trans_table);
}

int prodigal_predict_meta(struct _prodigal_workspace *ws,
                          const unsigned char *seq,
                          const unsigned char *rseq, int slen, double gc,
                          int closed, const mask *mlist, int nm,
                          const struct _prodigal_cfg *cfg,
                          const struct _metagenomic_bin *meta_bins) {
  int i, nn = 0, ipath, ng, best_ng = 0, cur_tt = -1;
  double max_score = -100.0;
  double low = 0.88495 * gc - 0.0102337;
  double high = 0.86596 * gc + 0.1131991;
  if (low > 0.65) low = 0.65;
  if (high < 0.35) high = 0.35;

  for (i = 0; i < NUM_META; i++) {
    const struct _training *tinf = meta_bins[i].tinf;
    if (tinf->gc < low || tinf->gc > high) continue;
    if (tinf->trans_table != cur_tt) {
      cur_tt = tinf->trans_table;
      nn = add_nodes_dyn(seq, rseq, slen, &ws->nodes, &ws->nodes_cap, closed,
                         mlist, nm, tinf, cfg);
      if (nn < 0) return -1;
      if (nn > 0) {
        qsort(ws->nodes, (size_t)nn, sizeof(struct _node), &compare_nodes);
        if (prodigal_dp_buf_ensure(&ws->dp, nn) != 0) return -1;
        prodigal_dp_buf_index(&ws->dp, ws->nodes, nn);
      }
    }
    if (nn == 0) continue;
    reset_node_scores(ws->nodes, nn);
    score_nodes(seq, rseq, slen, ws->nodes, nn, tinf, closed, 1);
    record_overlapping_starts(ws->nodes, nn, tinf, 1, cfg->max_overlap);
    ipath = dprog_simd(ws->nodes, nn, tinf, 1, &ws->dp);
    if (ipath != -1 && ws->nodes[ipath].score > max_score) {
      max_score = ws->nodes[ipath].score;
      eliminate_bad_genes(ws->nodes, ipath, tinf);
      ng = add_genes_dyn(&ws->genes, &ws->genes_cap, ws->nodes, nn, ipath);
      if (ng < 0) return -1;
      tweak_final_starts(ws->genes, ng, ws->nodes, nn, tinf, cfg->max_overlap);
      best_ng = snapshot_genes(ws, ng, (uint8_t)tinf->trans_table);
      if (best_ng < 0) return -1;
    }
  }
  return best_ng;
}

int prodigal_predict_meta_bin(struct _prodigal_workspace *ws,
                              const unsigned char *seq,
                              const unsigned char *rseq, int slen, int closed,
                              const mask *mlist, int nm,
                              const struct _prodigal_cfg *cfg,
                              const struct _training *tinf,
                              double *out_path_score) {
  int nn, ipath, ng;
  *out_path_score = -1000.0;
  nn = add_nodes_dyn(seq, rseq, slen, &ws->nodes, &ws->nodes_cap, closed,
                     mlist, nm, tinf, cfg);
  if (nn <= 0) return nn;
  qsort(ws->nodes, (size_t)nn, sizeof(struct _node), &compare_nodes);
  if (prodigal_dp_buf_ensure(&ws->dp, nn) != 0) return -1;
  prodigal_dp_buf_index(&ws->dp, ws->nodes, nn);

  score_nodes(seq, rseq, slen, ws->nodes, nn, tinf, closed, 1);
  record_overlapping_starts(ws->nodes, nn, tinf, 1, cfg->max_overlap);
  ipath = dprog_simd(ws->nodes, nn, tinf, 1, &ws->dp);
  if (ipath == -1) return 0;
  *out_path_score = ws->nodes[ipath].score;
  if (*out_path_score <= -100.0) return 0;
  eliminate_bad_genes(ws->nodes, ipath, tinf);
  ng = add_genes_dyn(&ws->genes, &ws->genes_cap, ws->nodes, nn, ipath);
  if (ng <= 0) return ng;
  tweak_final_starts(ws->genes, ng, ws->nodes, nn, tinf, cfg->max_overlap);
  return snapshot_genes(ws, ng, (uint8_t)tinf->trans_table);
}
