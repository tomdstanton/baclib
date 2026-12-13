/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle
    SIMD Connection Scoring Copyright (C) 2020-2025 Martin Larralde

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include "dprog.h"

static inline double _intergenic_mod_diff(double start_weight) {
  return -0.15 * start_weight;
}

static inline double _intergenic_mod_same(const struct _node *n1,
                                          const struct _node *n2,
                                          double start_weight) {
  int dist = abs(n1->ndx - n2->ndx);
  int overlap = (n1->ndx + 2 * n1->strand >= n2->ndx);
  double rval = 0.0;

  if ((n1->ndx + 2 == n2->ndx) || (n1->ndx == n2->ndx + 1)) {
    if (n1->strand == 1) {
      if (n2->rscore < 0) rval -= n2->rscore;
      if (n2->uscore < 0) rval -= n2->uscore;
    } else {
      if (n1->rscore < 0) rval -= n1->rscore;
      if (n1->uscore < 0) rval -= n1->uscore;
    }
  }

  if (dist > 3 * OPER_DIST) {
    rval -= 0.15 * start_weight;
  } else if (((dist <= OPER_DIST) && !overlap) || (dist * 4 < OPER_DIST)) {
    rval += (2.0 - ((double)dist / OPER_DIST)) * 0.15 * start_weight;
  }
  return rval;
}

static inline double _intergenic_mod_fast(const struct _node *n1,
                                          const struct _node *n2,
                                          double start_weight) {
  if (n1->strand == n2->strand) {
    return _intergenic_mod_same(n1, n2, start_weight);
  }
  return _intergenic_mod_diff(start_weight);
}

static inline void _score_connection_forward_start(
    const struct _node *nodes,
    const struct _node *PRODIGAL_RESTRICT n1,
    struct _node *PRODIGAL_RESTRICT n2,
    const struct _training *tinf,
    int final_pass) {
  int ovlp = 0;
  int maxfr = -1;
  int left = n1->ndx;
  int right = n2->ndx;
  double score = 0.0;
  double scr_mod = 0.0;

  if ((n1->traceb == -1) && (n1->strand == 1) && (n1->type == STOP)) return;
  if ((n1->traceb == -1) && (n1->strand != 1) && (n1->type != STOP)) return;

  if ((n1->strand == 1) && (n1->type == STOP)) {
    left += 2;
    if (left >= right) return;
    if (final_pass) score = _intergenic_mod_same(n1, n2, tinf->st_wt);
  } else if ((n1->strand != 1) && (n1->type != STOP)) {
    if (left >= right) return;
    if (final_pass) score = _intergenic_mod_diff(tinf->st_wt);
  }

  if (!final_pass) {
    score = ((double)(right - left + 1 - ovlp * 2)) * scr_mod;
  }
  if (n1->score + score >= n2->score) {
    n2->score = n1->score + score;
    n2->traceb = (int)(n1 - nodes);
    n2->ov_mark = maxfr;
  }
}

static inline void _score_connection_forward_stop(
    const struct _node *nodes,
    const struct _node *PRODIGAL_RESTRICT n1,
    struct _node *PRODIGAL_RESTRICT n2,
    const struct _training *tinf,
    int final_pass) {
  const struct _node *n3;
  int ovlp = 0;
  int maxfr = -1;
  int left = n1->ndx;
  int right = n2->ndx;
  double score = 0.0;
  double scr_mod = 0.0;

  if ((n1->traceb == -1) && (n1->strand == 1) && (n1->type == STOP)) return;
  if ((n1->traceb == -1) && (n1->strand != 1) && (n1->type != STOP)) return;

  if ((n1->strand == 1) && (n1->type != STOP)) {
    if (n2->stop_val >= n1->ndx) return;
    right += 2;
    if (final_pass)
      score = n1->cscore + n1->sscore;
    else
      scr_mod = tinf->bias[0] * n1->gc_score[0] +
                tinf->bias[1] * n1->gc_score[1] +
                tinf->bias[2] * n1->gc_score[2];
  } else if ((n1->strand == 1) && (n1->type == STOP)) {
    if (n2->stop_val >= n1->ndx) return;
    if (n1->star_ptr[n2->ndx % 3] == -1) return;
    n3 = &nodes[n1->star_ptr[n2->ndx % 3]];
    left = n3->ndx;
    right += 2;
    if (final_pass)
      score = n3->cscore + n3->sscore + _intergenic_mod_fast(n1, n3, tinf->st_wt);
    else
      scr_mod = tinf->bias[0] * n3->gc_score[0] +
                tinf->bias[1] * n3->gc_score[1] +
                tinf->bias[2] * n3->gc_score[2];
  }

  if (!final_pass) {
    score = ((double)(right - left + 1 - ovlp * 2)) * scr_mod;
  }
  if (n1->score + score >= n2->score) {
    n2->score = n1->score + score;
    n2->traceb = (int)(n1 - nodes);
    n2->ov_mark = maxfr;
  }
}

static inline void _score_connection_backward_start(
    const struct _node *nodes,
    const struct _node *PRODIGAL_RESTRICT n1,
    struct _node *PRODIGAL_RESTRICT n2,
    const struct _training *tinf,
    int final_pass) {
  int bnd;
  int ovlp = 0;
  int maxfr = -1;
  int left = n1->ndx;
  int right = n2->ndx;
  double score = 0.0;
  double scr_mod = 0.0;

  if ((n1->traceb == -1) && (n1->strand == 1) && (n1->type == STOP)) return;
  if ((n1->traceb == -1) && (n1->strand != 1) && (n1->type != STOP)) return;

  if ((n1->strand == -1) && (n1->type == STOP)) {
    if (n1->stop_val <= n2->ndx) return;
    left -= 2;
    if (final_pass)
      score = n2->cscore + n2->sscore;
    else
      scr_mod = tinf->bias[0] * n2->gc_score[0] +
                tinf->bias[1] * n2->gc_score[1] +
                tinf->bias[2] * n2->gc_score[2];
  } else if ((n1->strand == 1) && (n1->type == STOP)) {
    if (n2->stop_val - 2 >= n1->ndx + 2) return;
    ovlp = (n1->ndx + 2) - (n2->stop_val - 2) + 1;
    if (ovlp >= MAX_OPP_OVLP) return;
    if ((n1->ndx - n2->stop_val) >= (n2->ndx - n1->ndx + 3)) return;
    bnd = (n1->traceb == -1) ? 0 : nodes[n1->traceb].ndx;
    if ((n1->ndx - n2->stop_val) >= (n2->stop_val - 3 - bnd)) return;
    left = n2->stop_val - 2;
    if (final_pass)
      score = n2->cscore + n2->sscore + _intergenic_mod_diff(tinf->st_wt);
    else
      scr_mod = tinf->bias[0] * n2->gc_score[0] +
                tinf->bias[1] * n2->gc_score[1] +
                tinf->bias[2] * n2->gc_score[2];
  }

  if (!final_pass) {
    score = ((double)(right - left + 1 - ovlp * 2)) * scr_mod;
  }
  if (n1->score + score >= n2->score) {
    n2->score = n1->score + score;
    n2->traceb = (int)(n1 - nodes);
    n2->ov_mark = maxfr;
  }
}

static inline void _score_connection_backward_stop(
    const struct _node *nodes,
    const struct _node *PRODIGAL_RESTRICT n1,
    struct _node *PRODIGAL_RESTRICT n2,
    const struct _training *tinf,
    int final_pass) {
  const struct _node *n3;
  int i;
  int ovlp = 0;
  int maxfr = -1;
  int left = n1->ndx;
  int right = n2->ndx;
  double maxval;
  double curval;
  double score = 0.0;
  double scr_mod = 0.0;

  if ((n1->traceb == -1) && (n1->strand == 1) && (n1->type == STOP)) return;
  if ((n1->traceb == -1) && (n1->strand != 1) && (n1->type != STOP)) return;

  if ((n1->strand == 1) && (n1->type == STOP)) {
    left += 2;
    right -= 2;
    if (left >= right) return;
    maxfr = -1;
    maxval = 0.0;
    for (i = 0; i < 3; i++) {
      if (n2->star_ptr[i] == -1) continue;
      n3 = &nodes[n2->star_ptr[i]];
      ovlp = left - n3->stop_val + 3;
      if (ovlp <= 0 || ovlp >= MAX_OPP_OVLP) continue;
      if (ovlp >= n3->ndx - left) continue;
      if (n1->traceb == -1) continue;
      if (ovlp >= n3->stop_val - nodes[n1->traceb].ndx - 2) continue;
      curval = n3->cscore + n3->sscore + _intergenic_mod_fast(n3, n2, tinf->st_wt);
      if ((final_pass && curval > maxval) ||
          (!final_pass &&
           tinf->bias[0] * n3->gc_score[0] + tinf->bias[1] * n3->gc_score[1] +
                   tinf->bias[2] * n3->gc_score[2] >
               maxval)) {
        maxfr = i;
        maxval = curval;
      }
    }
    if (maxfr != -1) {
      n3 = &nodes[n2->star_ptr[maxfr]];
      if (final_pass)
        score = n3->cscore + n3->sscore + _intergenic_mod_fast(n3, n2, tinf->st_wt);
      else
        scr_mod = tinf->bias[0] * n3->gc_score[0] +
                  tinf->bias[1] * n3->gc_score[1] +
                  tinf->bias[2] * n3->gc_score[2];
    } else if (final_pass) {
      score = _intergenic_mod_diff(tinf->st_wt);
    }
  } else if ((n1->strand != 1) && (n1->type != STOP)) {
    right -= 2;
    if (left >= right) return;
    if (final_pass) score = _intergenic_mod_same(n1, n2, tinf->st_wt);
  } else if ((n1->strand != 1) && (n1->type == STOP)) {
    if (n1->stop_val <= n2->ndx) return;
    if (n2->star_ptr[n1->ndx % 3] == -1) return;
    n3 = &nodes[n2->star_ptr[n1->ndx % 3]];
    left -= 2;
    right = n3->ndx;
    if (final_pass)
      score = n3->cscore + n3->sscore + _intergenic_mod_fast(n3, n2, tinf->st_wt);
    else
      scr_mod = tinf->bias[0] * n3->gc_score[0] +
                tinf->bias[1] * n3->gc_score[1] +
                tinf->bias[2] * n3->gc_score[2];
  }

  if (!final_pass) {
    score = ((double)(right - left + 1 - ovlp * 2)) * scr_mod;
  }
  if (n1->score + score >= n2->score) {
    n2->score = n1->score + score;
    n2->traceb = (int)(n1 - nodes);
    n2->ov_mark = maxfr;
  }
}

int dprog_simd(struct _node *nod, int nn, const struct _training *tinf,
               int flag, struct _prodigal_dp_buf *dp) {
  int i, j, min, max_ndx = -1, path, nxt, tmp, kind;
  double max_sc = -1.0;

  if (nn <= 0) return -1;
  for (i = 0; i < nn; i++) {
    nod[i].score = 0.0;
    nod[i].traceb = -1;
    nod[i].tracef = -1;
  }

  for (i = 0; i < nn; i++) {
    min = (i < MAX_NODE_DIST) ? 0 : (i - MAX_NODE_DIST);
    if (nod[i].strand == -1 && nod[i].type != STOP &&
        nod[min].ndx > nod[i].stop_val) {
      while (min > 0 && nod[min].ndx > nod[i].stop_val) min--;
    }
    if (nod[i].strand == 1 && nod[i].type == STOP &&
        nod[min].ndx > nod[i].stop_val) {
      while (min > 0 && nod[min].ndx > nod[i].stop_val) min--;
    }
    if (min < MAX_NODE_DIST) min = 0;
    else min = min - MAX_NODE_DIST;

    prodigal_compute_skippable(dp, min, i);
    kind = 2 * (dp->strands[i] != 1) + 1 * (dp->types[i] == STOP);
    switch (kind) {
      case 0:
        for (j = min; j < i; j++) {
          if (!dp->skip[j])
            _score_connection_forward_start(nod, &nod[j], &nod[i], tinf, flag);
        }
        break;
      case 1:
        for (j = min; j < i; j++) {
          if (!dp->skip[j])
            _score_connection_forward_stop(nod, &nod[j], &nod[i], tinf, flag);
        }
        break;
      case 2:
        for (j = min; j < i; j++) {
          if (!dp->skip[j])
            _score_connection_backward_start(nod, &nod[j], &nod[i], tinf, flag);
        }
        break;
      default:
        for (j = min; j < i; j++) {
          if (!dp->skip[j])
            _score_connection_backward_stop(nod, &nod[j], &nod[i], tinf, flag);
        }
        break;
    }
  }

  for (i = nn - 1; i >= 0; i--) {
    if (nod[i].strand == 1 && nod[i].type != STOP) continue;
    if (nod[i].strand == -1 && nod[i].type == STOP) continue;
    if (nod[i].score > max_sc) {
      max_sc = nod[i].score;
      max_ndx = i;
    }
  }
  if (max_ndx == -1) return -1;

  /* First Pass: untangle the triple overlaps */
  path = max_ndx;
  while (nod[path].traceb != -1) {
    nxt = nod[path].traceb;
    if (nod[path].strand == -1 && nod[path].type == STOP &&
        nod[nxt].strand == 1 && nod[nxt].type == STOP &&
        nod[path].ov_mark != -1 && nod[path].ndx > nod[nxt].ndx) {
      tmp = nod[path].star_ptr[nod[path].ov_mark];
      for (i = tmp; nod[i].ndx != nod[tmp].stop_val; i--);
      nod[path].traceb = tmp;
      nod[tmp].traceb = i;
      nod[i].ov_mark = -1;
      nod[i].traceb = nxt;
    }
    path = nod[path].traceb;
  }

  /* Second Pass: Untangle the simple overlaps */
  path = max_ndx;
  while (nod[path].traceb != -1) {
    nxt = nod[path].traceb;
    if (nod[path].strand == -1 && nod[path].type != STOP &&
        nod[nxt].strand == 1 && nod[nxt].type == STOP) {
      for (i = path; nod[i].ndx != nod[path].stop_val; i--);
      nod[path].traceb = i;
      nod[i].traceb = nxt;
    }
    if (nod[path].strand == 1 && nod[path].type == STOP &&
        nod[nxt].strand == 1 && nod[nxt].type == STOP) {
      nod[path].traceb = nod[nxt].star_ptr[(nod[path].ndx) % 3];
      nod[nod[path].traceb].traceb = nxt;
    }
    if (nod[path].strand == -1 && nod[path].type == STOP &&
        nod[nxt].strand == -1 && nod[nxt].type == STOP) {
      nod[path].traceb = nod[path].star_ptr[(nod[nxt].ndx) % 3];
      nod[nod[path].traceb].traceb = nxt;
    }
    path = nod[path].traceb;
  }

  /* Mark forward pointers */
  path = max_ndx;
  while (nod[path].traceb != -1) {
    nod[nod[path].traceb].tracef = path;
    path = nod[path].traceb;
  }

  if (nod[max_ndx].traceb == -1) return -1;
  return max_ndx;
}

void eliminate_bad_genes(struct _node *nod, int dbeg,
                         const struct _training *tinf) {
  int path;

  if (dbeg == -1) return;
  path = dbeg;
  while (nod[path].traceb != -1) path = nod[path].traceb;
  while (nod[path].tracef != -1) {
    if (nod[path].strand == 1 && nod[path].type == STOP)
      nod[nod[path].tracef].sscore +=
          intergenic_mod(&nod[path], &nod[nod[path].tracef], tinf);
    if (nod[path].strand == -1 && nod[path].type != STOP)
      nod[path].sscore +=
          intergenic_mod(&nod[path], &nod[nod[path].tracef], tinf);
    path = nod[path].tracef;
  }

  path = dbeg;
  while (nod[path].traceb != -1) path = nod[path].traceb;
  while (nod[path].tracef != -1) {
    if (nod[path].strand == 1 && nod[path].type != STOP &&
        nod[path].cscore + nod[path].sscore < 0) {
      nod[path].elim = 1;
      nod[nod[path].tracef].elim = 1;
    }
    if (nod[path].strand == -1 && nod[path].type == STOP &&
        nod[nod[path].tracef].cscore + nod[nod[path].tracef].sscore < 0) {
      nod[path].elim = 1;
      nod[nod[path].tracef].elim = 1;
    }
    path = nod[path].tracef;
  }
}
