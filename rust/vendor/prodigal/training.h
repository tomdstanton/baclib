/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
*******************************************************************************/

#ifndef PRODIGAL_TRAIN_H_
#define PRODIGAL_TRAIN_H_

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

struct _prodigal_cfg {
  int min_gene;       /* Minimum internal gene length in bp (default 90) */
  int min_edge_gene;  /* Minimum edge-partial gene length in bp (default 60) */
  int max_overlap;    /* Maximum same-strand gene overlap in bp (default 60) */
  int min_mask;       /* Minimum contiguous N run length to mask (default 50) */
};

struct _training {
  double gc;                    /* GC Content */
  int trans_table;              /* 11 = Standard Microbial, NCBI Trans Table */
  double st_wt;                 /* Start weight */
  double bias[3];               /* GC frame bias for each of the 3 positions */
  double type_wt[3];            /* Weights for ATG vs GTG vs TTG */
  int uses_sd;                  /* 0 if doesn't use SD motif, 1 if it does */
  double rbs_wt[28];            /* Set of weights for RBS scores */
  double ups_comp[32][4];       /* Upstream -1/-2 and -15..-44 base composition */
  double mot_wt[4][4][4096];    /* Weights for upstream non-SD motifs */
  double no_mot;                /* Weight for the case of no motif */
  double gene_dc[4096];         /* Coding dicodon statistics for the genome */
};

size_t prodigal_training_sizeof(void);
void prodigal_init_all_metagenomes(struct _training *out_bins);
void prodigal_init_metagenome(int index, struct _training *tptr);

#endif
