/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle
    SIMD DP Dispatch Copyright (C) 2020-2025 Martin Larralde

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#ifndef PRODIGAL_DPROG_H_
#define PRODIGAL_DPROG_H_

#include <math.h>
#include "node.h"
#include "prodigal_simd.h"
#include "sequence.h"

#define MAX_OPP_OVLP 200
#define MAX_NODE_DIST 500

int dprog_simd(struct _node *nod, int nn, const struct _training *tinf,
               int flag, struct _prodigal_dp_buf *dp);
void eliminate_bad_genes(struct _node *nod, int dbeg,
                         const struct _training *tinf);

#endif
