/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#ifndef PRODIGAL_METAGENOMIC_H_
#define PRODIGAL_METAGENOMIC_H_

#include "training.h"

#define NUM_META 50

struct _metagenomic_bin {
  int index;
  int clusnum;
  char desc[128];
  double weight;
  double gc;
  const struct _training *tinf;
};

void prodigal_init_meta_bins(struct _metagenomic_bin *meta,
                             struct _training *tinf_storage);

#endif
