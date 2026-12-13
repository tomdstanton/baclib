/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*******************************************************************************/

#include <stdio.h>
#include <string.h>
#include "metagenomic.h"

struct _meta_desc_spec {
  const char *name;
  const char *domain;
  double gc_pct;
};

static const struct _meta_desc_spec META_SPECS[NUM_META] = {
  { "Mycoplasma_bovis_PG45", "B", 29.31 },
  { "Mycoplasma_pneumoniae_M129", "B", 40.01 },
  { "Mycoplasma_suis_Illinois", "B", 31.08 },
  { "Aeropyrum_pernix_K1", "A", 56.31 },
  { "Akkermansia_muciniphila_ATCC_BAA_835", "B", 55.76 },
  { "Anaplasma_marginale_Maries", "B", 49.76 },
  { "Anaplasma_phagocytophilum_HZ", "B", 41.64 },
  { "Archaeoglobus_fulgidus_DSM_4304", "A", 48.58 },
  { "Bacteroides_fragilis_NCTC_9343", "B", 43.19 },
  { "Brucella_canis_ATCC_23365", "B", 57.21 },
  { "Burkholderia_rhizoxinica_HKI_454", "B", 59.70 },
  { "Candidatus_Amoebophilus_asiaticus_5a2", "B", 35.05 },
  { "Candidatus_Korarchaeum_cryptofilum_OPF8", "A", 49.00 },
  { "Catenulispora_acidiphila_DSM_44928", "B", 69.77 },
  { "Cenarchaeum_symbiosum_B", "A", 57.19 },
  { "Chlorobium_phaeobacteroides_BS1", "B", 48.93 },
  { "Chlorobium_tepidum_TLS", "B", 56.53 },
  { "Desulfotomaculum_acetoxidans_DSM_771", "B", 41.55 },
  { "Desulfurococcus_kamchatkensis_1221n", "B", 45.34 },
  { "Erythrobacter_litoralis_HTCC2594", "B", 63.07 },
  { "Escherichia_coli_UMN026", "B", 50.72 },
  { "Haloquadratum_walsbyi_DSM_16790", "A", 47.86 },
  { "Halorubrum_lacusprofundi_ATCC_49239", "A", 57.14 },
  { "Hyperthermus_butylicus_DSM_5456", "A", 53.74 },
  { "Ignisphaera_aggregans_DSM_17230", "A", 35.69 },
  { "Marinobacter_aquaeolei_VT8", "B", 57.27 },
  { "Methanopyrus_kandleri_AV19", "A", 61.16 },
  { "Methanosphaerula_palustris_E1_9c", "A", 55.35 },
  { "Methanothermobacter_thermautotrophicus_Delta_H", "B", 49.54 },
  { "Methylacidiphilum_infernorum_V4", "B", 45.48 },
  { "Mycobacterium_leprae_TN", "B", 57.80 },
  { "Natrialba_magadii_ATCC_43099", "A", 61.42 },
  { "Orientia_tsutsugamushi_Boryong", "B", 30.53 },
  { "Pelotomaculum_thermopropionicum_SI", "B", 52.96 },
  { "Prochlorococcus_marinus_MIT_9313", "B", 50.74 },
  { "Pyrobaculum_aerophilum_IM2", "A", 51.36 },
  { "Ralstonia_solanacearum_PSI07", "B", 66.13 },
  { "Rhizobium_NGR234", "B", 58.49 },
  { "Rhodococcus_jostii_RHA1", "B", 65.05 },
  { "Rickettsia_conorii_Malish_7", "B", 32.44 },
  { "Rothia_dentocariosa_ATCC_17931", "B", 53.69 },
  { "Shigella_dysenteriae_Sd197", "B", 51.25 },
  { "Synechococcus_CC9605", "B", 59.22 },
  { "Synechococcus_JA_2_3B_a_2_13_", "B", 58.45 },
  { "Thermoplasma_volcanium_GSS1", "A", 39.92 },
  { "Treponema_pallidum_Nichols", "B", 52.77 },
  { "Tropheryma_whipplei_TW08_27", "B", 46.31 },
  { "Xenorhabdus_nematophila_ATCC_19061", "B", 44.15 },
  { "Xylella_fastidiosa_Temecula1", "B", 51.78 },
  { "_Nostoc_azollae__0708", "B", 38.45 }
};

void prodigal_init_meta_bins(struct _metagenomic_bin *meta,
                             struct _training *tinf_storage) {
  int i;
  prodigal_init_all_metagenomes(tinf_storage);
  for (i = 0; i < NUM_META; i++) {
    memset(&meta[i], 0, sizeof(struct _metagenomic_bin));
    meta[i].index = i;
    meta[i].tinf = &tinf_storage[i];
    snprintf(meta[i].desc, sizeof(meta[i].desc), "%d|%s|%s|%.1f|%d|%d",
             i, META_SPECS[i].name, META_SPECS[i].domain, META_SPECS[i].gc_pct,
             tinf_storage[i].trans_table, tinf_storage[i].uses_sd);
  }
}
