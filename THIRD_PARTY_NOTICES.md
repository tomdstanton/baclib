# Third-Party Software Notices & Licenses

`baclib` is distributed under the **GNU General Public License v3.0** (`LICENSE`).
Source and binary distributions of `baclib` incorporate or statically link the
following open-source third-party components:

---

## 1. HMMER 3.4 & Easel-Derived Runtime Shim (`rust/vendor/hmmer/`)

**License**: BSD-3-Clause

### HMMER 3.4 Notice
```text
HMMER - Biological sequence analysis with profile hidden Markov models
Copyright (C) 1992-2023 Sean R. Eddy
Copyright (C) 2015-2023 President and Fellows of Harvard College
Copyright (C) 2000-2023 Howard Hughes Medical Institute
Copyright (C) 1995-2006 Washington University School of Medicine
Copyright (C) 1992-1995 MRC Laboratory of Molecular Biology

HMMER includes patent-pending SIMD technology under a nonexclusive
license from the estate of Michael Farrar. You are sublicensed to use
this technology specifically for the use, modification, and
redistribution of HMMER.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of any copyright holder nor the names of
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Easel-Derived Portions (`easel.h`, `esl_shim.c`)
```text
Easel - a library of C functions for biological sequence analysis
Copyright (C) 2023 Howard Hughes Medical Institute
Copyright (C) 2015-2023 President and Fellows of Harvard College
Copyright (C) 2004-2015 Sean R. Eddy

Redistributed under the BSD 3-Clause License reproduced above.
```

---

## 2. Prodigal v2.6.3 & SIMD Skip Prefilter (`rust/vendor/prodigal/`)

**License**: GPL-3.0-or-later (see `LICENSE`)

- **Prodigal v2.6.3**: Copyright (C) 2007-2016 University of Tennessee / UT-Battelle (Doug Hyatt).
- **NEON/AVX2 DP Node-Connection Skip Prefilter (`prodigal_simd.c`, `prodigal_avx2.c`)**: Adapted from `pyrodigal`, Copyright (C) 2020-2025 Martin Larralde.

---

## 3. Rust Crate Dependencies (`rust/Cargo.toml`)

- **`block-aligner` `0.5`** - MIT License, Copyright (c) Daniel Liu (`c0deb0t`).
- **`kodama` `0.3`** - MIT OR Unlicense, Copyright (c) Andrew Gallant (`BurntSushi`).
- **`rayon` `1.12`** - Apache-2.0 OR MIT License, Copyright (c) Josh Stone and Niko Matsakis.
- **`simd-minimizers` `3.1` / `seq-hash` / `packed-seq`** - MIT License, Copyright (c) Ragnar Groot Koerkamp and Igor Martayan.
- **`wide` `1`** - Zlib OR Apache-2.0 OR MIT License, Copyright (c) Daniel "Lokathor" Gee.
- **`zeekstd` `0.6`** - BSD-2-Clause License, Copyright (c) Klaus Post / Martin G. (`rorosen`).
- **`zstd-safe` / `zstd-sys` `8.4` (`libzstd`)** - MIT OR Apache-2.0 License (Rust bindings, Copyright (c) Alexandre Bury) and BSD-3-Clause License (Zstandard C library, Copyright (c) Meta Platforms, Inc. and affiliates).
