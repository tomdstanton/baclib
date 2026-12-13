/* Static cross-platform configuration for vendored Easel-free HMMER 3.4 (BSD-3-Clause). */
#ifndef P7_CONFIGH_INCLUDED
#define P7_CONFIGH_INCLUDED

#define HMMER_VERSION "3.4"
#define HMMER_DATE "Aug 2023"
#define HMMER_COPYRIGHT "Copyright (C) 2023 Howard Hughes Medical Institute."
#define HMMER_LICENSE "Freely distributed under the BSD open source license."
#define HMMER_URL "http://hmmer.org/"

#define HAVE_STDINT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_STRCASECMP 1

#if defined(__aarch64__) || defined(_M_ARM64)
#ifndef eslENABLE_NEON
#define eslENABLE_NEON 1
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#ifndef eslENABLE_SSE
#define eslENABLE_SSE 1
#endif
#ifndef eslENABLE_SSE4
#define eslENABLE_SSE4 1
#endif
#else
#error "Unsupported target architecture for vendored HMMER 3.4 SIMD backend (expected aarch64 or x86_64)"
#endif

#define p7_MAXABET 20
#define p7_MAXCODE 29
#define p7_MAX_SC_TXTLEN 11
#define p7_RAMLIMIT 32

#ifndef eslDEBUGLEVEL
#define eslDEBUGLEVEL 0
#endif

#endif /* P7_CONFIGH_INCLUDED */
