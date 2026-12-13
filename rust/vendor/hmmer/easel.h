/* Minimal self-contained Easel shim for vendored HMMER 3.4 SIMD kernels (BSD-3-Clause).
 * Portions derived from Easel (Copyright (C) 2023 Howard Hughes Medical Institute).
 */
#ifndef eslEASEL_INCLUDED
#define eslEASEL_INCLUDED

#include "esl_config.h"

#include <ctype.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#ifdef _MSC_VER
#ifndef off_t
typedef int64_t off_t;
#endif
#ifndef strcasecmp
#define strcasecmp _stricmp
#endif
#endif

#define eslERRBUFSIZE 128

#define eslOK              0
#define eslFAIL            1
#define eslEOL             2
#define eslEOF             3
#define eslEOD             4
#define eslEMEM            5
#define eslENOTFOUND       6
#define eslEFORMAT         7
#define eslEAMBIGUOUS      8
#define eslEDIVZERO        9
#define eslEINCOMPAT      10
#define eslEINVAL         11
#define eslESYS           12
#define eslECORRUPT       13
#define eslEINCONCEIVABLE 14
#define eslESYNTAX        15
#define eslERANGE         16
#define eslEDUP           17
#define eslENOHALT        18
#define eslENORESULT      19
#define eslENODATA        20
#define eslETYPE          21
#define eslEOVERWRITE     22
#define eslENOSPACE       23
#define eslEUNIMPLEMENTED 24
#define eslENOFORMAT      25
#define eslENOALPHABET    26
#define eslEWRITE         27
#define eslEINACCURATE    28

#define ESL_FAIL(code, errbuf, ...) do { esl_fail(errbuf, __VA_ARGS__); return code; } while (0)
#define ESL_XFAIL(code, errbuf, ...) do { status = code; esl_fail(errbuf, __VA_ARGS__); goto ERROR; } while (0)
#define ESL_EXCEPTION(code, ...) do { (void)0; return code; } while (0)
#define ESL_XEXCEPTION(code, ...) do { status = code; goto ERROR; } while (0)
#define ESL_EXCEPTION_SYS(code, ...) do { (void)0; return code; } while (0)
#define ESL_XEXCEPTION_SYS(code, ...) do { status = code; goto ERROR; } while (0)

#define ESL_ALLOC(p, size) do { \
    size_t esl_sz_ = (size_t)(size); \
    if (esl_sz_ == 0 || ((p) = malloc(esl_sz_)) == NULL) { \
      (p) = NULL; status = eslEMEM; goto ERROR; \
    } \
  } while (0)

#define ESL_RALLOC(p, tmp, newsize) do { \
    size_t esl_sz_ = (size_t)(newsize); \
    if ((p) == NULL) { (tmp) = malloc(esl_sz_); } \
    else             { (tmp) = realloc((p), esl_sz_); } \
    if ((tmp) != NULL) { (p) = (tmp); } \
    else { status = eslEMEM; goto ERROR; } \
  } while (0)

#define ESL_REALLOC(p, newsize) do { \
    void *esltmpp_; \
    size_t esl_sz_ = (size_t)(newsize); \
    if ((p) == NULL) { esltmpp_ = malloc(esl_sz_); } \
    else             { esltmpp_ = realloc((p), esl_sz_); } \
    if (esltmpp_ != NULL) { (p) = esltmpp_; } \
    else { status = eslEMEM; goto ERROR; } \
  } while (0)

#define ESL_MBYTES(x) ((x) * 1048576)
#define ESL_UPROUND(n, m) (((n) + (m) - 1) / (m) * (m))

#define esl_byp_IsInternal(p) ((p) == NULL)
#define esl_byp_IsReturned(p) ((p) != NULL && (*p) == NULL)
#define esl_byp_IsProvided(p) ((p) != NULL && (*p) != NULL)
#define ESL_UNUSED(x) (void)(sizeof((x)))

#define ESL_DPRINTF1(x)
#define ESL_DASSERT1(x)
#define ESL_DPRINTF2(x)
#define ESL_DASSERT2(x)
#define ESL_DPRINTF3(x)
#define ESL_DASSERT3(x)

#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif

#define eslCONST_E     2.71828182845904523536028747135
#define eslCONST_PI    3.14159265358979323846264338328
#define eslCONST_EULER 0.57721566490153286060651209008
#define eslCONST_GOLD  1.61803398874989484820458683437
#define eslCONST_LOG2  0.69314718055994529
#define eslCONST_LOG2R 1.44269504088896341

#if defined(INFINITY)
#define eslINFINITY INFINITY
#else
#define eslINFINITY HUGE_VAL
#endif

#if defined(NAN)
#define eslNaN NAN
#else
#define eslNaN (eslINFINITY / eslINFINITY)
#endif

#define eslSMALLX1 5e-9

typedef uint8_t ESL_DSQ;
typedef int64_t esl_pos_t;

#define eslDSQ_SENTINEL 255
#define eslDSQ_ILLEGAL  254
#define eslDSQ_IGNORED  253
#define eslDSQ_EOL      252
#define eslDSQ_EOD      251

#define ESL_SWAP(x, y, type) do { type esltmpxyz_ = (x); (x) = (y); (y) = esltmpxyz_; } while (0)
#define ESL_MIN(a, b) (((a) < (b)) ? (a) : (b))
#define ESL_MAX(a, b) (((a) > (b)) ? (a) : (b))

static inline float esl_log(double x)   { return (x == 0.0 ? (float)-eslINFINITY : (float)log(x)); }
static inline float esl_log2(double x)  { return (x == 0.0 ? (float)-eslINFINITY : (float)log2(x)); }
static inline float esl_logf(float x)   { return (x == 0.0f ? (float)-eslINFINITY : logf(x)); }
static inline float esl_log2f(float x)  { return (x == 0.0f ? (float)-eslINFINITY : log2f(x)); }

/* Opaque forward declarations for unused CLI/MSA/IO types referenced in hmmer.h */
typedef struct esl_dmatrix_s     ESL_DMATRIX;
typedef struct esl_getopts_s     ESL_GETOPTS;
typedef struct esl_options_s     ESL_OPTIONS;
typedef struct esl_histogram_s   ESL_HISTOGRAM;
typedef struct esl_keyhash_s     ESL_KEYHASH;
typedef struct esl_mixdchlet_s   ESL_MIXDCHLET;
typedef struct esl_msa_s         ESL_MSA;
typedef struct esl_rand64_s      ESL_RAND64;
typedef struct esl_scorematrix_s ESL_SCOREMATRIX;
typedef struct esl_stopwatch_s   ESL_STOPWATCH;
typedef struct esl_ssi_s         ESL_SSI;
typedef struct esl_fileparser_s  ESL_FILEPARSER;

/* Alphabet */
#define eslUNKNOWN     0
#define eslRNA         1
#define eslDNA         2
#define eslAMINO       3
#define eslCOINS       4
#define eslDICE        5
#define eslNONSTANDARD 6

typedef struct {
  int            type;
  int            K;
  int            Kp;
  const char    *sym;
  ESL_DSQ        inmap[128];
  const char    *degen_mem;
  const char   **degen;
  const int     *ndegen;
  const ESL_DSQ *complement;
} ESL_ALPHABET;

#define esl_abc_DigitizeSymbol(a, c) ((a)->inmap[(int)(c)])
#define esl_abc_XIsValid(a, x)       ((x) < (a)->Kp)
#define esl_abc_XIsResidue(a, x)     ((x) < (a)->K || ((x) > (a)->K && (x) < (a)->Kp - 2))
#define esl_abc_XIsCanonical(a, x)   ((x) < (a)->K)
#define esl_abc_XIsGap(a, x)         ((x) == (a)->K)
#define esl_abc_XIsDegenerate(a, x)  ((x) > (a)->K && (x) < (a)->Kp - 2)
#define esl_abc_XIsUnknown(a, x)     ((x) == (a)->Kp - 3)
#define esl_abc_XIsNonresidue(a, x)  ((x) == (a)->Kp - 2)
#define esl_abc_XIsMissing(a, x)     ((x) == (a)->Kp - 1)
#define esl_abc_XGetGap(a)           ((a)->K)
#define esl_abc_XGetUnknown(a)       ((a)->Kp - 3)
#define esl_abc_XGetNonresidue(a)    ((a)->Kp - 2)
#define esl_abc_XGetMissing(a)       ((a)->Kp - 1)
#define esl_abc_CIsCanonical(a, c)   ((unsigned char)(c) < 128 && (a)->inmap[(int)(c)] < (a)->K)

const ESL_ALPHABET *esl_alphabet_GetAmino(void);
int esl_abc_FAvgScVec(const ESL_ALPHABET *a, float *sc);
int esl_abc_FExpectScVec(const ESL_ALPHABET *a, float *sc, const float *p);

/* Sequence wrapper */
typedef struct {
  char               *name;
  char               *acc;
  char               *desc;
  int32_t             tax_id;
  char               *seq;
  ESL_DSQ            *dsq;
  char               *ss;
  int64_t             n;
  int64_t             start;
  int64_t             end;
  int64_t             C;
  int64_t             W;
  int64_t             L;
  char               *source;
  int                 nalloc;
  int                 aalloc;
  int                 dalloc;
  int64_t             salloc;
  int                 srcalloc;
  int64_t             idx;
  off_t               roff;
  off_t               hoff;
  off_t               doff;
  off_t               eoff;
  char              **xr_tag;
  char              **xr;
  int                 nxr;
  const ESL_ALPHABET *abc;
} ESL_SQ;

int esl_sq_CountResidues(const ESL_SQ *sq, int start, int L, float *f);

/* Randomness (exact Easel Knuth LCG matching p7_pipeline_Create) */
typedef struct {
  uint32_t x;
  uint32_t seed;
} ESL_RANDOMNESS;

ESL_RANDOMNESS *esl_randomness_CreateFast(uint32_t seed);
void            esl_randomness_Destroy(ESL_RANDOMNESS *r);
int             esl_randomness_Init(ESL_RANDOMNESS *r, uint32_t seed);
uint32_t        esl_randomness_GetSeed(const ESL_RANDOMNESS *r);
double          esl_random(ESL_RANDOMNESS *r);
int             esl_rnd_FChoose(ESL_RANDOMNESS *r, const float *p, int N);
int             esl_rsq_xfIID(ESL_RANDOMNESS *r, const float *p, int K, int L, ESL_DSQ *dsq);

#define esl_rnd_Roll(a, n) ((int)(esl_random(a) * (double)(n)))

/* 2-state general HMM for P7_BG composition bias filter */
typedef struct {
  int                 M;
  int                 K;
  float              *pi;
  float             **t;
  float             **e;
  float             **eo;
  const ESL_ALPHABET *abc;
} ESL_HMM;

ESL_HMM *esl_hmm_Create(const ESL_ALPHABET *abc, int M);
ESL_HMM *esl_hmm_Clone(const ESL_HMM *hmm);
int      esl_hmm_Configure(ESL_HMM *hmm, float *fq);
void     esl_hmm_Destroy(ESL_HMM *hmm);
int      esl_hmm_Forward2(const ESL_DSQ *dsq, int L, const ESL_HMM *hmm, float *opt_sc);

/* Gumbel & Exponential distributions */
double esl_gumbel_surv(double x, double mu, double lambda);
double esl_gumbel_invcdf(double p, double mu, double lambda);
int    esl_gumbel_FitComplete(double *x, int n, double *ret_mu, double *ret_lambda);
int    esl_gumbel_FitCompleteLoc(double *x, int n, double lambda, double *ret_mu);
double esl_exp_surv(double x, double mu, double lambda);
double esl_exp_logsurv(double x, double mu, double lambda);

/* Single-linkage clustering */
int esl_cluster_SingleLinkage(
    const void *base,
    size_t n,
    size_t size,
    int (*linkfunc)(const void *, const void *, const void *, int *),
    const void *param,
    int *workspace,
    int *assignments,
    int *ret_C);

/* Vector, string & error helpers */
void esl_fail(char *errbuf, const char *format, ...);
void esl_exception(int errcode, int use_errno, const char *sourcefile, int sourceline, const char *format, ...);
int  esl_strdup(const char *s, int64_t n, char **ret_dup);
int  esl_strchop(char *s, int64_t n);

void    esl_vec_FSet(float *vec, int64_t n, float value);
void    esl_vec_ISet(int *vec, int64_t n, int value);
void    esl_vec_FCopy(const float *src, int64_t n, float *dest);
void    esl_vec_ICopy(const int *src, int64_t n, int *dest);
float   esl_vec_FSum(const float *vec, int64_t n);
void    esl_vec_FScale(float *vec, int64_t n, float scale);
void    esl_vec_FNorm(float *vec, int64_t n);
float   esl_vec_FMax(const float *vec, int64_t n);
int64_t esl_vec_FArgMax(const float *vec, int64_t n);
int64_t esl_vec_IArgMax(const int *vec, int64_t n);
void    esl_vec_FAddScaled(float *vec1, const float *vec2, float a, int64_t n);

#endif /* eslEASEL_INCLUDED */
