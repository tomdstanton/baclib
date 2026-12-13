/* Minimal self-contained Easel runtime shim for vendored HMMER 3.4 SIMD kernels (BSD-3-Clause).
 * Portions derived from Easel (Copyright (C) 2023 Howard Hughes Medical Institute).
 */
#include "easel.h"
#include "hmmer.h"

/* 1. Static Amino Alphabet ("ACDEFGHIKLMNPQRSTVWY-BJZOUX*~", K=20, Kp=29) */
static const char kAminoSym[30] = "ACDEFGHIKLMNPQRSTVWY-BJZOUX*~";

static char     g_amino_degen_mem[29 * 20];
static const char *g_amino_degen_ptrs[29];
static int      g_amino_ndegen[29];
static ESL_ALPHABET g_amino_abc;
static int      g_amino_ready = 0;

static void init_amino_alphabet(void) {
  int x, i;
  if (g_amino_ready) return;

  memset(g_amino_degen_mem, 0, sizeof(g_amino_degen_mem));
  memset(g_amino_ndegen, 0, sizeof(g_amino_ndegen));
  for (x = 0; x < 29; x++) {
    g_amino_degen_ptrs[x] = &g_amino_degen_mem[x * 20];
  }
  for (x = 0; x < 20; x++) {
    g_amino_degen_mem[x * 20 + x] = 1;
    g_amino_ndegen[x] = 1;
  }
  /* B (21) = D(2), N(11) */
  g_amino_degen_mem[21 * 20 + 2]  = 1;
  g_amino_degen_mem[21 * 20 + 11] = 1;
  g_amino_ndegen[21] = 2;
  /* J (22) = I(7), L(9) */
  g_amino_degen_mem[22 * 20 + 7] = 1;
  g_amino_degen_mem[22 * 20 + 9] = 1;
  g_amino_ndegen[22] = 2;
  /* Z (23) = E(3), Q(13) */
  g_amino_degen_mem[23 * 20 + 3]  = 1;
  g_amino_degen_mem[23 * 20 + 13] = 1;
  g_amino_ndegen[23] = 2;
  /* O (24) = K(8) */
  g_amino_degen_mem[24 * 20 + 8] = 1;
  g_amino_ndegen[24] = 1;
  /* U (25) = C(1) */
  g_amino_degen_mem[25 * 20 + 1] = 1;
  g_amino_ndegen[25] = 1;
  /* X (26) = all 20 canonicals */
  for (i = 0; i < 20; i++) g_amino_degen_mem[26 * 20 + i] = 1;
  g_amino_ndegen[26] = 20;

  g_amino_abc.type = eslAMINO;
  g_amino_abc.K    = 20;
  g_amino_abc.Kp   = 29;
  g_amino_abc.sym  = kAminoSym;
  for (i = 0; i < 128; i++) g_amino_abc.inmap[i] = eslDSQ_ILLEGAL;
  for (x = 0; x < 29; x++) {
    unsigned char uc = (unsigned char)kAminoSym[x];
    g_amino_abc.inmap[uc] = (ESL_DSQ)x;
    if (uc >= 'A' && uc <= 'Z') {
      g_amino_abc.inmap[uc + 32] = (ESL_DSQ)x;
    }
  }
  g_amino_abc.degen_mem  = g_amino_degen_mem;
  g_amino_abc.degen      = g_amino_degen_ptrs;
  g_amino_abc.ndegen     = g_amino_ndegen;
  g_amino_abc.complement = NULL;
  g_amino_ready = 1;
}

const ESL_ALPHABET *esl_alphabet_GetAmino(void) {
  if (!g_amino_ready) init_amino_alphabet();
  return &g_amino_abc;
}

int p7_AminoFrequencies(float *f) {
  /* Standard Swiss-Prot background frequencies from HMMER 3.4 hmmer.c */
  f[0]  = 0.0787945f; /* A */
  f[1]  = 0.0151600f; /* C */
  f[2]  = 0.0535222f; /* D */
  f[3]  = 0.0668298f; /* E */
  f[4]  = 0.0397062f; /* F */
  f[5]  = 0.0695071f; /* G */
  f[6]  = 0.0229198f; /* H */
  f[7]  = 0.0590092f; /* I */
  f[8]  = 0.0594422f; /* K */
  f[9]  = 0.0963728f; /* L */
  f[10] = 0.0237718f; /* M */
  f[11] = 0.0414386f; /* N */
  f[12] = 0.0482904f; /* P */
  f[13] = 0.0395639f; /* Q */
  f[14] = 0.0540978f; /* R */
  f[15] = 0.0683364f; /* S */
  f[16] = 0.0540687f; /* T */
  f[17] = 0.0673417f; /* V */
  f[18] = 0.0114135f; /* W */
  f[19] = 0.0304133f; /* Y */
  return eslOK;
}

int esl_abc_FAvgScVec(const ESL_ALPHABET *a, float *sc) {
  int x, i;
  for (x = a->K + 1; x <= a->Kp - 3; x++) {
    float res = 0.0f;
    if (a->ndegen[x] > 0) {
      for (i = 0; i < a->K; i++) {
        if (a->degen[x][i]) res += sc[i];
      }
      res /= (float)a->ndegen[x];
    }
    sc[x] = res;
  }
  return eslOK;
}

int esl_abc_FExpectScVec(const ESL_ALPHABET *a, float *sc, const float *p) {
  int x, i;
  for (x = a->K + 1; x <= a->Kp - 3; x++) {
    float num = 0.0f, den = 0.0f;
    for (i = 0; i < a->K; i++) {
      if (a->degen[x][i]) {
        num += sc[i] * p[i];
        den += p[i];
      }
    }
    sc[x] = (den > 0.0f) ? (num / den) : 0.0f;
  }
  return eslOK;
}

int esl_sq_CountResidues(const ESL_SQ *sq, int start, int L, float *f) {
  int pos, i;
  const ESL_ALPHABET *a;
  if (sq == NULL || sq->dsq == NULL || f == NULL) return eslEINVAL;
  a = sq->abc;
  esl_vec_FSet(f, a->K, 0.0f);
  for (pos = start; pos < start + L && pos <= sq->n; pos++) {
    ESL_DSQ x = sq->dsq[pos];
    if (x < a->K) {
      f[x] += 1.0f;
    } else if (x > a->K && x < a->Kp - 2 && a->ndegen[x] > 0) {
      float share = 1.0f / (float)a->ndegen[x];
      for (i = 0; i < a->K; i++) {
        if (a->degen[x][i]) f[i] += share;
      }
    }
  }
  return eslOK;
}

/* 2. Exact Easel Fast Randomness (Knuth LCG matching p7_pipeline_Create) */
static uint32_t esl_mix3_u32(uint32_t a, uint32_t b, uint32_t c) {
  a -= b; a -= c; a ^= (c >> 13);
  b -= c; b -= a; b ^= (a << 8);
  c -= a; c -= b; c ^= (b >> 13);
  a -= b; a -= c; a ^= (c >> 12);
  b -= c; b -= a; b ^= (a << 16);
  c -= a; c -= b; c ^= (b >> 5);
  a -= b; a -= c; a ^= (c >> 3);
  b -= c; b -= a; b ^= (a << 10);
  c -= a; c -= b; c ^= (b >> 15);
  return c;
}

int esl_randomness_Init(ESL_RANDOMNESS *r, uint32_t seed) {
  if (seed == 0) seed = 42u;
  r->seed = seed;
  r->x    = esl_mix3_u32(seed, 87654321u, 12345678u);
  if (r->x == 0) r->x = 42u;
  return eslOK;
}

ESL_RANDOMNESS *esl_randomness_CreateFast(uint32_t seed) {
  int status;
  ESL_RANDOMNESS *r = NULL;
  ESL_ALLOC(r, sizeof(ESL_RANDOMNESS));
  r->x    = 0;
  r->seed = 0;
  esl_randomness_Init(r, seed);
  return r;
ERROR:
  (void)status;
  return NULL;
}

void esl_randomness_Destroy(ESL_RANDOMNESS *r) { free(r); }
uint32_t esl_randomness_GetSeed(const ESL_RANDOMNESS *r) { return r->seed; }

double esl_random(ESL_RANDOMNESS *r) {
  r->x = r->x * 69069u + 1u;
  return ((double)r->x / 4294967296.0);
}

int esl_rnd_FChoose(ESL_RANDOMNESS *r, const float *p, int N) {
  double norm = 0.0, sum = 0.0, roll;
  int i;
  for (i = 0; i < N; i++) norm += (double)p[i];
  if (norm <= 0.0) return 0;
  roll = esl_random(r);
  for (i = 0; i < N; i++) {
    sum += (double)p[i];
    if (roll < (sum / norm)) return i;
  }
  return N - 1;
}

int esl_rsq_xfIID(ESL_RANDOMNESS *r, const float *p, int K, int L, ESL_DSQ *dsq) {
  int i;
  dsq[0] = eslDSQ_SENTINEL;
  for (i = 1; i <= L; i++) dsq[i] = (ESL_DSQ)esl_rnd_FChoose(r, p, K);
  dsq[L + 1] = eslDSQ_SENTINEL;
  return eslOK;
}

/* 3. 2-state ESL_HMM for P7_BG composition bias filter (zero-alloc Forward2) */
ESL_HMM *esl_hmm_Create(const ESL_ALPHABET *abc, int M) {
  int status, k, x;
  ESL_HMM *hmm = NULL;
  ESL_ALLOC(hmm, sizeof(ESL_HMM));
  memset(hmm, 0, sizeof(*hmm));
  hmm->M   = M;
  hmm->K   = abc->K;
  hmm->abc = abc;
  ESL_ALLOC(hmm->pi, sizeof(float) * (M + 1));
  ESL_ALLOC(hmm->t,  sizeof(float *) * M);
  ESL_ALLOC(hmm->e,  sizeof(float *) * M);
  ESL_ALLOC(hmm->eo, sizeof(float *) * abc->Kp);
  hmm->t[0]  = NULL;
  hmm->e[0]  = NULL;
  hmm->eo[0] = NULL;
  ESL_ALLOC(hmm->t[0],  sizeof(float) * M * (M + 1));
  ESL_ALLOC(hmm->e[0],  sizeof(float) * M * abc->K);
  ESL_ALLOC(hmm->eo[0], sizeof(float) * abc->Kp * M);
  for (k = 1; k < M; k++) {
    hmm->t[k] = hmm->t[0] + k * (M + 1);
    hmm->e[k] = hmm->e[0] + k * abc->K;
  }
  for (x = 1; x < abc->Kp; x++) {
    hmm->eo[x] = hmm->eo[0] + x * M;
  }
  memset(hmm->pi,    0, sizeof(float) * (M + 1));
  memset(hmm->t[0],  0, sizeof(float) * M * (M + 1));
  memset(hmm->e[0],  0, sizeof(float) * M * abc->K);
  memset(hmm->eo[0], 0, sizeof(float) * abc->Kp * M);
  return hmm;
ERROR:
  (void)status;
  esl_hmm_Destroy(hmm);
  return NULL;
}

ESL_HMM *esl_hmm_Clone(const ESL_HMM *src) {
  ESL_HMM *dst;
  if (src == NULL) return NULL;
  dst = esl_hmm_Create(src->abc, src->M);
  if (dst == NULL) return NULL;
  memcpy(dst->pi,    src->pi,    sizeof(float) * (src->M + 1));
  memcpy(dst->t[0],  src->t[0],  sizeof(float) * src->M * (src->M + 1));
  memcpy(dst->e[0],  src->e[0],  sizeof(float) * src->M * src->abc->K);
  memcpy(dst->eo[0], src->eo[0], sizeof(float) * src->abc->Kp * src->M);
  return dst;
}

void esl_hmm_Destroy(ESL_HMM *hmm) {
  if (hmm == NULL) return;
  if (hmm->t  && hmm->t[0])  free(hmm->t[0]);
  if (hmm->e  && hmm->e[0])  free(hmm->e[0]);
  if (hmm->eo && hmm->eo[0]) free(hmm->eo[0]);
  free(hmm->t);
  free(hmm->e);
  free(hmm->eo);
  free(hmm->pi);
  free(hmm);
}

int esl_hmm_Configure(ESL_HMM *hmm, float *fq) {
  int k, x;
  float sc[p7_MAXCODE];
  const ESL_ALPHABET *abc = hmm->abc;
  for (k = 0; k < hmm->M; k++) {
    for (x = 0; x < abc->K; x++) {
      sc[x] = (fq[x] > 0.0f) ? (hmm->e[k][x] / fq[x]) : 0.0f;
    }
    sc[abc->K]      = 0.0f;
    sc[abc->Kp - 2] = 0.0f;
    sc[abc->Kp - 1] = 0.0f;
    esl_abc_FExpectScVec(abc, sc, fq);
    for (x = 0; x < abc->Kp; x++) hmm->eo[x][k] = sc[x];
  }
  return eslOK;
}

int esl_hmm_Forward2(const ESL_DSQ *dsq, int L, const ESL_HMM *hmm, float *opt_sc) {
  const float kScaleUp   = 1048576.0f;           /* 2^20 (lossless IEEE-754 exponent shift) */
  const float kScaleDown = 1.0f / 1048576.0f;    /* 2^-20 */
  const float kLnScale   = 13.862943611198906f;  /* 20 * ln(2) */
  int i;
  float d0, d1, n0, n1, mx;
  float t00, t01, t10, t11, end_prob;
  float logsc = 0.0f;
  if (L == 0) {
    if (opt_sc) *opt_sc = logf(hmm->pi[2]);
    return eslOK;
  }
  d0 = hmm->eo[dsq[1]][0] * hmm->pi[0];
  d1 = hmm->eo[dsq[1]][1] * hmm->pi[1];
  if (d0 <= 0.0f && d1 <= 0.0f) {
    if (opt_sc) *opt_sc = (float)-eslINFINITY;
    return eslOK;
  }
  t00 = hmm->t[0][0];
  t01 = hmm->t[0][1];
  t10 = hmm->t[1][0];
  t11 = hmm->t[1][1];

  for (i = 2; i <= L; i++) {
    const float *eo = hmm->eo[dsq[i]];
    n0 = (d0 * t00 + d1 * t10) * eo[0];
    n1 = (d0 * t01 + d1 * t11) * eo[1];
    mx = (n0 > n1) ? n0 : n1;
    if (mx < kScaleDown) {
      if (mx <= 0.0f) {
        if (opt_sc) *opt_sc = (float)-eslINFINITY;
        return eslOK;
      }
      do {
        n0 *= kScaleUp;
        n1 *= kScaleUp;
        mx *= kScaleUp;
        logsc -= kLnScale;
      } while (mx < kScaleDown);
    } else if (mx > kScaleUp) {
      do {
        n0 *= kScaleDown;
        n1 *= kScaleDown;
        mx *= kScaleDown;
        logsc += kLnScale;
      } while (mx > kScaleUp);
    }
    d0 = n0;
    d1 = n1;
  }
  end_prob = d0 * hmm->t[0][2] + d1 * hmm->t[1][2];
  if (end_prob <= 0.0f) {
    if (opt_sc) *opt_sc = (float)-eslINFINITY;
    return eslOK;
  }
  if (opt_sc) *opt_sc = logsc + logf(end_prob);
  return eslOK;
}

/* 4. Gumbel & Exponential Distributions */
double esl_gumbel_surv(double x, double mu, double lambda) {
  double y  = lambda * (x - mu);
  double ey = -exp(-y);
  if (fabs(ey) < eslSMALLX1) return -ey;
  return 1.0 - exp(ey);
}

double esl_gumbel_invcdf(double p, double mu, double lambda) {
  return mu - (log(-log(p)) / lambda);
}

static void lawless416(const double *x, int n, double lambda, double *ret_f, double *ret_df) {
  double esum = 0.0, xesum = 0.0, xxesum = 0.0, xsum = 0.0;
  int i;
  for (i = 0; i < n; i++) {
    double e = exp(-lambda * x[i]);
    xsum   += x[i];
    xesum  += x[i] * e;
    xxesum += x[i] * x[i] * e;
    esum   += e;
  }
  *ret_f  = (1.0 / lambda) - (xsum / (double)n) + (xesum / esum);
  *ret_df = ((xesum / esum) * (xesum / esum)) - (xxesum / esum) - (1.0 / (lambda * lambda));
}

int esl_gumbel_FitComplete(double *x, int n, double *ret_mu, double *ret_lambda) {
  double mean = 0.0, var = 0.0, lambda, mu, fx, dfx, esum = 0.0;
  const double tol = 1e-5;
  int i;
  if (n <= 1) { *ret_mu = 0.0; *ret_lambda = 0.0; return eslEINVAL; }
  for (i = 0; i < n; i++) mean += x[i];
  mean /= (double)n;
  for (i = 0; i < n; i++) {
    double d = x[i] - mean;
    var += d * d;
  }
  var /= (double)(n - 1);
  if (var <= 0.0) var = 1.0;
  lambda = eslCONST_PI / sqrt(6.0 * var);

  for (i = 0; i < 100; i++) {
    lawless416(x, n, lambda, &fx, &dfx);
    if (fabs(fx) < tol) break;
    lambda = lambda - fx / dfx;
    if (lambda <= 0.0) lambda = 0.001;
  }
  if (i == 100) {
    double left = 0.0, right = eslCONST_PI / sqrt(6.0 * var), mid = right;
    lawless416(x, n, right, &fx, &dfx);
    while (fx > 0.0) {
      right *= 2.0;
      if (right > 1000.0) { *ret_mu = 0.0; *ret_lambda = 0.0; return eslENORESULT; }
      lawless416(x, n, right, &fx, &dfx);
    }
    for (i = 0; i < 100; i++) {
      mid = 0.5 * (left + right);
      lawless416(x, n, mid, &fx, &dfx);
      if (fabs(fx) < tol) break;
      if (fx > 0.0) left = mid;
      else          right = mid;
    }
    lambda = mid;
  }
  for (i = 0; i < n; i++) esum += exp(-lambda * x[i]);
  mu = -log(esum / (double)n) / lambda;
  *ret_lambda = lambda;
  *ret_mu     = mu;
  return eslOK;
}

int esl_gumbel_FitCompleteLoc(double *x, int n, double lambda, double *ret_mu) {
  double xmax, esum = 0.0;
  int i;
  if (n <= 0 || lambda <= 0.0) { *ret_mu = 0.0; return eslEINVAL; }
  xmax = x[0];
  for (i = 1; i < n; i++) if (x[i] < xmax) xmax = x[i]; /* min x gives max -lambda*x */
  for (i = 0; i < n; i++) esum += exp(-lambda * (x[i] - xmax));
  *ret_mu = xmax - log(esum / (double)n) / lambda;
  return eslOK;
}

double esl_exp_surv(double x, double mu, double lambda) {
  if (x < mu) return 1.0;
  return exp(-lambda * (x - mu));
}

double esl_exp_logsurv(double x, double mu, double lambda) {
  if (x < mu) return 0.0;
  return -lambda * (x - mu);
}

/* 5. Single-Linkage Clustering */
int esl_cluster_SingleLinkage(
    const void *base,
    size_t n,
    size_t size,
    int (*linkfunc)(const void *, const void *, const void *, int *),
    const void *param,
    int *workspace,
    int *assignments,
    int *ret_C) {
  int *a = workspace;
  int *b = workspace + n;
  int *c = assignments;
  int na = (int)n, nb = 0, nc = 0;
  int v, w, i, do_link, status;

  for (v = 0; v < (int)n; v++) a[v] = (int)n - v - 1;
  while (na > 0) {
    v = a[--na];
    b[nb++] = v;
    while (nb > 0) {
      v = b[--nb];
      c[v] = nc;
      for (i = na - 1; i >= 0; i--) {
        status = (*linkfunc)((const char *)base + (size_t)v * size,
                             (const char *)base + (size_t)a[i] * size,
                             param, &do_link);
        if (status != eslOK) { *ret_C = 0; return status; }
        if (do_link) {
          w = a[i];
          a[i] = a[--na];
          b[nb++] = w;
        }
      }
    }
    nc++;
  }
  *ret_C = nc;
  return eslOK;
}

/* 6. Error, String, & Vector Utilities */
void esl_fail(char *errbuf, const char *format, ...) {
  if (errbuf != NULL && format != NULL) {
    va_list ap;
    va_start(ap, format);
    vsnprintf(errbuf, eslERRBUFSIZE, format, ap);
    va_end(ap);
  }
}

void p7_Fail(char *format, ...) { (void)format; }
void esl_exception(int errcode, int use_errno, const char *sourcefile, int sourceline, const char *format, ...) {
  (void)errcode;
  (void)use_errno;
  (void)sourcefile;
  (void)sourceline;
  (void)format;
}

int esl_strchop(char *s, int64_t n) {
  int64_t i;
  if (s == NULL) return eslOK;
  if (n < 0) n = (int64_t)strlen(s);
  for (i = n - 1; i >= 0 && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n'); i--) {
    s[i] = '\0';
  }
  return eslOK;
}

int esl_strdup(const char *s, int64_t n, char **ret_dup) {
  int status;
  char * copy = NULL;
  size_t len;
  if (ret_dup == NULL) return eslOK;
  if (s == NULL) { *ret_dup = NULL; return eslOK; }
  len = (n < 0) ? strlen(s) : (size_t)n;
  ESL_ALLOC(copy, len + 1);
  memcpy(copy, s, len);
  copy[len] = '\0';
  *ret_dup = copy;
  return eslOK;
ERROR:
  *ret_dup = NULL;
  return status;
}

void esl_vec_FSet(float *vec, int64_t n, float value) {
  int64_t i;
  for (i = 0; i < n; i++) vec[i] = value;
}

void esl_vec_ISet(int *vec, int64_t n, int value) {
  int64_t i;
  for (i = 0; i < n; i++) vec[i] = value;
}

void esl_vec_FCopy(const float *src, int64_t n, float *dest) {
  if (n > 0) memcpy(dest, src, (size_t)n * sizeof(float));
}

void esl_vec_ICopy(const int *src, int64_t n, int *dest) {
  if (n > 0) memcpy(dest, src, (size_t)n * sizeof(int));
}

float esl_vec_FSum(const float *vec, int64_t n) {
  float sum = 0.0f;
  int64_t i;
  for (i = 0; i < n; i++) sum += vec[i];
  return sum;
}

void esl_vec_FScale(float *vec, int64_t n, float scale) {
  int64_t i;
  for (i = 0; i < n; i++) vec[i] *= scale;
}

void esl_vec_FNorm(float *vec, int64_t n) {
  float sum = esl_vec_FSum(vec, n);
  int64_t i;
  if (sum > 0.0f) {
    float inv = 1.0f / sum;
    for (i = 0; i < n; i++) vec[i] *= inv;
  } else if (n > 0) {
    float u = 1.0f / (float)n;
    for (i = 0; i < n; i++) vec[i] = u;
  }
}

float esl_vec_FMax(const float *vec, int64_t n) {
  float best;
  int64_t i;
  if (n <= 0) return 0.0f;
  best = vec[0];
  for (i = 1; i < n; i++) if (vec[i] > best) best = vec[i];
  return best;
}

int64_t esl_vec_FArgMax(const float *vec, int64_t n) {
  int64_t best = 0, i;
  for (i = 1; i < n; i++) if (vec[i] > vec[best]) best = i;
  return best;
}

int64_t esl_vec_IArgMax(const int *vec, int64_t n) {
  int64_t best = 0, i;
  for (i = 1; i < n; i++) if (vec[i] > vec[best]) best = i;
  return best;
}

void esl_vec_FAddScaled(float *vec1, const float *vec2, float a, int64_t n) {
  int64_t i;
  for (i = 0; i < n; i++) vec1[i] += vec2[i] * a;
}
