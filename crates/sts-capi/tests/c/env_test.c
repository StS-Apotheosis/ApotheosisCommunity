// The env half of the C ABI from C: an episode from a JSON config and from key/value pairs,
// stepped by flat action through its mask, with the input log read incrementally, a copy, the
// observation tables and the refusals. Build and run: crates/sts-capi/tests/c/run.sh.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sts_engine.h"

static char err[1024];

static void die(const char *what) {
  long n = (long)sts_last_error(err, sizeof err);
  fprintf(stderr, "FAIL %s: %.*s\n", what, (int)(n < (long)sizeof err ? n : (long)sizeof err), err);
  exit(1);
}

#define CHECK(c, what) \
  do {                 \
    if (!(c)) die(what); \
  } while (0)

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

// The text a function writes, in a fresh buffer the caller frees (NUL-terminated).
static char *text_of(StsEnv *e, int64_t (*f)(StsEnv *, size_t, char *, size_t), size_t from) {
  int64_t n = f(e, from, NULL, 0);
  CHECK(n >= 0, "text length");
  char *buf = malloc((size_t)n + 1);
  CHECK(f(e, from, buf, (size_t)n) == n, "text");
  buf[n] = 0;
  return buf;
}

static int64_t inputs_since(StsEnv *e, size_t from, char *out, size_t cap) {
  return sts_env_inputs_since(e, from, out, cap);
}

static int64_t engine_actions(StsEnv *e, size_t from, char *out, size_t cap) {
  (void)from;
  return sts_env_engine_actions(e, out, cap);
}

// The first legal action other than END_TURN (0), else END_TURN; -1 with no legal action.
static int pick(StsEnv *e, uint8_t *mask, size_t mask_bytes) {
  CHECK(sts_env_observation(e, "mask", mask, mask_bytes) == (int64_t)mask_bytes, "mask");
  for (size_t a = 1; a < mask_bytes; a++)
    if (mask[a]) return (int)a;
  return mask[0] ? 0 : -1;
}

static size_t lines(const char *s) {
  size_t n = 0;
  for (; *s; s++) n += *s == '\n';
  return n;
}

int main(void) {
  int64_t tn = sts_env_tables_json(NULL, 0);
  char *tables = malloc((size_t)tn + 1);
  sts_env_tables_json(tables, (size_t)tn);
  tables[tn] = 0;
  CHECK(strstr(tables, "\"name\":\"mask\"") != NULL, "the tables list the mask");
  const char *m = strstr(tables, "\"name\":\"mask\"");
  const char *b = strstr(m, "\"bytes\":");
  size_t mask_bytes = (size_t)strtoul(b + 8, NULL, 10);
  CHECK(mask_bytes > 0, "mask bytes");
  uint8_t *mask = malloc(mask_bytes);

  StsEnv *e = sts_env_new("{\"sts\": {\"episode\": \"run\", \"ascension\": 20, \"neow_fraction\": 1}}", 7);
  CHECK(e != NULL, "sts_env_new");
  const char *keys[] = {"sts.episode", "sts.ascension", "sts.neow_fraction"};
  const char *values[] = {"run", "20", "1"};
  StsEnv *kv = sts_env_new_kv(keys, values, 3, 7);
  CHECK(kv != NULL, "sts_env_new_kv");
  uint8_t *mask_kv = malloc(mask_bytes);
  CHECK(sts_env_observation(kv, "mask", mask_kv, mask_bytes) == (int64_t)mask_bytes, "kv mask");
  CHECK(sts_env_observation(e, "mask", mask, mask_bytes) == (int64_t)mask_bytes, "json mask");
  CHECK(memcmp(mask, mask_kv, mask_bytes) == 0, "the key/value config is the JSON config");
  sts_env_free(kv);

  // An illegal action is refused and changes nothing.
  size_t before = (size_t)sts_env_input_count(e);
  int closed = -1;
  for (size_t a = 0; a < mask_bytes; a++)
    if (!mask[a]) {
      closed = (int)a;
      break;
    }
  CHECK(closed >= 0, "a closed action");
  CHECK(sts_env_step(e, closed, false, NULL) == STS_STATUS_ILLEGAL_INPUT, "an illegal action refused");
  CHECK((size_t)sts_env_input_count(e) == before, "a refusal applies no input");

  // Play to the end, reading the new inputs after each step; they add up to the whole log.
  size_t have = 0, read = 0, steps = 0;
  char *first = text_of(e, inputs_since, 0);
  have = lines(first);
  read = strlen(first);
  free(first);
  double t0 = now(), t_step = 0;
  while (sts_env_done(e) == 0) {
    int a = pick(e, mask, mask_bytes);
    CHECK(a >= 0, "a legal action");
    if (steps == 10) {
      StsEnv *c = sts_env_copy(e);
      CHECK(c != NULL, "sts_env_copy");
      CHECK(sts_env_input_count(c) == 0, "a copy's log starts empty");
      CHECK(sts_env_step(c, a, false, NULL) >= 0, "a copy steps");
      CHECK(sts_env_input_count(c) > 0, "the copy's step is in its log");
      sts_env_free(c);
    }
    double s0 = now();
    int r = sts_env_step(e, a, false, NULL);
    t_step += now() - s0;
    CHECK(r == 0 || r == 1, "sts_env_step");
    char *fresh = text_of(e, inputs_since, have);
    have += lines(fresh);
    read += strlen(fresh);
    free(fresh);
    CHECK(have == (size_t)sts_env_input_count(e), "the new inputs add up to the log");
    if (r == 0) {
      char *acts = text_of(e, engine_actions, 0);
      CHECK(lines(acts) > 0, "a decision has engine actions");
      free(acts);
    }
    steps++;
  }
  char *all = text_of(e, inputs_since, 0);
  CHECK(strlen(all) == read, "the whole log is the pieces read");
  free(all);

  char term[64];
  int64_t tl = sts_env_terminal(e, term, sizeof term);
  CHECK(tl > 0 || sts_env_truncated(e) == 1, "an ended episode has a terminal outcome or was cut");
  // After the end: no observation, no copy, no step.
  CHECK(sts_env_observation(e, "mask", mask, mask_bytes) == STS_STATUS_ENGINE, "no observation after the end");
  CHECK(sts_env_copy(e) == NULL, "no copy after the end");
  CHECK(sts_env_step(e, 0, false, NULL) == STS_STATUS_ENGINE, "no step after the end");
  CHECK(sts_env_done(NULL) == STS_STATUS_BAD_ARGUMENT, "a null handle refused");
  CHECK(sts_env_new("{\"bogus\": 1}", 1) == NULL, "a bad config refused");
  sts_env_free(e);
  printf("ok: env run of %zu steps, %zu inputs; %.1f us per step (%.1f us with the reads)\n", steps, have,
         1e6 * t_step / (double)steps, 1e6 * (now() - t0) / (double)steps);
  free(mask);
  free(mask_kv);
  free(tables);
  return 0;
}
