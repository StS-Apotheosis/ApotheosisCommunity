// The C ABI from C: the header compiles as C11, the library's block matches the header's
// layout, and a run played through it keeps every block invariant a consumer relies on.
// Build and run: crates/sts-capi/tests/c/run.sh (after `cargo build --profile opt -p sts-capi`).
// With a file argument (lines `seed <long>` then that run's inputs), it replays those runs
// instead and prints the time per act+fill (per act alone with a second argument `nofill`).
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sts_engine.h"

static_assert(sizeof(int32_t) == 4 && sizeof(uint64_t) == 8, "fixed-width integers");
static_assert(offsetof(StsStateBlock, header) == 0, "the header comes first");
static_assert(sizeof(StsHeader) == 40, "the header is 40 bytes");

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

static int pile_ok(const StsPile *p, uint32_t n_cards) {
  if (p->n > STS_MAX_PILE) return 0;
  for (uint32_t i = 0; i < p->n; i++)
    if (p->ord[i] < -1 || p->ord[i] >= (int32_t)n_cards) return 0;
  for (uint32_t i = p->n; i < STS_MAX_PILE; i++)
    if (p->ord[i] != 0) return 0;
  return 1;
}

static void check_block(const StsStateBlock *b, uint64_t step) {
  CHECK(b->header.magic == STS_BLOCK_MAGIC, "header.magic");
  CHECK(b->header.abi_version == STS_ABI_VERSION, "header.abi_version");
  CHECK(b->header.block_size == sizeof(StsStateBlock), "header.block_size");
  CHECK(b->header.layout_hash == sts_layout_hash(), "header.layout_hash");
  CHECK(b->header.step == step, "header.step");
  CHECK(b->n_cards <= STS_MAX_CARDS && b->n_monsters <= STS_MAX_MONSTERS, "counts");
  CHECK(b->n_legal <= STS_MAX_LEGAL, "n_legal");
  const StsPile *piles[] = {&b->player.master_deck, &b->player.hand,    &b->player.draw,
                            &b->player.discard,     &b->player.exhaust, &b->player.limbo};
  for (size_t i = 0; i < sizeof piles / sizeof *piles; i++) CHECK(pile_ok(piles[i], b->n_cards), "pile ordinals");
  for (uint32_t i = 0; i < b->n_cards; i++) CHECK(b->cards[i].id != 0, "a card without an id");
  for (uint32_t i = 0; i < b->n_legal; i++)
    CHECK(b->legal[i].verb >= STS_VERB_PLAY && b->legal[i].verb <= STS_VERB_AUTO_WIN, "legal verb");
  char name[64];
  CHECK(sts_name(b->header.kind, name, sizeof name) > 0, "header.kind names a decision");
}

// The legal input `i` of the episode's decision as text (the n-th line of sts_episode_legal).
static int legal_line(StsEpisode *ep, uint32_t i, char *out, size_t cap) {
  static char buf[1 << 16];
  int64_t n = sts_episode_legal(ep, buf, sizeof buf);
  CHECK(n >= 0 && n < (int64_t)sizeof buf, "sts_episode_legal");
  char *line = buf, *end = buf + n;
  for (uint32_t k = 0; k < i && line < end; k++) line = memchr(line, '\n', (size_t)(end - line)) + 1;
  char *nl = memchr(line, '\n', (size_t)(end - line));
  if (!nl || (size_t)(nl - line) >= cap) return 0;
  memcpy(out, line, (size_t)(nl - line));
  out[nl - line] = 0;
  return 1;
}

static StsStateBlock *new_block(void) {
  StsStateBlock *b = aligned_alloc(8, (sts_block_size() + 7) / 8 * 8);
  CHECK(b != NULL, "aligned_alloc");
  return b;
}

static int self_test(void) {
  CHECK(sts_block_size() == sizeof(StsStateBlock), "the library's block size is the header's");
  int64_t n = sts_layout_json(NULL, 0);
  CHECK(n > 0, "sts_layout_json");
  StsStateBlock *b = new_block();
  StsEpisode *ep = sts_episode_new(7, 20, NULL, "none", true, NULL);
  CHECK(ep != NULL, "sts_episode_new");
  CHECK(sts_episode_fill(ep, (uint8_t *)b, sts_block_size()) == (int64_t)sts_block_size(), "fill");
  check_block(b, 0);
  uint64_t hash = 0, again = 1;
  CHECK(sts_episode_hash(ep, &hash) == STS_STATUS_OK, "sts_episode_hash");
  const char *bad = "play 99 t9";
  CHECK(sts_episode_act(ep, (const uint8_t *)bad, strlen(bad), NULL, 0) == STS_STATUS_ILLEGAL_INPUT,
        "an illegal input is refused");
  CHECK(sts_episode_hash(ep, &again) == STS_STATUS_OK && again == hash, "a refused input changes nothing");
  CHECK(sts_episode_fill(ep, (uint8_t *)b, sts_block_size() - 1) == STS_STATUS_BUFFER, "a short buffer");
  uint64_t step = 0, rng = 88172645463325252ull;
  char input[128];
  while (b->n_legal > 0 && step < 3000) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    uint32_t pick = (uint32_t)(rng % b->n_legal);
    if (b->n_legal > 1 && b->legal[pick].verb == STS_VERB_END) pick = (pick + 1) % b->n_legal;
    CHECK(legal_line(ep, pick, input, sizeof input), "legal line");
    int64_t w = sts_episode_act(ep, (const uint8_t *)input, strlen(input), (uint8_t *)b, sts_block_size());
    CHECK(w == (int64_t)sts_block_size(), input);
    check_block(b, ++step);
  }
  char kind[64];
  int64_t k = sts_name(b->header.kind, kind, sizeof kind);
  printf("ok: %llu steps, last decision %.*s, floor %d, %u names\n", (unsigned long long)step, (int)k, kind,
         b->run.floor, sts_name_count());
  sts_episode_free(ep);
  free(b);
  return 0;
}

static int replay(const char *path, int fill) {
  FILE *f = fopen(path, "r");
  if (!f) {
    perror(path);
    return 2;
  }
  StsStateBlock *b = new_block();
  StsEpisode *ep = NULL;
  char line[256];
  long steps = 0, runs = 0;
  double t = 0;
  while (fgets(line, sizeof line, f)) {
    line[strcspn(line, "\n")] = 0;
    if (strncmp(line, "seed ", 5) == 0) {
      sts_episode_free(ep);
      ep = sts_episode_new(atoll(line + 5), 20, NULL, "none", true, NULL);
      CHECK(ep != NULL, "sts_episode_new");
      runs++;
      continue;
    }
    double t0 = now();
    int64_t n = sts_episode_act(ep, (const uint8_t *)line, strlen(line), fill ? (uint8_t *)b : NULL,
                                fill ? sts_block_size() : 0);
    t += now() - t0;
    CHECK(n == (fill ? (int64_t)sts_block_size() : 0), line);
    if (fill) check_block(b, (uint64_t)sts_episode_step(ep));
    steps++;
  }
  printf("%ld runs, %ld steps: %s %.1f us/step (block %zu bytes)\n", runs, steps, fill ? "act+fill" : "act",
         t / (double)steps * 1e6, sts_block_size());
  sts_episode_free(ep);
  free(b);
  fclose(f);
  return 0;
}

// Usage: block_test [runs.txt [nofill]]
int main(int argc, char **argv) {
  if (argc > 1) return replay(argv[1], !(argc > 2 && strcmp(argv[2], "nofill") == 0));
  return self_test();
}
