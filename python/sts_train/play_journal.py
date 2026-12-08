"""The play journal: `eval.play_decisions`' play written down as it goes, so a run that stops (a CUDA error, a kill, a
host) loses the step in flight and nothing else, and the same command run again continues it (`critic_rows`'
``--journal``, ``--journal-sync`` and ``--resume``; numpy alone)::

    python -m sts_train.critic_rows ... --out D              # the journal is on by default: D.journal, D.episodes.ndjson
    python -m sts_train.play_journal D [D2 ...]              # while it runs or after a stop: the games finished so far
    python -m sts_train.critic_rows ... --out D              # after a stop: the same command line (--resume auto, the default)

**Why a journal of steps.** The engine is deterministic for a seed and an action sequence (CLAUDE.md "Fidelity"), and
`play_decisions` is a loop whose only input the engine does not determine is what ``act`` returns: the actions and the
numbers recorded with them. So the journal is a write-ahead log of ``act``'s returns, one record per play step for all
the envs, and a resume is the same loop run again with the recorded returns in ``act``'s place: the envs are stepped
through the recorded actions (cheap: microseconds an env step, no network pass, no search), which rebuilds, by the code
that built it the first time, everything the play holds: the envs and their seed queues (the finished games, the games in
flight at their last recorded decision, the unread games of the envs whose seeds are all read), the rewarders, the open
episodes' rows, the finished episodes and their rows. The play then goes on with as many envs as before, the search
included. Nothing of a finished game is played again by the network or the search, and no game is special-cased.

**The files**, beside ``--out OUT`` (a trailing slash dropped):

- ``OUT.journal``: binary, append-only, one framed record after another (`HEAD`: the magic, the header's and the
  payload's lengths, a CRC-32 of both; a JSON header; the arrays' bytes). The first is ``begin`` (the journal's version,
  the run's identity, its command line, the engine's source); then one ``step`` per play step, written **right after
  ``act`` returns and before the env steps** (one ``write`` to the OS, no buffer in the process): the actions ``a``
  ``[n]``, each env's row digest ``h`` (`row_digest`: its scalars row, its legal mask and the engine's hash of each of
  its observation tables: what the replay checks), every
  value ``act`` returned (``v:<name>``, in its own dtype), the arrays of ``act.journal()`` (``x:<name>``: the search's
  numbers of the call) and its other entries (the header's ``state``: what a resume sets once, after the last recorded
  step: the random streams, the search's statistics), and the play's seconds so far; and a ``resume`` record where a
  resumed play went live (the step, the time, the games in flight and their decisions so far, the part's host and
  engine source).
- ``OUT.episodes.ndjson``: readable, eval.py's checkpoint file (`eval.EvalCheckpoint`, its module docs "Checkpoints"): a
  header line, then a line per finished game as it finishes (``kind`` ``episode``, ``mode``, ``time``, ``seconds``, the
  game's ``seed``, ``n`` decisions, ``win``, ``heart_killed``, ``act``, ``floor``, ``outcome``, ``terminated``,
  ``truncated``, ``engine_error``, the play ``step`` and ``env`` it ended at, and ``resumed``: the game's decision index
  at each resume it was in flight at). A derived view: the journal alone decides a resume, which rewrites this file from
  its complete lines (those of steps the journal holds) and adds the lines it lacks (``recovered``).

Both are removed once the run's output is in place (`PlayJournal.finish`): a finished run leaves what it left before.

**Safety.** A record reaches the OS in one write as its step's decisions are made, so a killed process (SIGKILL, a CUDA
abort, the OOM killer) loses the step it was computing and no other; every ``sync_seconds`` (``--journal-sync``, 10 by
default; 0: at every step) and at the play's end the files are fsynced (each only when it was written to since), so a
machine that dies loses at most that many seconds of play more. The cadence is in seconds because an fsync has a price
in time (1.2 to 9 ms on xxxxxx's disk, 2026-11-13) and a step has none in particular: a greedy step is tens of
milliseconds (an fsync every 8 steps cost 3% of such a play), a search step seconds. A record cut short
(the kill landed inside the write, or the machine died before the sync) fails its length or its CRC: a resume drops the
file's tail from the first such record (and says how many bytes), which by the append-only order is the last record or
the unsynced ones. One process at a time holds a journal: the file is created exclusively (``O_EXCL``: of two runs
started on one output at once one makes it) and locked while it is open (``flock``), so the other run, and any later
one while the first lives, gets a plain refusal; its begin record is written and synced under that lock (a stop before
it is whole leaves a file without a record, which the next run treats as no journal). A record or a line that cannot be
built or written, and a sync that fails, while the play runs (a full disk; any error at all) stops the journal, never
the play: a warning on stderr, nothing written after it (the file stays a whole prefix a resume continues from), the
play goes on unprotected. At the end the output itself is synced (`sync_tree`: its files, its directory, the directory
that holds it) before the journal is removed (`critic_rows`), so no machine failure finds neither.

**A resume** (`PlayJournal` with ``resume`` True or ``"auto"``, `critic_rows`' default; `play_decisions`' docs): a journal
that recorded a step is continued, one that recorded none is replaced (it holds no work). Refused when the recorded
identity differs from this run's (`eval.identity_differs`, eval.py's rule and message: the checkpoint by its sha256, the
env config, the mode, the seed set, its size and shard, the env count, the device, the search's settings and its W
network's file by its sha256, the compile and kernel settings, the engine's schema hash); then every recorded step is
replayed and **each row checked** against its record's digest (`JournalError` at the first env whose scalars, legal mask
or observation tables' hashes differ: the engine did not reproduce the play); the act's
``replay(ring, slot, record, last)`` hook runs per step (its own trackers observe the row; the last step's record
carries the state to set); then a ``resume`` record marks the point and the play is live. A second stop resumes the same
way (the journal holds the earlier points).

**What is the same after a resume.** The engine state, the rows of every decision made before the stop and the finished
games are the recorded run's, exactly. What is played after the resume point is the uninterrupted run's exactly where
``act`` is a deterministic function of the rows and of the state its journal record restores (`critic_rows`: its module
docs "The journal and the resume").
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows has no fcntl; the bridge never writes a play journal
    fcntl = None
import functools
import itertools
import json
import os
import socket
import struct
import sys
import time
import zlib

import numpy as np

from . import eval as evaluation

# The journal's version: 2 since the row digest reads the env's ``hashes`` table too (a journal of version 1, this
# branch's first days, is refused by its version, not misread as a play the engine did not reproduce).
VERSION = 2
MAGIC = b"SPJ1"
# A record's frame: the magic, the header's bytes, the payload's bytes, the CRC-32 of the header then the payload.
HEAD = struct.Struct("<4sIQI")
JOURNAL_SUFFIX = ".journal"
# The seconds between fsyncs by default (`critic_rows --journal-sync`; module docs "Safety").
DEFAULT_SYNC = 10.0


class JournalError(RuntimeError):
    """A journal that cannot be replayed: not a journal's sequence of records, or a play the engine did not reproduce."""


def journal_paths(out: str) -> tuple[str, str]:
    """The journal's files of ``--out OUT``: ``OUT.journal`` and ``OUT.episodes.ndjson`` (`eval.checkpoint_paths`')."""
    base = out.rstrip("/")
    return base + JOURNAL_SUFFIX, evaluation.checkpoint_paths(base)[0]


@functools.lru_cache(maxsize=8)
def _weights(k: int) -> np.ndarray:
    """``k`` odd 64-bit words (a splitmix64 sequence: the same on every machine and numpy)."""
    m, x, out = (1 << 64) - 1, 0x504C41594A524E4C, np.empty(k, dtype=np.uint64)
    for i in range(k):
        x = (x + 0x9E3779B97F4A7C15) & m
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
        out[i] = (z ^ (z >> 31)) | 1
    return out


def row_digest(ring: dict, slot: int) -> np.ndarray:
    """One 64-bit word per env of ring slot ``slot``'s decision, what a resume checks each replayed row against: its
    ``scalars`` row (every public scalar: the act, the floor, the kind, the turn, HP, gold, energy, ...), its legal
    ``mask`` and, where the env writes it (schema 1.23), its ``hashes`` table, the engine's own 64-bit hash of each
    public observation table of the row (the cards and their piles, the monsters and their powers, the potions, the
    relics, the options, the map, ...), so a difference confined to an entity table moves the word too. A weighted sum
    mod 2^64 (integer arithmetic: the same word wherever it is computed) over about 150 numbers a row."""
    sc = ring["scalars"][slot]
    n = sc.shape[0]
    bits = np.packbits(ring["mask"][slot].reshape(n, -1) != 0, axis=1)
    if bits.shape[1] % 8:
        bits = np.pad(bits, ((0, 0), (0, -bits.shape[1] % 8)))
    parts = [sc.reshape(n, -1).astype(np.int64).view(np.uint64), np.ascontiguousarray(bits).view("<u8")]
    if ring.get("hashes") is not None:
        parts.append(np.ascontiguousarray(ring["hashes"][slot]).reshape(n, -1).astype(np.int64).view(np.uint64))
    cols = np.concatenate(parts, axis=1)
    return (cols * _weights(cols.shape[1])).sum(1, dtype=np.uint64)


def pack(header: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """One framed record: ``header`` (JSON; its ``arrays`` set to the arrays' names, dtypes and shapes, in order) and the
    arrays' bytes after it."""
    spec, bufs = [], []
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype.hasobject:
            raise TypeError(f"the journal holds plain arrays: {name} is of dtype {arr.dtype}")
        spec.append([name, arr.dtype.str, list(arr.shape)])
        bufs.append(arr.tobytes())
    # (a numpy scalar among the header's values, a statistic's sum, is written as its Python value: never a refusal mid-play)
    h = json.dumps({**header, "arrays": spec}, separators=(",", ":"), default=lambda o: o.item() if isinstance(o, np.generic) else str(o)).encode()
    payload = b"".join(bufs)
    return HEAD.pack(MAGIC, len(h), len(payload), zlib.crc32(payload, zlib.crc32(h))) + h + payload


def unpack(header: dict, payload: bytes) -> dict[str, np.ndarray]:
    """A record's arrays by name (read-only views of ``payload``)."""
    out, at = {}, 0
    for name, dtype, shape in header["arrays"]:
        dt = np.dtype(dtype)
        count = int(np.prod(shape, dtype=np.int64))
        out[name] = np.frombuffer(payload, dtype=dt, count=count, offset=at).reshape(shape) if count else np.zeros(shape, dtype=dt)
        at += count * dt.itemsize
    return out


def records(path: str):
    """The journal file's whole records in order, ``(offset, header bytes, payload bytes, header)`` each: the run stops
    at the first record that is cut short, fails its CRC or does not parse (module docs "Safety": the tail a stop left).
    A generator: a caller that wants the first few reads no further."""
    size = os.path.getsize(path)
    off = 0
    with open(path, "rb") as f:
        while True:
            head = f.read(HEAD.size)
            if len(head) < HEAD.size:
                return
            magic, hlen, plen, crc = HEAD.unpack(head)
            if magic != MAGIC or off + HEAD.size + hlen + plen > size:
                return
            h = f.read(hlen)
            c, left = zlib.crc32(h), plen
            while left:
                chunk = f.read(min(left, 1 << 22))
                if not chunk:
                    break
                c, left = zlib.crc32(chunk, c), left - len(chunk)
            if left or c != crc:
                return
            try:
                header = json.loads(h)
            except ValueError:
                return
            yield off, hlen, plen, header
            off += HEAD.size + hlen + plen


def scan(path: str) -> tuple[list[tuple[int, int, int, dict]], int, int]:
    """`records` of the whole file, the offset their run ends at and the file's size (the bytes between the two are the
    tail a stop left)."""
    recs = list(records(path))
    return recs, (recs[-1][0] + HEAD.size + recs[-1][1] + recs[-1][2]) if recs else 0, os.path.getsize(path)


def holds_steps(path: str) -> bool:
    """Whether the journal at ``path`` recorded a step (its second record: a begin record is followed by step 0): a
    journal without one holds no play, and a fresh run replaces it."""
    return any(r[3].get("k") == "step" for r in itertools.islice(records(path), 2))


def read_lines(path: str) -> list[dict]:
    """The episode file's complete lines as records (a missing file: none; a line that is not JSON, the one a stop cut
    short, ends the read)."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f.read().split("\n"):
                if ln.strip():
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        break
    except OSError:
        pass
    return out


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def sync_dir(path: str) -> None:
    """The directory that holds ``path`` forced to the disk (its entries: a file made or renamed in it)."""
    try:
        d = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(d)
    except OSError:
        pass
    finally:
        os.close(d)


def sync_tree(path: str) -> None:
    """A finished output forced to the disk before the journal that could rebuild it is removed: ``path`` itself when it
    is a file, else every file under it and every directory (their entries); the caller syncs the directory that holds
    ``path`` after renaming it into place (`sync_dir`). The writers of the output do not sync: without this a machine
    that dies in the kernel's writeback window after a run ends could keep the output's names and lose its bytes, with
    no journal left."""
    if not os.path.isdir(path):
        with open(path, "rb") as f:
            os.fsync(f.fileno())
        return
    for root, _, files in os.walk(path):
        for name in files:
            with open(os.path.join(root, name), "rb") as f:
                os.fsync(f.fileno())
        d = os.open(root, os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)


def _identity_refusal(begin: dict, identity: dict) -> str | None:
    """Why the journal whose begin record is ``begin`` is not ``identity``'s run's (None: it is): another version, or the
    differing settings by name (`eval.identity_differs`, the recorded identity read as `eval.eval_identity` reads this
    run's: `eval.read_resume`'s rule)."""
    if begin.get("k") != "begin":
        return "it does not start with a play journal's begin record"
    if begin.get("v") != VERSION:
        return f"it is a journal of version {begin.get('v')}, this code reads {VERSION}"
    old_id = dict(begin.get("identity") or {})
    if "compile" in old_id:
        old_id["compile"] = evaluation.compile_identity(old_id["compile"])
    if isinstance(old_id.get("search"), dict):
        old_id["search"] = evaluation.search_identity(old_id["search"])
    said = evaluation.identity_differs(old_id, identity)
    # (eval.py's sentence ends on its own flag; here a fresh start means removing the journal's files)
    return None if said is None else said.replace(", or start afresh without --resume", ", or remove the journal's files to start afresh")


def stale(out: str, identity: dict) -> str | None:
    """The journal files found beside a finished output (a stop between the output's rename and their removal): None when
    the journal is this run's (``identity``) and no process holds it, so the caller may `remove` them; else why not (a
    live run still finishing holds it; another run's journal is named by its differing settings)."""
    path = journal_paths(out)[0]
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return f"{path} is held by another process (the run it records is still alive?)"
        except OSError:
            pass
        first = list(itertools.islice(records(path), 1))
        return _identity_refusal(first[0][3], json.loads(json.dumps(identity, default=str))) if first else None
    finally:
        os.close(fd)


def remove(out: str) -> None:
    """The journal's files of ``out`` removed (the output is in place: `PlayJournal.finish`, and `stale`'s caller)."""
    for p in journal_paths(out):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


class PlayJournal:
    """The journal of one `eval.play_decisions` play (module docs): ``out`` the run's output path (the files are
    `journal_paths`'), ``identity`` what decides its games (`eval.eval_identity` plus the caller's own keys), ``info``
    the begin record's and the header line's other fields (the command line, the paths, the engine's source),
    ``sync_seconds`` the seconds between fsyncs (0: every step), ``mode`` the episode lines' mode, ``who`` the program
    named in a refusal.

    ``resume`` says what an existing journal that recorded a step means. False (``--resume 0``): refused (SystemExit: a
    stopped run's work is never overwritten in silence). True (``--resume 1``) or ``"auto"`` (the default of
    `critic_rows`): continued: it is read (its tail after the last whole record dropped), refused when its identity
    differs (the differing settings named), and ``resume_steps`` is its recorded steps, which `play_decisions` replays
    (`replay`) before it goes live (`live`). Without a journal, or with one that recorded no step (a run that stopped
    before its first: it holds no work and is replaced, whatever it was), every value begins a new one (True says so on
    stderr). The file is opened or created under an exclusive lock that the object holds until `close`: of two runs
    started on one output at once exactly one goes on, the other gets the refusal a later start would get.

    ``points`` are the resume points so far (each ``{"step", "time", "seconds", "games": {seed: decisions so far}}``),
    ``parts`` each part's host and engine source (the run's first, then one per resume point), ``resumed`` each game's
    decision indices at the points it was in flight at, ``seconds()`` the play's seconds with the earlier parts'."""

    def __init__(self, out: str, identity: dict, info: dict | None = None, sync_seconds: float = DEFAULT_SYNC,
                 resume: bool | str = False, mode: str = "", who: str = "critic_rows"):
        self.path, self.episodes_path = journal_paths(out)
        self.sync_seconds, self.mode, self.who = max(0.0, float(sync_seconds)), mode, who
        self.identity = json.loads(json.dumps(identity, default=str))
        self.resume_steps, self.points, self.resumed = 0, [], {}
        self.prior_seconds, self.t0 = 0.0, time.time()
        self._index: list[tuple[int, int, int, dict]] = []  # the recorded steps' records (a resume replays them)
        self._have, self._closed, self._dead, self._replayed = set(), False, False, 0
        # What the next sync has to force: the journal's records and the episode file's lines written since the last one.
        self._unsynced, self._lines_unsynced, self._synced_at = False, False, time.monotonic()
        self.info = dict(info or {})
        here = self._here = {"host": socket.gethostname(), "source": self.info.get("source")}
        self.parts = [here]
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        begin, self.fd = None, -1
        for _ in range(16):
            try:
                self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND)
            except FileNotFoundError:
                # No journal: made exclusively, so of two runs that find none one makes it and the other finds it there.
                try:
                    self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
                except FileExistsError:
                    continue
                self._lock()
                if resume is True:
                    print(f"{who}: --resume: no {self.path}: a fresh start", file=sys.stderr, flush=True)
                break
            self._lock()  # (held from here: no other process writes it, and none is replaced while it lives)
            try:
                if holds_steps(self.path):
                    if not resume:
                        raise SystemExit(
                            f"{who}: error: {self.path} is the journal of a run that did not finish (its games so far: python "
                            f"-m sts_train.play_journal {out.rstrip('/')}): without --resume 0 the run continues it; to start "
                            f"afresh remove it and {self.episodes_path}")
                    begin = self._read(self.path)
            except BaseException:
                os.close(self.fd)
                raise
            break
        else:
            raise SystemExit(f"{who}: error: {self.path} keeps appearing and vanishing (other runs starting on this output?)")
        run = (begin or {}).get("run") or os.urandom(8).hex()
        old_lines = read_lines(self.episodes_path) if begin is not None else None
        begin_rec = {"k": "begin", "v": VERSION, "run": run, "time": round(time.time(), 3), "started": evaluation._utc_now(),
                     "identity": self.identity, "sync_seconds": self.sync_seconds, **here, **self.info}
        if begin is None:
            # A new journal, or one that recorded no step, begun again in place under the lock: its begin record, synced. (A
            # stop inside these lines leaves a file without a whole record: no journal, as far as the next run can tell.)
            try:
                os.ftruncate(self.fd, 0)
                _write_all(self.fd, pack(begin_rec, {}))
                os.fsync(self.fd)
            except BaseException:
                os.close(self.fd)
                raise
            sync_dir(self.path)
        self._rf = open(self.path, "rb") if self.resume_steps else None
        # The episode file (eval.py's checkpoint file): a resume keeps the lines of the steps the journal holds.
        header = {"kind": "header", "v": evaluation.CHECKPOINT_V, **{k: v for k, v in begin_rec.items() if k not in ("k", "v")},
                  "journal": {"v": VERSION, "file": os.path.basename(self.path)}}
        kept = None
        if old_lines is not None:
            lines = []
            for rec in old_lines:
                if rec.get("kind") == "episode":
                    if int(rec.get("step", -1)) >= self.resume_steps or int(rec["seed"]) in self._have:
                        continue  # (a line past the journal's last whole step: its game is played again)
                    self._have.add(int(rec["seed"]))
                lines.append(json.dumps(rec))
            header["resume"] = {"from": self.path, "step": self.resume_steps, "points": len(self.points) + 1}
            kept = evaluation.Resume(path=self.episodes_path, headers=[], lines=lines, modes={})
        self.ck = evaluation.EvalCheckpoint(out.rstrip("/"), header, 0, kept)
        self.ck.sync()

    def _lock(self) -> None:
        """The exclusive lock on the journal's open file (one process at a time writes a journal: a second run of the same
        output is refused while the first lives)."""
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self.fd)
            raise SystemExit(f"{self.who}: error: {self.path} is held by another process (the run it records is still alive?)") from None
        except OSError:  # (a filesystem without locks: the journal works without the guard)
            pass

    # -- reading a recorded play (a resume) ----------------------------------------------------------------------------
    def _read(self, path: str) -> dict:
        """The journal at ``path`` (one that recorded a step) for a resume: its begin record, having checked the version
        and the identity, indexed the steps, read the resume points and the parts' hosts and sources, and dropped the
        tail after the last whole record."""
        recs, end, size = scan(path)
        begin = recs[0][3]
        said = _identity_refusal(begin, self.identity)
        if said is not None:
            raise SystemExit(f"{self.who}: error: --resume: {path}: {said}")
        self.parts = [{"host": begin.get("host"), "source": begin.get("source")}]
        # Outside the identity, noted (eval.py's resume likewise): another engine source (the replay checks every row
        # against the record, so an engine that plays these games otherwise is caught there) and another checkpoint path.
        old_src, src = begin.get("source") or {}, self.info.get("source") or {}
        if old_src and src and (old_src.get("commit"), old_src.get("dirty")) != (src.get("commit"), src.get("dirty")):
            print(f"{self.who}: --resume: the recorded part ran engine {evaluation.source.describe(old_src)}, this one "
                  f"{evaluation.source.describe(src)} (every replayed row is checked against the record)", file=sys.stderr, flush=True)
        old_ck, ck = ((x.get("paths") or {}).get("checkpoint") for x in (begin, self.info))
        if old_ck and ck and old_ck != ck:
            print(f"{self.who}: --resume: the checkpoint is {ck} here, {old_ck} in the recorded run (the same file by its sha256)",
                  file=sys.stderr, flush=True)
        for rec in recs[1:]:
            h = rec[3]
            if h.get("k") == "step":
                if h.get("step") != len(self._index):
                    raise SystemExit(f"{self.who}: error: --resume: {path}: step {h.get('step')} follows step {len(self._index) - 1}: "
                                     "not one play's journal")
                self._index.append(rec)
            elif h.get("k") == "resume":
                self._point({k: h[k] for k in ("step", "time", "seconds", "games")})
                self.parts.append({"host": h.get("host"), "source": h.get("source")})
            else:
                raise SystemExit(f"{self.who}: error: --resume: {path}: a record of kind {h.get('k')!r}")
        if end < size:  # the tail a stop left (module docs "Safety")
            print(f"{self.who}: --resume: {path}: its last {size - end} bytes are no whole record (the stop cut them): dropped",
                  file=sys.stderr, flush=True)
            os.ftruncate(self.fd, end)
            os.fsync(self.fd)
        self.resume_steps = len(self._index)
        if self._index:
            self.prior_seconds = float(self._index[-1][3].get("seconds") or 0.0)
        return begin

    def _point(self, point: dict) -> None:
        self.points.append(point)
        for seed, t in point["games"].items():
            self.resumed.setdefault(int(seed), []).append(int(t))

    def _load(self, step: int) -> tuple[dict, dict[str, np.ndarray]]:
        off, hlen, plen, header = self._index[step]
        self._rf.seek(off + HEAD.size + hlen)
        return header, unpack(header, self._rf.read(plen))

    def replay(self, step: int, ring: dict, slot: int, act) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Recorded step ``step`` for `play_decisions`: its actions and values, after checking ring slot ``slot``'s rows
        against the record's digest (`JournalError`: the engine did not reproduce the play) and handing ``act.replay``
        (when ``act`` has one) the step's record: the arrays of ``act.journal()`` and its other entries, and whether
        this is the last recorded step (the act then sets the state it journaled)."""
        header, arrays = self._load(step)
        h = row_digest(ring, slot)
        if h.shape != arrays["h"].shape or not np.array_equal(h, arrays["h"]):
            bad = np.flatnonzero(h != arrays["h"]) if h.shape == arrays["h"].shape else []
            where = f"env {int(bad[0])} ({len(bad)} of {len(h)} envs differ)" if len(bad) else f"{len(h)} envs here, {len(arrays['h'])} recorded"
            raise JournalError(f"{self.path}: the replay differs from the record at step {step}, {where}: the engine did not "
                               "reproduce the recorded play (another engine or env config than the recorded run's?)")
        hook = getattr(act, "replay", None)
        if hook is not None:
            rec = dict(header.get("state") or {})
            rec.update({k[2:]: v for k, v in arrays.items() if k.startswith("x:")})
            hook(ring, slot, rec, step == self.resume_steps - 1)
        return arrays["a"].copy(), {k: arrays["v:" + k] for k in header["values"]}

    def live(self, step: int, games: dict[int, int], act=None) -> None:
        """The recorded steps are replayed and the play goes on at ``step`` (`play_decisions`: before its first live
        decision, or at its end when the record held the whole play): a ``resume`` record with ``games`` (the wanted
        games in flight: seed -> decisions so far). Nothing on a play that began here."""
        if step != self.resume_steps:
            raise JournalError(f"{self.path}: the play ended after {step} steps and the journal holds {self.resume_steps}: "
                               "not this play's journal")
        if not self.resume_steps:
            return
        self._rf.close()
        self._rf, self._index = None, []
        point = {"step": int(step), "time": evaluation._utc_now(), "seconds": round(self.prior_seconds, 3),
                 "games": {str(int(s)): int(t) for s, t in games.items()}}
        self._point(point)
        self.parts.append(self._here)
        self.t0 = time.time()

        def write() -> None:
            _write_all(self.fd, pack({"k": "resume", **point, **self._here, **self.info}, {}))

        self._safely("its resume record", write)
        self._unsynced = True
        self.sync()
        # (the games the replay itself finished: the episode file's lines are a view and may hold others)
        print(f"{self.who}: --resume: {self.path}: {step} steps replayed ({self._replayed} games finished, {len(games)} in "
              f"flight, {self.prior_seconds:.0f} s of play recorded): the play goes on", file=sys.stderr, flush=True)

    # -- recording --------------------------------------------------------------------------------------------------------
    def seconds(self) -> float:
        """The play's seconds, the earlier parts' included."""
        return self.prior_seconds + (time.time() - self.t0)

    def _safely(self, what: str, write) -> None:
        """``write`` (a record or a line built and written, or the files' sync) unless an earlier one failed. A failure
        of any kind (a full disk, a lost mount; a value the record cannot hold, an error in the act's own record) stops
        the journal and never the play: said once on stderr, nothing is written after it (the journal stays a whole
        prefix of the play, which a resume continues from), and the play goes on without its protection."""
        if self._dead:
            return
        try:
            write()
        except Exception as e:  # (never the play's exception: KeyboardInterrupt and SystemExit pass, they stop the play anyway)
            self._dead = True
            print(f"{self.who}: warning: {self.path}: {what} failed ({type(e).__name__}: {e}): THE JOURNAL STOPS HERE and the "
                  "play goes on without it (a stop from here on resumes from the journal's last whole record)", file=sys.stderr,
                  flush=True)

    def record(self, step: int, actions, values: dict, ring: dict, slot: int, act=None) -> None:
        """Live step ``step``, right after ``act`` returned ``actions`` and ``values`` for ring slot ``slot``: one
        record, built and written at once (module docs "The files"), the files fsynced every ``sync_seconds``."""

        def write() -> None:
            arrays = {"a": np.ascontiguousarray(actions, dtype=np.int32), "h": row_digest(ring, slot)}
            names = [k for k, v in values.items() if v is not None]
            for k in names:
                arrays["v:" + k] = np.asarray(values[k])
            state = {}
            hook = getattr(act, "journal", None)
            if hook is not None:
                for k, v in hook().items():
                    if isinstance(v, np.ndarray):
                        arrays["x:" + k] = v
                    else:
                        state[k] = v
            _write_all(self.fd, pack({"k": "step", "step": int(step), "values": names, "seconds": round(self.seconds(), 3),
                                      "state": state}, arrays))

        self._safely(f"step {step}'s record", write)
        self._unsynced = True
        if time.monotonic() - self._synced_at >= self.sync_seconds:
            self.sync()

    def game(self, ep: dict, step: int, env: int) -> None:
        """A finished game's line in the episode file (``ep`` `play_decisions`' episode entry; ``step`` and ``env`` where
        it ended); a replayed step's game only where the file lacks its line (``recovered``)."""
        seed = int(ep["seed"])
        self._replayed += step < self.resume_steps
        if seed in self._have:
            return
        self._have.add(seed)

        def write() -> None:
            line = {"kind": "episode", "mode": self.mode, "time": round(time.time(), 3), "seconds": round(self.seconds(), 3),
                    **{k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v)) for k, v in ep.items() if k != "start"},
                    "step": int(step), "env": int(env)}
            if seed in self.resumed:
                line["resumed"] = self.resumed[seed]
            if step < self.resume_steps:
                line["recovered"] = True
            self.ck.write(line)

        self._safely("a game's line", write)
        self._lines_unsynced = True

    def sync(self) -> None:
        """What was written since the last sync forced to the disk (each file only when it was written to)."""
        if self._unsynced:
            self._safely("a sync", lambda: os.fsync(self.fd))
        if self._lines_unsynced:
            self._safely("a sync", self.ck.sync)
        self._unsynced, self._lines_unsynced, self._synced_at = False, False, time.monotonic()

    def summary(self) -> dict | None:
        """A resumed play's record for the run's output (None for a play that never resumed): the parts, each resume
        point with the games in flight at it and their decisions so far, and each part's host and engine source (the
        run's first part, then the part that went live at each point)."""
        if not self.points:
            return None
        return {"parts": len(self.points) + 1, "points": self.points, "hosts": [p.get("host") for p in self.parts],
                "sources": [p.get("source") for p in self.parts]}

    def close(self) -> None:
        """The files closed and kept (a run that stops: `finish` removes them)."""
        if not self._closed:
            self._closed = True
            if self._rf is not None:
                self._rf.close()
            os.close(self.fd)
            self.ck.close()

    def finish(self) -> None:
        """The run's output is in place: the journal's files removed."""
        self.close()
        for p in (self.path, self.episodes_path):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass


def progress(out: str) -> dict:
    """What a run's journal files say of it so far (``out`` its ``--out``): the steps recorded, the games finished and
    their Heart and win counts, the resume points; ``exists`` False without the files (a run that finished, or never
    began)."""
    path, episodes = journal_paths(out)
    res: dict = {"out": out.rstrip("/"), "exists": os.path.exists(path)}
    lines = read_lines(episodes)
    eps = {int(r["seed"]): r for r in lines if r.get("kind") == "episode"}
    if res["exists"]:
        recs, end, size = scan(path)
        res.update(steps=sum(1 for r in recs if r[3].get("k") == "step"), resumes=sum(1 for r in recs if r[3].get("k") == "resume"),
                   bytes=size, torn_bytes=size - end)
        if recs and recs[-1][3].get("seconds") is not None:
            res["seconds"] = recs[-1][3]["seconds"]
    if lines or res["exists"]:
        res.update(games=len(eps), heart_killed=sum(bool(r.get("heart_killed")) for r in eps.values()),
                   wins=sum(bool(r.get("win")) for r in eps.values()), complete=sum(bool(r.get("terminated")) for r in eps.values()),
                   resumed_games=sum(1 for r in eps.values() if r.get("resumed")))
        if eps:
            res["heart_rate"] = res["heart_killed"] / len(eps)
            res["last_game_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max(r["time"] for r in eps.values())))
    return res


def main(argv: list[str] | None = None) -> list[dict]:
    """``python -m sts_train.play_journal OUT [OUT ...]``: one JSON line per output (`progress`) and, for several, their
    total."""
    outs = list(sys.argv[1:] if argv is None else argv)
    if not outs or outs[0] in ("-h", "--help"):
        print(main.__doc__)
        return []
    res = [progress(o) for o in outs]
    for r in res:
        print(json.dumps(r), flush=True)
    if len(res) > 1:
        tot = {k: sum(int(r.get(k) or 0) for r in res) for k in ("games", "heart_killed", "wins", "complete", "steps")}
        tot["heart_rate"] = tot["heart_killed"] / tot["games"] if tot["games"] else None
        print(json.dumps({"total": tot}), flush=True)
    return res


if __name__ == "__main__":
    main()
