"""A host model of how the CoreS3 reads experts off the SD card, for scoring a design
without flashing it.

It copies firmware/esp32_tinymoe/src/main.cpp: one reader on the second core, a pool of
PSRAM expert buffers shared by every layer (the least recently used one not in use goes),
needed reads before guesses, a guess being read dropped at the next 64 KB chunk as soon as a
needed read is waiting, queued guesses for this layer or earlier dropped once the layer
asks for its own, and the reader idle between tokens. The compute core runs attention, asks
for the layer's experts, issues guesses, then runs the experts ready ones first.

Times come from TinyMoE's measured split on the board (1.96 s a token): compute costs about
34.5 ns a weight, for 3-bit experts and the 4-bit head alike, and the card reads 1.9 MB/s.

A trace is one dict a token:
    need:  per layer, the routed experts it runs, strongest first (after skipping)
    pref:  (after_layer, layer, [experts]) guesses or known choices to read ahead, issued
           after after_layer's attention, or at the start of the token when after_layer is -1
    next:  optional, the same for the next token's experts, issued during this one (a router
           that picks a token's experts from the one before). These are read across the
           gap between tokens; everything else matches the board, which reads nothing there.
"""
from dataclasses import dataclass, field

NS_PER_WEIGHT = 34.5e-9
CARD_BYTES_PER_S = 1.9e6
CHUNK = 65536
EMPTY, QUEUED, LOADING, READY = range(4)


@dataclass
class Board:
    n_layers: int
    n_experts: int
    expert_weights: int              # weights in one routed expert
    attn_weights: int                # per layer, every token
    shared_weights: int = 0          # per layer: an always-run expert kept in flash
    head_weights: int = 0
    bits_per_weight: float = 3.5     # 3-bit codes and one fp16 scale per 32
    n_bufs: int = 18
    pinned: set = field(default_factory=set)   # (layer, expert) kept in flash

    @property
    def expert_bytes(self):
        return int(self.expert_weights * self.bits_per_weight / 8)


class Buf:
    __slots__ = ("key", "state", "urgent", "busy", "guessed", "age", "done", "tok")

    def __init__(self):
        self.key, self.state, self.urgent, self.busy, self.guessed, self.age, self.done, self.tok = (
            None, EMPTY, 0, 0, 0, 0, 0, 0)


class Sim:
    def __init__(self, board: Board):
        self.b = board
        self.bufs = [Buf() for _ in range(board.n_bufs)]
        self.clock = 0                 # LRU ages
        self.rt = 0.0                  # the reader's time
        self.cur = None                # the buffer being read
        self.urgent_waiting = 0
        self.drop_guesses = False
        self.tok = 0                   # the token being computed
        self.chunk_s = CHUNK / CARD_BYTES_PER_S
        self.read_s = board.expert_bytes / CARD_BYTES_PER_S
        self.stats = dict(reads=0, guess_reads=0, guess_used=0, guess_dropped=0,
                          wait_s=0.0, busy_s=0.0, uses=0, pinned_uses=0)

    # ---- the buffer pool, as main.cpp keeps it -------------------------------------------
    def find(self, key):
        for b in self.bufs:
            if b.state != EMPTY and b.key == key:
                return b
        return None

    def free_buf(self):
        best = None
        for b in self.bufs:
            if b.state == EMPTY:
                return b
            if b.state == READY and not b.busy and (best is None or b.age < best.age):
                best = b
        return best

    def drop(self, b):
        b.state, b.key = EMPTY, None
        self.stats["guess_dropped"] += 1

    # ---- the reader ------------------------------------------------------------------------
    def step(self):
        """One thing the reader does: start a read, read a chunk, or nothing. False if idle."""
        if self.cur is None:
            q = [b for b in self.bufs if b.state == QUEUED]
            if not q:
                return False
            b = max(q, key=lambda b: (b.urgent, -b.age))
            b.state, b.done = LOADING, 0
            self.cur = b
            return True
        b = self.cur
        if not b.urgent and (self.urgent_waiting or (self.drop_guesses and b.tok <= self.tok)):
            self.cur = None
            self.drop(b)
            return True
        n = min(CHUNK, self.b.expert_bytes - b.done)
        dt = n / CARD_BYTES_PER_S
        self.rt += dt
        self.stats["busy_s"] += dt
        b.done += n
        if b.done >= self.b.expert_bytes:
            self.cur = None
            b.state = READY
            self.stats["reads"] += 1
            if b.urgent:
                self.urgent_waiting -= 1
            else:
                self.stats["guess_reads"] += 1
        return True

    def advance(self, t):
        """Run the reader up to time t (it may finish the chunk it is in past t)."""
        while self.rt < t:
            if not self.step():
                self.rt = t
                return

    def wait_ready(self, key, t):
        self.advance(t)
        b = self.find(key)
        while b is None or b.state != READY:
            assert b is not None, f"expert {key} was never asked for"
            if not self.step():
                raise RuntimeError(f"reader idle while {key} is not ready")
            b = self.find(key)
        return max(t, self.rt)

    # ---- what the compute core asks for ------------------------------------------------------
    def need(self, l, experts, t):
        self.advance(t)
        for e in experts:
            key = (l, e)
            b = self.find(key)
            if b is not None:
                b.busy = 1
                if b.guessed:
                    self.stats["guess_used"] += 1
                    b.guessed = 0
                if b.state != READY and not b.urgent:
                    b.urgent = 1
                    self.urgent_waiting += 1
            else:
                b = self.free_buf()
                assert b is not None, "every expert buffer is in use"
                self.clock += 1
                b.key, b.state, b.urgent, b.busy, b.guessed, b.age = key, QUEUED, 1, 1, 0, self.clock
                self.urgent_waiting += 1
        for b in self.bufs:
            if b.state == QUEUED and not b.urgent and b.tok <= self.tok and b.key[0] <= l:
                self.drop(b)

    def prefetch(self, l, experts, t, tok=None):
        self.advance(t)
        for e in experts:
            key = (l, e)
            b = self.find(key)
            self.clock += 1
            if b is not None:
                b.age = self.clock
                continue
            b = self.free_buf()
            if b is None:
                break
            b.key, b.state, b.urgent, b.busy, b.guessed, b.age = key, QUEUED, 0, 0, 1, self.clock
            b.tok = self.tok if tok is None else tok

    def release(self, l, e):
        b = self.find((l, e))
        if b is not None:
            b.busy = 0

    def wait_idle(self, t):
        """Between tokens: drop this token's queued guesses, let a read of it finish. Reads
        for the next token carry on."""
        self.advance(t)
        self.drop_guesses = True
        for b in self.bufs:
            if b.state == QUEUED and not b.urgent and b.tok <= self.tok:
                self.drop(b)
        end = t
        while self.cur is not None and self.cur.tok <= self.tok:
            self.step()
            end = max(end, self.rt)
        self.drop_guesses = False
        self.tok += 1
        return end

    # ---- one token -------------------------------------------------------------------------
    def token(self, tok, t):
        B = self.b
        t_attn = B.attn_weights * NS_PER_WEIGHT
        t_exp = B.expert_weights * NS_PER_WEIGHT
        t_shared = B.shared_weights * NS_PER_WEIGHT
        pref = {}
        for after, l, ex in tok["pref"]:
            pref.setdefault(after, []).append((l, ex, None))
        for after, l, ex in tok.get("next", []):
            pref.setdefault(after, []).append((l, ex, self.tok + 1))

        def issue(after, t):
            for l, ex, which in pref.get(after, []):
                ex = [e for e in ex if (l, e) not in B.pinned]
                if ex:
                    self.prefetch(l, ex, t, which)

        issue(-1, t)
        for l in range(B.n_layers):
            t += t_attn
            need = tok["need"][l]
            off = [e for e in need if (l, e) not in B.pinned]
            if off:
                self.need(l, off, t)
            issue(l, t)
            t += t_shared
            # pinned or already read first, so fetching one never evicts the other
            ready = [e for e in need if (l, e) in B.pinned or
                     ((b := self.find((l, e))) is not None and b.state == READY)]
            for e in ready + [e for e in need if e not in ready]:
                self.stats["uses"] += 1
                if (l, e) in B.pinned:
                    self.stats["pinned_uses"] += 1
                else:
                    t2 = self.wait_ready((l, e), t)
                    self.stats["wait_s"] += t2 - t
                    t = t2
                t += t_exp
                if (l, e) not in B.pinned:
                    self.release(l, e)
        t += B.head_weights * NS_PER_WEIGHT
        return self.wait_idle(t)

    def run(self, trace):
        t = 0.0
        for tok in trace:
            t = self.token(tok, t)
        n = len(trace)
        s = self.stats
        return dict(s_per_token=t / n, wait_per_token=s["wait_s"] / n, card_busy_per_token=s["busy_s"] / n,
                    reads_per_token=s["reads"] / n, guess_reads=s["guess_reads"], guess_used=s["guess_used"],
                    guess_dropped=s["guess_dropped"], uses_per_token=s["uses"] / n,
                    pinned_share=s["pinned_uses"] / max(1, s["uses"]))


def pick_pinned(trace, n_pinned, n_tokens=4096):
    """The most used experts on the first n_tokens, as research/tinymoe/export.py pins them."""
    use = {}
    for tok in trace[:n_tokens]:
        for l, ex in enumerate(tok["need"]):
            for e in ex:
                use[(l, e)] = use.get((l, e), 0) + 1
    return set(k for k, _ in sorted(use.items(), key=lambda kv: -kv[1])[:n_pinned])


def simulate(board: Board, trace, n_pinned, warm=4096):
    """Pin from the first `warm` tokens, then score the rest."""
    board.pinned = pick_pinned(trace, n_pinned, warm)
    return Sim(board).run(trace[warm:])
