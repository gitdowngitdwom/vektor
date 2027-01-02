"""The same answers in less than half the time.

When a model writes an answer, every further piece is one short look at all that it has in mind. Two things made that slow here, on the processor and on this Mac's GPU alike (1 January 2027), and neither has to do with thinking:

  copies for every head     in these models several heads share their keys and values (three in SmolLM2, seven in the small Qwen, six in the bigger one). The library gives every head a copy of them, at every piece, as soon as a mask is there.
                            But heads that share are nothing else than several questions to the same memory, so they can all ask it side by side (share_heads)
  copies for every piece    the library's memory is made anew for every piece, one longer. Here it has room at its end from the beginning, and a new piece is written into its place (Room). That also means one size instead of twenty: this Mac's GPU keeps something for every
                            size that it has ever met, and after an hour with a tree of four threads it was full

And when most of the rows have finished their answers, the others go on alone (Room.take). Nothing else changes, in 32 bits every answer stays the same.

    python3 -I room.py            # a small test: the same words, and how long each of them takes
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def share_heads():
    """From now on heads that share keys and values all look at the same ones (every model, attention "sdpa", whenever there is a mask)."""
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    usual = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if getattr(usual, "shared", False):
        return

    def look(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        b, h, q, d = query.shape
        g = key.shape[1]
        n = h // g
        if n == 1 or attention_mask is None or dropout or kw.get("output_attentions"):
            return usual(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
        out = torch.nn.functional.scaled_dot_product_attention(query.reshape(b, g, n * q, d), key, value, attn_mask=attention_mask if q == 1 else attention_mask.repeat(1, 1, n, 1), scale=scaling)   # (head h asks the keys of group h // n)
        return out.reshape(b, h, q, d).transpose(1, 2).contiguous(), None
    look.shared = True
    ALL_ATTENTION_FUNCTIONS["sdpa"] = look


class Room:
    """What a model has in mind (a DynamicCache), every row so many times, with room for so many further pieces. Before each of them: step(how many are there already)."""

    def __init__(self, seen, many, more):
        import torch
        self.now = self.n = seen.get_seq_length()
        self.all = []
        for l in seen.layers:
            self.all.append([torch.nn.functional.pad(x, (0, 0, 0, more)).repeat_interleave(many, 0) for x in (l.keys, l.values)])
            l.keys = l.values = None   # (it has moved in here; there is no place for both)

    def step(self, now):
        self.now = now
        return self

    def update(self, keys, values, layer, *more, **kw):
        for old, new in zip(self.all[layer], (keys, values)):
            old[:, :, self.now:self.now + new.shape[2]] = new
        return self.all[layer]

    def take(self, rows):
        """Only these rows go on."""
        self.all = [[x[rows] for x in l] for l in self.all]

    def get_seq_length(self, *a):
        return self.now


def write(model, seen, on, at, first, many, most, eos, choose, stop=None):
    """Greedy answers, for every row of what it has in mind so many: first [rows * many] are their first pieces, on [rows, length] what may be seen, at [rows, 1] the place of the last piece. choose(share, rows): the next piece of these rows and the logarithm of how likely it is
    (rows: numbers of the answers; None: one that is over already). stop(words, sure): which answers need not go on. Returns for every answer its pieces behind the first one, and those logarithms. An answer ends with eos, or after so many pieces in all."""
    import torch
    dev, rows = on.device, on.shape[0] * many
    length, more = on.shape[1], most - 1
    room = Room(seen, many, more)
    full, spots = torch.cat([on.bool().repeat_interleave(many, 0), torch.ones(rows, more, dtype=torch.bool, device=dev)], 1), torch.arange(length + more, device=dev)
    at, feed, words, sure = at.repeat_interleave(many, 0), first, [[] for _ in range(rows)], [[] for _ in range(rows)]
    now = [r if k != eos else None for r, k in enumerate(first.tolist())]   # (which answer stands in which row; None: it is over)
    for j in range(more):
        live = [i for i, r in enumerate(now) if r is not None]
        if not live:
            break
        small = len(live) + -len(live) % (16 if len(now) > 32 else 4)
        if small <= len(now) // 2:   # (most of them are over)
            pick = torch.tensor(live + [live[-1]] * (small - len(live)), device=dev)
            room.take(pick)
            full, at, feed, now = full[pick], at[pick], feed[pick], [now[i] for i in live] + [None] * (small - len(live))
        h = model.model(input_ids=feed[:, None], attention_mask=(full & (spots <= length + j))[:, None, None], position_ids=at + j + 1, past_key_values=room.step(length + j), use_cache=True).last_hidden_state
        v, feed = choose(model.lm_head(h[:, -1]).float().log_softmax(-1), now)
        for i, (k, x) in enumerate(zip(feed.tolist(), v.tolist())):
            if now[i] is not None:
                words[now[i]].append(k), sure[now[i]].append(x)
                if k == eos:
                    now[i] = None
        if stop:
            gone = stop(words, sure)
            now = [None if r in gone else r for r in now]
    return words, sure


def main():
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache
    from want import VOCABULARIES
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ids, on = torch.randint(100, 40000, (16, 320), generator=torch.Generator().manual_seed(0)).to(dev), torch.ones(16, 320, dtype=torch.long)
    for r in range(16):   # (rows of different lengths)
        on[r, :8 * r] = 0
    on = on.to(dev)
    at = (on.cumsum(1) - 1).clamp(min=0)
    for who in ("S", "Q"):
        model, said = AutoModelForCausalLM.from_pretrained(VOCABULARIES[who], dtype=torch.float32 if dev.type == "cpu" else torch.bfloat16).to(dev).eval(), []
        for new in (False, True):
            if new:
                share_heads()
            with torch.no_grad():
                seen = DynamicCache()
                k = model.lm_head(model.model(input_ids=ids, attention_mask=on, position_ids=at, past_key_values=seen, use_cache=True).last_hidden_state[:, -1]).float().topk(2, 1).indices.flatten()
                first = k.tolist()
                t = time.perf_counter()
                if new:
                    words, _ = write(model, seen, on, at[:, -1:], k, 2, 20, -1, lambda s, rows: s.max(-1))
                else:
                    seen.batch_repeat_interleave(2)
                    o, words = on.repeat_interleave(2, 0), []
                    for j in range(19):
                        o = torch.cat([o, o[:, -1:]], 1)
                        k = model.lm_head(model.model(input_ids=k[:, None], attention_mask=o, position_ids=at[:, -1:].repeat_interleave(2, 0) + j + 1, past_key_values=seen, use_cache=True).last_hidden_state[:, -1]).float().argmax(-1)
                        words.append(k.tolist())
                    words = [list(x) for x in zip(*words)]
                said.append((first, words))
            print(f"{who}, {'shared and with room' if new else 'as the library does it'}: {1000 * (time.perf_counter() - t) / 19:.0f} ms for one more piece of 32 answers", flush=True)
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        print(f"{who}: the same words in {sum(a == b for a, b in zip(said[0][1], said[1][1]))} of 32 answers", flush=True)


if __name__ == "__main__":
    main()
