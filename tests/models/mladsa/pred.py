#!/usr/bin/env python3
"""DIAGNOSTIC BRANCH ONLY. pred.py LOG [SLOTS]: recall of the early routers and the time a token would take with them."""
import array, heapq, math, sys

K, HALF, COPY_MS, KERNEL_MS = 8, 32, 7274496 / 40e9 * 1e3, 11.0
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 63


def sigmoid(v):
    return 1 / (1 + math.exp(-v)) if v > -700 else 0.0


def load(path):
    log, bias = {}, {}
    with open(path, "rb") as f:
        while head := f.read(16):
            token, layer, point, n = array.array("i", head)
            v = array.array("f", f.read(4 * n))
            if point == 4:
                bias[layer] = v
            else:
                log.setdefault(token, {}).setdefault(layer, {})[point] = v
    return log, bias


def ranked(logits, bias, n):
    score = [sigmoid(v) for v in logits]
    if bias is not None:
        score = [s + b for s, b in zip(score, bias)]
    return heapq.nlargest(n, range(len(score)), key=lambda e: (score[e], -e))


def main():
    log, bias = load(sys.argv[1])
    layers = sorted(next(iter(log.values())))
    check = max(abs(a - b) for t in log.values() for r in t.values() if 5 in r for a, b in zip(r[3], r[5]))
    print(f"{len(log)} tokens, {len(layers)} layers, {SLOTS} slots; router applied twice differs by {check:g}")
    # the card: per layer, the SLOTS experts with the highest count decayed over HALF tokens, among those seen
    tokens, decay, card, count = sorted(log), 0.5 ** (1 / HALF), {}, {}
    steps = []   # (warm, layer, real picks, resident before, the previous token's picks, point -> ranking)
    last = {}
    for i, t in enumerate(tokens):
        new_text = i == 0 or tokens[i - 1] != t - 1
        for layer in layers:
            if new_text:
                card[layer], count[layer], last[layer] = set(), {}, []
                start = t
            r, b = log[t][layer], bias.get(layer)
            real = ranked(r[3], b, K)
            early = {p: ranked(r[p], b, 2 * K) for p in (0, 1, 2) if p in r}
            steps.append((t - start >= 64, layer, real, frozenset(card[layer]), last[layer], early))
            c = count[layer]
            for e in c:
                c[e] *= decay
            for e in real:
                c[e] = c.get(e, 0) + 1
                if e not in card[layer]:
                    if len(card[layer]) >= SLOTS:
                        others = [x for x in card[layer] if x not in real]
                        if not others:
                            continue
                        card[layer].remove(min(others, key=lambda x: c[x]))
                    card[layer].add(e)
            last[layer] = real
    warm = [s for s in steps if s[0]]
    n_tokens = len(warm) / len(layers)
    misses = sum(e not in s[3] for s in warm for e in s[2])
    print(f"real picks a token {len(warm) * K / n_tokens:.0f}, not on the card {misses / n_tokens:.1f}\n")

    def guess(s, point, n, prev):
        g = s[5].get(point, [])[:n] if point is not None else []
        return g + [e for e in s[4] if e not in g] if prev else g

    def run(point, n, prev, attn):
        """ms a token: one FIFO bus; a layer asks for its own misses, then copies its guesses for the next layer."""
        bus = now = total = 0.0
        arrive = {}
        per = KERNEL_MS / len(layers)
        for i, s in enumerate(steps):
            now += per * attn   # attention, then this layer's router
            need = now
            for e in s[2]:
                if e in s[3]:
                    continue
                if e not in arrive:
                    bus = max(bus, now) + COPY_MS
                    arrive[e] = bus
                need = max(need, arrive[e])
            arrive = {}
            if i + 1 < len(steps):
                nxt = steps[i + 1]
                for e in guess(nxt, point, n, prev):
                    if e not in nxt[3]:
                        bus = max(bus, now) + COPY_MS
                        arrive[e] = bus
            end = need + per * (1 - attn)
            if s[0]:
                total += end - (now - per * attn)
            now = end
        return total / n_tokens

    print(f"{'prediction':34} {'recall':>7} {'of misses':>9} {'wasted/token':>12}   ms/token at attention share .3 .5 .7")
    base = " ".join(f"{run(None, 0, False, a):6.1f}" for a in (.3, .5, .7))
    print(f"{'none':34} {'':7} {'':9} {0:12.1f}   {base}")
    names = {0: "after attention of the layer before", 1: "entering the layer before", 2: "leaving the layer before"}
    names = {0: "L after attention", 1: "L input", 2: "L output", None: "previous token only"}
    plans = [(None, 0, True)] + [(p, n, prev) for p in (0, 1, 2) for n in (K, K + 2, K + 4, 2 * K) for prev in (False, True)]
    for point, n, prev in plans:
        hit = mhit = waste = 0
        for s in warm:
            g = set(guess(s, point, n, prev))
            hit += sum(e in g for e in s[2])
            mhit += sum(e in g and e not in s[3] for e in s[2])
            waste += sum(e not in s[3] and e not in s[2] for e in g)
        name = names[point] + (f", top {n}" if point is not None else "") + (" + previous" if prev and point is not None else "")
        ms = " ".join(f"{run(point, n, prev, a):6.1f}" for a in (.3, .5, .7))
        print(f"{name:34} {hit / (len(warm) * K):7.3f} {mhit / max(misses, 1):9.3f} {waste / n_tokens:12.1f}   {ms}")


main()
