"""Stimuli for the kl-tests (Kaufman & Levin 2026 tests). Everything here is deterministic given its seed.

Test 1 (unseen regularity): Reber (1967) finite-state grammar, letters T P S X V.
Test 2 (rule density): pulse trains with identical interval multisets; structure levels 3 (rule) .. 0 (full shuffle).
"""
import itertools
import numpy as np

LETTERS = 'TPSXV'
# Reber, A. S. (1967) J. Verbal Learn. Verbal Behav. 6:855-863, the classic grammar (states 0..4, 'E' = exit)
REBER = {0: [('T', 1), ('P', 2)], 1: [('S', 1), ('X', 3)], 2: [('T', 2), ('V', 4)],
         3: [('X', 2), ('S', 'E')], 4: [('P', 3), ('V', 'E')]}

def reber_strings(max_len):
    out = []
    def walk(state, s):
        if len(s) > max_len: return
        for ch, nxt in REBER[state]:
            if nxt == 'E':
                if len(s) + 1 <= max_len: out.append(s + ch)
            else: walk(nxt, s + ch)
    walk(0, '')
    return sorted(set(out), key=lambda x: (len(x), x))

def is_grammatical(s):
    states = {0}
    for i, ch in enumerate(s):
        nxt = set()
        for st in states:
            for c, n in REBER[st]:
                if c == ch: nxt.add(n)
        if i < len(s) - 1: nxt.discard('E')
        states = nxt
        if not states: return False
    return 'E' in states

def grammar_set(min_len=3, max_len=8, seed=5301):
    """Grammatical strings, each paired with one length-matched ungrammatical string made by a single-letter
    substitution (position and letter drawn at random until the result is ungrammatical and new).
    Split by string: half the grammatical strings (stratified by length) and their partners go to train, the rest to test."""
    rng = np.random.default_rng(seed)
    G = [s for s in reber_strings(max_len) if len(s) >= min_len]
    used = set(G); U = []
    for s in G:
        while True:
            i = int(rng.integers(len(s))); c = LETTERS[int(rng.integers(5))]
            u = s[:i] + c + s[i + 1:]
            if c != s[i] and u not in used and not is_grammatical(u): break
        used.add(u); U.append(u)
    split = np.zeros(len(G), bool)
    for L in sorted(set(map(len, G))):
        idx = [k for k, s in enumerate(G) if len(s) == L]
        rng.shuffle(idx)
        split[idx[:len(idx) // 2]] = True     # True = test
    items = []
    for k, (g, u) in enumerate(zip(G, U)):
        part = 'test' if split[k] else 'train'
        items.append(dict(seq=g, label=1, part=part, pair=k)); items.append(dict(seq=u, label=0, part=part, pair=k))
    return items

def input_features(seqs, max_len):
    """Input-only baselines: right-aligned positional one-hot (perfect memory of the string) and bigram counts."""
    P = np.zeros((len(seqs), max_len * 5)); B = np.zeros((len(seqs), 25))
    for r, s in enumerate(seqs):
        for j, ch in enumerate(s[::-1]): P[r, j * 5 + LETTERS.index(ch)] = 1
        for a, b in zip(s, s[1:]): B[r, LETTERS.index(a) * 5 + LETTERS.index(b)] += 1
    return P, B

IOI = dict(S=0.2, M=0.3, L=0.5)          # inter-onset intervals, s
def rule_density_set(seed=5302, n_derived=8):
    """12 rule sequences (2 rules x 6 letter->interval mappings), 12 intervals each (4 of each length):
       periodic: abc abc abc abc ; mirror: abc cba abc cba.
    Level 3 = rule; level 2 = rule with 1 transposition of two unequal intervals; level 1 = 3 transpositions;
    level 0 = uniformly random permutation of the same 12 intervals. n_derived draws per rule sequence for levels 2..0.
    Every sequence has the same interval multiset and total duration. Mapping index (0..5) decides train/test (0-2 train)."""
    rng = np.random.default_rng(seed)
    rules = dict(periodic='abcabcabcabc', mirror='abccbaabccba')
    items = []
    for rname, pat in rules.items():
        for mi, perm in enumerate(itertools.permutations('SML')):
            m = dict(zip('abc', perm)); base = [m[c] for c in pat]
            part = 'train' if mi < 3 else 'test'
            items.append(dict(seq=''.join(base), level=3, rule=rname, mapping=mi, part=part))
            for lvl, nsw in [(2, 1), (1, 3)]:
                for _ in range(n_derived):
                    s = list(base)
                    for _k in range(nsw):
                        while True:
                            i, j = rng.choice(12, 2, replace=False)
                            if s[i] != s[j]: break
                        s[i], s[j] = s[j], s[i]
                    items.append(dict(seq=''.join(s), level=lvl, rule=rname, mapping=mi, part=part))
            for _ in range(n_derived):
                s = list(base); rng.shuffle(s)
                items.append(dict(seq=''.join(s), level=0, rule=rname, mapping=mi, part=part))
    return items

if __name__ == '__main__':
    for L in (6, 7, 8, 9, 10): print(L, len([s for s in reber_strings(L) if len(s) >= 3]))
    it = grammar_set(); print(len(it), sum(i['part'] == 'test' for i in it), it[:4])
    assert all(is_grammatical(s) for s in reber_strings(10))
    rd = rule_density_set(); print(len(rd), [sum(i['level'] == l for i in rd) for l in range(4)])
