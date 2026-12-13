"""Seeded tin/open scheduler with commit-and-reveal blinding.

  python -m schedule.blinding commit            # make secret seed, print + save its SHA-256
  python -m schedule.blinding schedule --weeks 4 # operator schedule (needs the secret seed)
  python -m schedule.blinding code data.csv out.csv   # replace tin/open with coded labels X/Y
  python -m schedule.blinding reveal results.json     # check seed against committed hash, decode X/Y

The seed file lives in secrets/ (git-ignored). Only seed.sha256 is committed before data exist.
"""
import argparse, csv, hashlib, json, os, secrets, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_FILE = os.path.join(HERE, '..', 'secrets', 'seed.txt')
HASH_FILE = os.path.join(HERE, 'seed.sha256')

def sha(s): return hashlib.sha256(s.encode()).hexdigest()

def rng_from(seed, purpose):
    return np.random.default_rng(int(sha(seed + ':' + purpose), 16) % (2**63))

def make_schedule(seed, weeks, block_hours=6):
    """Blocks are grouped in neighbouring pairs; within each pair the order tin/open is random."""
    rng = rng_from(seed, 'schedule')
    per_day = 24 // block_hours
    n_blocks = weeks * 7 * per_day
    rows = []
    for p in range(n_blocks // 2):
        first_open = rng.integers(0, 2) == 1
        for k in range(2):
            b = 2 * p + k
            cond = 'open' if (first_open == (k == 0)) else 'tin'
            rows.append({'block': b, 'pair': p, 'start_h': b * block_hours, 'condition': cond})
    return rows

def code_map(seed):
    """Which coded letter means 'open'. Decided by the seed, unknown to the analyst."""
    return {'open': 'X', 'tin': 'Y'} if int(sha(seed + ':code'), 16) % 2 == 0 else {'open': 'Y', 'tin': 'X'}

def read_seed():
    with open(SEED_FILE) as f: return f.read().strip()

def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('commit')
    s = sub.add_parser('schedule'); s.add_argument('--weeks', type=int, default=4); s.add_argument('--out', default='-')
    c = sub.add_parser('code'); c.add_argument('src'); c.add_argument('dst')
    r = sub.add_parser('reveal'); r.add_argument('results')
    a = ap.parse_args(argv)
    if a.cmd == 'commit':
        os.makedirs(os.path.dirname(SEED_FILE), exist_ok=True)
        if os.path.exists(SEED_FILE): sys.exit('seed already exists; refusing to overwrite')
        seed = secrets.token_hex(32)
        with open(SEED_FILE, 'w') as f: f.write(seed)
        with open(HASH_FILE, 'w') as f: f.write(sha(seed) + '\n')
        print(sha(seed))
    elif a.cmd == 'schedule':
        rows = make_schedule(read_seed(), a.weeks)
        out = sys.stdout if a.out == '-' else open(a.out, 'w', newline='')
        w = csv.DictWriter(out, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    elif a.cmd == 'code':
        m = code_map(read_seed())
        with open(a.src) as f: rows = list(csv.DictReader(f))
        for row in rows: row['code'] = m[row.pop('condition')]
        with open(a.dst, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    elif a.cmd == 'reveal':
        seed = read_seed()
        committed = open(HASH_FILE).read().strip()
        if sha(seed) != committed: sys.exit('seed does not match the committed hash')
        m = code_map(seed); inv = {v: k for k, v in m.items()}
        res = json.load(open(a.results))
        res['revealed'] = {'seed': seed, 'X_means': inv['X'], 'Y_means': inv['Y']}
        for key in ('plain', 'adjusted'):
            if key in res:
                sign = 1 if inv['X'] == 'open' else -1
                res[key]['open_minus_tin'] = sign * res[key]['X_minus_Y']
        json.dump(res, open(a.results, 'w'), indent=2)
        print(json.dumps(res['revealed'], indent=2))

if __name__ == '__main__':
    main()
