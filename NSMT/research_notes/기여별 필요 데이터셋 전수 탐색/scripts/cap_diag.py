"""Training-free CAP Sleep DB annotation diagnostic.
Reproduces the CAP.m rule (B gap = next A onset - (A onset + A duration); link if gap < 60 s;
sequence if >= 2 consecutive links) and counts order-critical / matched histories."""
import sys, os, glob, collections, itertools, statistics as st

def parse(path):
    lines = open(path, encoding='latin-1').read().splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith('Sleep Stage'))
    hdr = lines[hi].split('\t')
    ti = next(i for i, h in enumerate(hdr) if h.startswith('Time'))
    ei = hdr.index('Event'); di = next(i for i, h in enumerate(hdr) if h.startswith('Duration'))
    si = 0
    ev = []; day = 0; prev = None
    for l in lines[hi+1:]:
        f = l.split('\t')
        if len(f) <= max(ti, ei, di): continue
        try:
            hh, mm, ss = [int(x) for x in f[ti].replace('.', ':').split(':')[:3]]
            dur = float(f[di])
        except Exception:
            continue
        t = hh*3600 + mm*60 + ss
        if prev is not None and t + day*86400 < prev - 6*3600:  # midnight wrap
            day += 1
        tt = t + day*86400; prev = tt
        ev.append((tt, f[ei].strip(), dur, f[si].strip()))
    return ev

def capm(startA, durA):
    """Return per-A official membership (CAP.m logic) and list of gaps."""
    n = len(startA)
    gaps = [startA[i+1] - (startA[i] + durA[i]) for i in range(n-1)]
    member = [0]*n
    k = 0
    while k < len(gaps):
        if gaps[k] < 60:
            j = k
            while j < len(gaps) and gaps[j] < 60: j += 1
            cnt = j - k  # links
            if cnt >= 2:
                for a in range(k, j+1): member[a] = 1
            k = j
        else:
            k += 1
    return gaps, member

def main(d):
    files = sorted(glob.glob(os.path.join(d, '*.txt')))
    tot = collections.Counter(); per = {}
    allg = []; trip = []  # (rec, g1, g2, g3, causal_label)
    for p in files:
        rec = os.path.basename(p)[:-4]
        ev = parse(p)
        A = sorted([(t, du) for t, e, du, s in ev if e.startswith('MCAP-A')])
        # drop exact duplicates
        A = [a for i, a in enumerate(A) if i == 0 or a != A[i-1]]
        if len(A) < 2:
            per[rec] = dict(nA=len(A)); continue
        sA = [a[0] for a in A]; dA = [a[1] for a in A]
        gaps, mem = capm(sA, dA)
        allg += gaps
        neg = sum(1 for g in gaps if g < 0)
        # causal label at onset of A_i: two preceding gaps both < 60
        causal = [None, None] + [int(gaps[i-2] < 60 and gaps[i-1] < 60) for i in range(2, len(sA))]
        # disagreement official (offline) vs causal past-only
        dis = sum(1 for i in range(2, len(sA)) if causal[i] != mem[i])
        first_in_seq = sum(1 for i in range(len(sA)) if mem[i] and (i == 0 or not mem[i-1] or gaps[i-1] >= 60))
        # order-critical: last gap < 60, exactly one of previous two gaps < 60 -> swapping them flips causal label
        oc = 0
        for i in range(3, len(sA)):
            g1, g2, g3 = gaps[i-3], gaps[i-2], gaps[i-1]
            trip.append((rec, g1, g2, g3, causal[i], mem[i]))
            if g3 < 60 and ((g1 < 60) != (g2 < 60)): oc += 1
        per[rec] = dict(nA=len(sA), member=sum(mem), neg=neg, dis=dis, first=first_in_seq, oc=oc,
                        ngap=len(gaps), lt60=sum(1 for g in gaps if g < 60), near=sum(1 for g in gaps if 50 <= g < 70))
        for k, v in per[rec].items(): tot[k] += v
    print('records', len(files), 'with>=2 A', sum(1 for r in per.values() if r.get('nA', 0) >= 2))
    print('totals', dict(tot))
    g = [x for x in allg if x >= 0]
    print('gap quantiles (s): p10 %.1f p25 %.1f p50 %.1f p75 %.1f p90 %.1f' % tuple(st.quantiles(g, n=20)[i] for i in (1, 4, 9, 14, 17)))
    print('frac gaps <60: %.3f ; frac in [50,70): %.3f' % (sum(1 for x in g if x < 60)/len(g), sum(1 for x in g if 50 <= x < 70)/len(g)))
    # matched natural pairs: instance (g1,g2,g3) vs another instance (h1,h2,h3) with h1~g2, h2~g1, h3~g3 (tol) and different causal label
    for tol in (2.0, 5.0):
        crit = [t for t in trip if t[3] < 60 and ((t[1] < 60) != (t[2] < 60))]
        pos = [t for t in crit if t[4] == 1]; negs = [t for t in crit if t[4] == 0]
        # bucket negs by rounded values
        b = collections.defaultdict(list)
        for t in negs: b[(round(t[1]/tol), round(t[2]/tol), round(t[3]/tol))].append(t)
        npairs = 0; recs_pos = set(); cross = 0
        for t in pos:
            found = False
            for d1, d2, d3 in itertools.product((-1, 0, 1), repeat=3):
                key = (round(t[2]/tol)+d1, round(t[1]/tol)+d2, round(t[3]/tol)+d3)
                for u in b.get(key, []):
                    if abs(u[1]-t[2]) <= tol and abs(u[2]-t[1]) <= tol and abs(u[3]-t[3]) <= tol:
                        npairs += 1; found = True
                        if u[0] != t[0]: cross += 1
            if found: recs_pos.add(t[0])
        print('tol %.0fs: order-critical instances %d (pos %d, neg %d); matched swapped pairs %d (cross-record %d); pos instances with >=1 match in %d records'
              % (tol, len(crit), len(pos), len(negs), npairs, cross, len(recs_pos)))
    # per group
    grp = collections.defaultdict(lambda: collections.Counter())
    for r, v in per.items():
        gname = ''.join(c for c in r if not c.isdigit())
        for k, x in v.items(): grp[gname][k] += x
        grp[gname]['nrec'] += 1
    for gname, c in sorted(grp.items()): print(gname, dict(c))
    print('per-record (n*):', {r: (v.get('nA'), v.get('oc')) for r, v in per.items() if r.startswith('n') and not r.startswith('nfle') and not r.startswith('narco')})
    # n1-n16 + others: how many records have zero order-critical
    print('records with oc>=10:', sum(1 for v in per.values() if v.get('oc', 0) >= 10), 'oc==0:', sum(1 for v in per.values() if v.get('oc', 0) == 0))

if __name__ == '__main__':
    main(sys.argv[1])
