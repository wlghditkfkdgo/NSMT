"""Independent recomputation of the qa26 / E26 readings from the raw shard rows.

Written from the registered rules (prereg section 3) only, without reading
e18br_eval.py --summarize. Compares every number and string with the judge's
decision json and prints mismatches.

usage: python -I -B recompute_qa26.py <results dir> <decision json>
"""
import json
import math
import sys
import glob
import os

RES = sys.argv[1]
DEC = json.load(open(sys.argv[2]))

SEEDS_A = [42, 7, 2026]
SEEDS_M = [42, 7, 2026, 123, 1024]
TAUS = [4, 8, 16, 32]
mism = []
ncmp = [0]


def chk(tag, mine, judge, tol=1e-9):
    ncmp[0] += 1
    if isinstance(mine, str) or isinstance(judge, str) or mine is None or judge is None:
        if mine != judge:
            mism.append((tag, mine, judge))
        return
    if isinstance(mine, (list, tuple)):
        if len(mine) != len(judge):
            mism.append((tag, mine, judge))
            return
        for i, (a, b) in enumerate(zip(mine, judge)):
            chk(f"{tag}[{i}]", a, b, tol)
        ncmp[0] -= 1
        return
    if not (abs(mine - judge) <= tol * max(1.0, abs(judge))):
        mism.append((tag, mine, judge))


def load(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        for line in open(f):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean(x):
    return sum(x) / len(x)


# ---------------------------------------------------------------- part A
A = load("flif-v1-ett-qa26e18/A_shard*.jsonl")
assert len(A) == 9, len(A)
assert not [f for f in glob.glob(os.path.join(RES, "flif-v1-ett-qa26e18", "*FAILED*"))]
byA = {}
for r in A:
    assert r["smoke"] is False and r["mode"] == "full"
    assert all(v is True or isinstance(v, float) for v in r["gates"].values()), r["gates"]
    byA[(r["name"], r["seed"])] = r
assert sorted(byA) == sorted((n, s) for n in ["F", "L", "FC"] for s in SEEDS_A)

COND_A = {"F": ["Rd", "Rs", "Rds", "blank", "donor", "shuffle"],
          "L": ["Rd", "Rs", "Rds", "blank", "donor", "shuffle"],
          "FC": ["Rd", "Rs", "Rds"]}
DRAWS = {"donor": ["donor0", "donor1", "donor2"], "shuffle": ["shuf0", "shuf1", "shuf2"]}


def a_vals(name, seed, cond):
    r = byA[(name, seed)]
    base = r["conds"]["orig"]["P"]["mse"]
    subs = DRAWS.get(cond, [cond])
    rr, Q, S, Z, P, Snc = [], [], [], [], [], []
    for c in subs:
        x = r["conds"][c]
        rr.append((x["P"]["mse"] / base - 1.0) * 100.0)
        P.append(x["P"]["frel"])
        Q.append(x["S"]["qrel"])
        S.append(x["S"]["cen"])
        Z.append(x["S"]["zrel"])
        Snc.append(x["Snc"]["cen"])
    return mean(rr), dict(Q=mean(Q), S=mean(S), Z=mean(Z), P=mean(P), Snc=mean(Snc))


def mse_verdict(rs):
    R = mean(rs)
    if abs(R - 1.0) <= 5e-7 or abs(R + 1.0) <= 5e-7:
        return R, "withheld"
    if any(v == 0.0 for v in rs):
        pos = sum(v > 0 for v in rs)
        neg = sum(v < 0 for v in rs)
    else:
        pos = sum(v > 0 for v in rs)
        neg = sum(v < 0 for v in rs)
    if R >= 1.0 and pos == len(rs):
        return R, "worse"
    if R <= -1.0 and neg == len(rs):
        return R, "better"
    return R, "no clear difference"


def stage(vals):
    if any(abs(v - 0.01) <= 5e-9 for v in vals):
        return "withheld"
    if all(v >= 0.01 for v in vals):
        return "reached"
    if all(v < 0.01 for v in vals):
        return "negligible"
    return "mixed"


NEG = {"Q": "the mean later-query change was below 1 % in all three seeds under this intervention",
       "S": "the queries changed but the centred-score change was below the threshold",
       "Z": "the relative-score change weakened in the attention output",
       "P": "the attention-output change weakened in the forecast"}
MIX = {"Q": "whether the change reached the later queries differed across seeds",
       "S": "whether the query change reached the centred scores differed across seeds",
       "Z": "whether the score change reached the attention output differed across seeds",
       "P": "whether the attention-output change reached the forecast differed across seeds"}
PREACH = {"no clear difference": "the forecast changed without a clear error difference (access without a clear MSE effect)",
          "worse": "the forecast changed and the error rose: the trained F depends on it (dependence, not utility)",
          "better": "the forecast changed and the error fell: the learned prefix state / content may interfere"}
FR = {"worse": "the trained F depends on the boundary state; the separately trained FR is better (stored F - FR +2.19 %)",
      "better": "in this F the boundary state may have increased the error",
      "no clear difference": "the fixed-weight removal effect is unclear; the stored FR advantage stands",
      "withheld": "fixed-weight effect withheld"}

mine_A = {}
for name, conds in COND_A.items():
    mine_A[name] = {}
    for c in conds:
        rs, st = [], {k: [] for k in ["Q", "S", "Z", "P", "Snc"]}
        for s in SEEDS_A:
            rv, sv = a_vals(name, s, c)
            rs.append(rv)
            for k in st:
                st[k].append(sv[k])
        R, mv = mse_verdict(rs)
        stages = {k: stage(st[k]) for k in ["Q", "S", "Z", "P"]}
        mine_A[name][c] = dict(r=rs, R=R, mv=mv, stages=stages, sv=st)
        J = DEC["A"][name][c]
        chk(f"A.{name}.{c}.r", rs, J["r_per_seed"])
        chk(f"A.{name}.{c}.R", R, J["R"])
        chk(f"A.{name}.{c}.mse_verdict", mv, J["mse_verdict"])
        for k in ["Q", "S", "Z", "P"]:
            chk(f"A.{name}.{c}.stage.{k}", stages[k], J["stages"][k])
            if "stage_values" in J:
                chk(f"A.{name}.{c}.sv.{k}", st[k], J["stage_values"][k])
        if "stage_values" in J and "Snc" in J["stage_values"]:
            chk(f"A.{name}.{c}.sv.Snc", st["Snc"], J["stage_values"]["Snc"])
        if name == "F":
            # label
            label = None
            if mv == "withheld" or any(v == "withheld" for v in stages.values()):
                label = "withheld"
            else:
                for k in ["Q", "S", "Z", "P"]:
                    if stages[k] == "negligible":
                        label = NEG[k]
                        break
                    if stages[k] == "mixed":
                        label = MIX[k]
                        break
                if label is None:
                    label = PREACH[mv]
                else:
                    label = label + "; MSE verdict (independent): " + mv
            if stages["S"] == "negligible" and stages["Z"] == "reached":
                label += "; flag: Z changed although the centred-score change was below the threshold (common score shift; no softmax)"
            chk(f"A.F.{c}.label", label, J["label"])
            chk(f"A.F.{c}.primary", True, J["primary"])
            if c == "Rds":
                chk("A.F.Rds.vs_FR", FR[mv], J["vs_retrained_FR"])
        else:
            chk(f"A.{name}.{c}.primary", False, J["primary"])

# Rd_naive (report only) and Rd - Rs
rn = [a_vals("F", s, "Rd_naive")[0] for s in SEEDS_A]
chk("A.F.Rd_naive.r", rn, DEC["A"]["F"]["Rd_naive"]["r_per_seed"])
chk("A.F.Rd_naive.R", mean(rn), DEC["A"]["F"]["Rd_naive"]["R"])
dmr = [a - b for a, b in zip(mine_A["F"]["Rd"]["r"], mine_A["F"]["Rs"]["r"])]
chk("A.F.Rd_minus_Rs", dmr, DEC["A"]["F"]["Rd_minus_Rs"])

# ---------------------------------------------------------------- part B
B = load("flif-v1-qa26br-shards/B_shard*.jsonl")
assert len(B) == 22, len(B)
assert not [f for f in glob.glob(os.path.join(RES, "flif-v1-qa26br-shards", "*FAILED*"))]
byB = {}
for r in B:
    assert r["smoke"] is False and r["mode"] == "full"
    assert all(v is True or isinstance(v, float) for v in r["gates"].values()), r["gates"]
    byB[(r["task"], tuple(r["key"]))] = r
assert len(byB) == 22

GROUPS = {
    "mb_off": [("mb", (0, s)) for s in SEEDS_M],
    "mb_on": [("mb", (1, s)) for s in SEEDS_M],
    "ett": [("ett", (d, h, s)) for d in ["ETTh1", "ETTm1"] for h in [96, 720] for s in SEEDS_A],
}
CONDS_B = [f"{p}{t}" for p in ["full", "carry", "mfull", "mcarry"] for t in TAUS] + [f"rand{i}" for i in range(5)] + ["carryall"]


def drop(task, key, c):
    r = byB[(task, key)]
    if task == "mb":
        return -r["conds"][c]["P"]["df1_main"]
    base = r["conds"]["base"]["P"]["mse"]
    return (r["conds"][c]["P"]["mse"] / base - 1.0) * 100.0


def rule(vals, task):
    thr = 0.5 if task == "mb" else 1.0
    need = 4 if task == "mb" else 8
    m = mean(vals)
    if abs(abs(m) - thr) <= 5e-7:
        return m, "withheld"
    pos = sum(v > 0 for v in vals)
    neg = sum(v < 0 for v in vals)
    if m >= thr and pos >= need:
        return m, "pos"
    if m <= -thr and neg >= need:
        return m, "neg"
    return m, "ncd"


DIRS = {"B1": ("larger relative loss when the slow branch (tau 32) is removed",
               "larger relative loss when the fast branch (tau 4) is removed"),
        "B2": ("larger relative loss for tau 32 than for a random single-branch removal",
               "larger relative loss for a random single-branch removal than for tau 32"),
        "B3": ("larger relative loss when the slow branch is removed (RMS-matched)",
               "larger relative loss when the fast branch is removed (RMS-matched)"),
        "B4": ("larger relative loss when the slow branch carry is removed",
               "larger relative loss when the fast branch carry is removed")}

mine_B = {}
for g, keys in GROUPS.items():
    task = keys[0][0]
    D = {}
    per = {}
    for k in keys:
        dr = {c: drop(task, k[1], c) for c in CONDS_B}
        per[k] = dr
    comp = {"B1": lambda d: d["full32"] - d["full4"],
            "B2": lambda d: d["full32"] - mean([d[f"rand{i}"] for i in range(5)]),
            "B3": lambda d: d["mfull32"] - d["mfull4"],
            "B4": lambda d: d["carry32"] - d["carry4"],
            "B5": lambda d: d["mcarry32"] - d["mcarry4"]}
    res = {}
    for b, f in comp.items():
        vals = [f(per[k]) for k in keys]
        m, code = rule(vals, task)
        if b == "B5":
            verdict = {"pos": "shown (report)", "neg": "shown (report)", "ncd": "no clear difference", "withheld": "withheld"}[code]
        else:
            verdict = {"pos": DIRS[b][0], "neg": DIRS[b][1], "ncd": "no clear difference", "withheld": "withheld"}[code]
        res[b] = dict(vals=vals, mean=m, code=code, verdict=verdict)
        J = DEC["B"][g][b]
        chk(f"B.{g}.{b}.D", vals, [p["D"] for p in J["per"]])
        chk(f"B.{g}.{b}.keys", [list(k[1]) for k in keys], [p["key"] for p in J["per"]])
        chk(f"B.{g}.{b}.mean", m, J["mean"])
        chk(f"B.{g}.{b}.code", code, J["code"])
        if b != "B5":
            chk(f"B.{g}.{b}.verdict", verdict, J["verdict"])
    # gain label
    c1, c3 = res["B1"]["code"], res["B3"]["code"]
    if "withheld" in (c1, c3):
        gl = "withheld"
    elif c1 != "ncd" and c3 == c1:
        gl = "maintained after RMS matching"
    elif c1 != "ncd" and c3 == "ncd":
        gl = "shown under full suppression, unclear after RMS matching (compatible with an effect of the removed signal size; cause not identified)"
    elif c1 != "ncd" and c3 != "ncd" and c3 != c1:
        gl = "direction reversed after RMS matching"
    elif c1 == "ncd" and c3 != "ncd":
        gl = "only after RMS matching"
    else:
        gl = "unclear under full suppression and after RMS matching"
    chk(f"B.{g}.gain_label", gl, DEC["B"][g]["gain_label"])
    pc = {}
    for c in CONDS_B:
        vals = [per[k][c] for k in keys]
        m, code = rule(vals, task)
        v = {"pos": "relies (worse when removed)", "neg": "better when removed", "ncd": "no clear difference", "withheld": "withheld"}[code]
        pc[c] = dict(mean=m, verdict=v, vals=vals)
        chk(f"B.{g}.pc.{c}.mean", m, DEC["B"][g]["per_condition"][c]["mean"])
        chk(f"B.{g}.pc.{c}.verdict", v, DEC["B"][g]["per_condition"][c]["verdict"])
    mine_B[g] = dict(res=res, pc=pc, per=per, keys=keys)

# ---------------------------------------------------------------- report
print(f"comparisons {ncmp[0]}, mismatches {len(mism)}")
for m in mism[:40]:
    print("MISMATCH", m)

print("\n== A F (r per seed 42 / 7 / 2026, R, verdict, stages Q S Z P)")
for name in COND_A:
    for c, x in mine_A[name].items():
        print(f"{name:3s} {c:8s} r " + " ".join(f"{v:+.3f}" for v in x["r"]) + f"  R {x['R']:+.3f}  {x['mv']:20s} "
              + " ".join(f"{k}:{x['stages'][k][:3]}" for k in ["Q", "S", "Z", "P"])
              + "  Q " + "/".join(f"{v:.3f}" for v in x["sv"]["Q"]) + "  P " + "/".join(f"{v:.3f}" for v in x["sv"]["P"]))
print("F Rd_naive r", " ".join(f"{v:+.3f}" for v in rn), f"R {mean(rn):+.3f}")
print("F Rd - Rs", " ".join(f"{v:+.3f}" for v in dmr))

# firing and query magnitude for A F
print("\n== A F firing (recent, per neuron; orig vs condition; seed mean) and query norm change qnrel")
for c in ["orig", "Rd", "Rs", "Rds", "blank", "donor0", "shuf0", "Rd_naive"]:
    fr = []
    for s in SEEDS_A:
        f = byA[("F", s)]["conds"][c]["P"]["fire"]
        fr.append([n["rec"] for n in f])
    fm = [mean([fr[i][j] for i in range(3)]) for j in range(len(fr[0]))]
    qn = None
    if c != "orig":
        qn = mean([byA[("F", s)]["conds"][c]["S"]["qnrel"] for s in SEEDS_A])
    pre = mean([byA[("F", s)]["conds"][c]["P"]["fire"][0]["pre"] for s in SEEDS_A])
    print(f"{c:9s} rec fire " + " / ".join(f"{v*100:.2f}%" for v in fm) + f"   prefix fire n0 {pre*100:.2f}%" + (f"  qnrel {qn:.3f}" if qn is not None else ""))

print("\n== B (D per key; mean; code; verdict)")
for g, x in mine_B.items():
    for b, y in x["res"].items():
        print(f"{g:6s} {b} " + " ".join(f"{v:+.3f}" for v in y["vals"]) + f"  mean {y['mean']:+.3f} {y['code']} | {y['verdict']}")
    print(f"{g:6s} per-condition drop means: " + ", ".join(f"{c} {y['mean']:+.2f}" for c, y in x["pc"].items()))
    signs = {c: (sum(v > 0 for v in y["vals"]), len(y["vals"])) for c, y in x["pc"].items() if c == "carryall"}
    print(f"{g:6s} carryall positive count {signs}")

# soma weight movement from init
print("\n== learned soma weight vs init (max |w_mean - init| over neurons and branches; win_share learned vs init)")
for g, x in mine_B.items():
    mx = 0.0
    for k in x["keys"]:
        r = byB[k]
        init = r["soma_init"]
        for d in r["desc"]:
            for w in d["w_mean"]:
                mx = max(mx, abs(w - init))
    print(f"{g:6s} soma_init {byB[x['keys'][0]]['soma_init']}  max |w_mean - init| {mx:.4f}")

print("\nDONE" if not mism else "\nMISMATCHES FOUND")
