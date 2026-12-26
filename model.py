"""
Formaliser's Gauntlet MILP Solver Model
Instance: FG-71802AF68D
Solver: SciPy HiGHS MILP (scipy.optimize.milp)

Reconciled rules (Sections A-H):
- Section A: Each line M1..M6 runs at most 4 jobs.
- Section B + G: Clearances follow Section B. Section G waives Section F's
  provisional restriction, so J7 IS cleared for M1 as well as M4 (overriding
  the stale data snapshot which omitted M1 for J7).
- Section C: Separations - (J12,J8), (J13,J15), (J12,J3), (J12,J4), (J14,J18).
- Section D: Strict tier precedence - (J2<J12), (J13<J15), (J8<J14), (J8<J4).
- Section E: Guidance only (NOT enforced).
- Section E2: Line M2 must run EXACTLY 3 jobs.
- Target objective: <= 37.
"""
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

INSTANCE = "FG-71802AF68D"

MACHINES = ["M1", "M2", "M3", "M4", "M5", "M6"]
TIER = {m: idx + 1 for idx, m in enumerate(MACHINES)}
JOBS = [f"J{i}" for i in range(1, 19)]
CAPACITY = 4
EXACT_LINE = ("M2", 3)
OBJECTIVE_TARGET = 37

COST = {
    "J1":  {"M1": 1,  "M2": 10, "M3": 10, "M4": 8,  "M5": 13, "M6": 12},
    "J2":  {"M1": 13, "M2": 13, "M3": 12, "M4": 7,  "M5": 3,  "M6": 13},
    "J3":  {"M1": 1,  "M2": 7,  "M3": 8,  "M4": 10, "M5": 13, "M6": 12},
    "J4":  {"M1": 13, "M2": 7,  "M3": 3,  "M4": 10, "M5": 13, "M6": 8},
    "J5":  {"M1": 7,  "M2": 8,  "M3": 9,  "M4": 11, "M5": 3,  "M6": 13},
    "J6":  {"M1": 8,  "M2": 1,  "M3": 12, "M4": 11, "M5": 11, "M6": 12},
    "J7":  {"M1": 1,  "M2": 7,  "M3": 7,  "M4": 11, "M5": 8,  "M6": 9},
    "J8":  {"M1": 13, "M2": 2,  "M3": 9,  "M4": 9,  "M5": 11, "M6": 12},
    "J9":  {"M1": 13, "M2": 9,  "M3": 3,  "M4": 11, "M5": 8,  "M6": 9},
    "J10": {"M1": 13, "M2": 9,  "M3": 13, "M4": 3,  "M5": 11, "M6": 8},
    "J11": {"M1": 9,  "M2": 10, "M3": 8,  "M4": 7,  "M5": 12, "M6": 2},
    "J12": {"M1": 12, "M2": 13, "M3": 12, "M4": 11, "M5": 8,  "M6": 3},
    "J13": {"M1": 1,  "M2": 11, "M3": 10, "M4": 13, "M5": 11, "M6": 13},
    "J14": {"M1": 10, "M2": 9,  "M3": 11, "M4": 8,  "M5": 2,  "M6": 12},
    "J15": {"M1": 1,  "M2": 7,  "M3": 12, "M4": 2,  "M5": 11, "M6": 8},
    "J16": {"M1": 11, "M2": 2,  "M3": 8,  "M4": 8,  "M5": 12, "M6": 9},
    "J17": {"M1": 7,  "M2": 8,  "M3": 12, "M4": 1,  "M5": 7,  "M6": 12},
    "J18": {"M1": 7,  "M2": 9,  "M3": 3,  "M4": 10, "M5": 9,  "M6": 13},
}

# Reconciled Section B + Section G (J7 includes M1)
ELIGIBLE = {
    "J1":  ["M1", "M2", "M3"],
    "J2":  ["M3", "M5"],
    "J3":  ["M1", "M3", "M5", "M6"],
    "J4":  ["M3", "M5"],
    "J5":  ["M1", "M2", "M4", "M5"],
    "J6":  ["M1", "M2", "M3", "M5"],
    "J7":  ["M1", "M4"],  # Section G waives Section F
    "J8":  ["M2", "M3", "M4", "M5"],
    "J9":  ["M2", "M3"],
    "J10": ["M4", "M6"],
    "J11": ["M3", "M4", "M5", "M6"],
    "J12": ["M3", "M6"],
    "J13": ["M1", "M2", "M5", "M6"],
    "J14": ["M2", "M3", "M5", "M6"],
    "J15": ["M1", "M4", "M5"],
    "J16": ["M2", "M3", "M5"],
    "J17": ["M4", "M5"],
    "J18": ["M2", "M3", "M6"],
}

CONFLICTS = [
    ("J12", "J8"),
    ("J13", "J15"),
    ("J12", "J3"),
    ("J12", "J4"),
    ("J14", "J18"),
]

PRECEDENCE = [
    ("J2", "J12"),
    ("J13", "J15"),
    ("J8", "J14"),
    ("J8", "J4"),
]


def solve():
    nj = len(JOBS)
    nm = len(MACHINES)
    nvars = nj * nm

    def idx(j, m):
        return j * nm + m

    # Minimize total running cost
    c = np.zeros(nvars)
    ub = np.ones(nvars)
    for j_i, j in enumerate(JOBS):
        for m_i, m in enumerate(MACHINES):
            c[idx(j_i, m_i)] = COST[j][m]
            if m not in ELIGIBLE[j]:
                ub[idx(j_i, m_i)] = 0.0

    rows = []
    lb_c = []
    ub_c = []

    # Each job assigned to exactly one line
    for j_i in range(nj):
        row = np.zeros(nvars)
        for m_i in range(nm):
            row[idx(j_i, m_i)] = 1.0
        rows.append(row)
        lb_c.append(1.0)
        ub_c.append(1.0)

    # Section A: capacity <= 4 per line; Section E2: M2 == 3
    for m_i, m in enumerate(MACHINES):
        row = np.zeros(nvars)
        for j_i in range(nj):
            row[idx(j_i, m_i)] = 1.0
        rows.append(row)
        if m == EXACT_LINE[0]:
            lb_c.append(float(EXACT_LINE[1]))
            ub_c.append(float(EXACT_LINE[1]))
        else:
            lb_c.append(0.0)
            ub_c.append(float(CAPACITY))

    # Section C: separations (cannot share same line)
    for ja, jb in CONFLICTS:
        ia, ib = JOBS.index(ja), JOBS.index(jb)
        for m_i in range(nm):
            row = np.zeros(nvars)
            row[idx(ia, m_i)] = 1.0
            row[idx(ib, m_i)] = 1.0
            rows.append(row)
            lb_c.append(0.0)
            ub_c.append(1.0)

    # Section D: tier(ja) < tier(jb)
    for ja, jb in PRECEDENCE:
        ia, ib = JOBS.index(ja), JOBS.index(jb)
        row = np.zeros(nvars)
        for m_i, m in enumerate(MACHINES):
            row[idx(ia, m_i)] = TIER[m]
            row[idx(ib, m_i)] = -TIER[m]
        rows.append(row)
        lb_c.append(-np.inf)
        ub_c.append(-1.0)

    A = np.array(rows)
    res = milp(
        c=c,
        integrality=np.ones(nvars),
        bounds=Bounds(np.zeros(nvars), ub),
        constraints=LinearConstraint(A, lb_c, ub_c),
    )
    if not res.success:
        raise RuntimeError(f"Solver failed: {res.message}")

    assignment = {}
    for j_i, j in enumerate(JOBS):
        for m_i, m in enumerate(MACHINES):
            if res.x[idx(j_i, m_i)] > 0.5:
                assignment[j] = m
                break

    objective = sum(COST[j][assignment[j]] for j in JOBS)

    # Independent verification
    assert set(assignment.keys()) == set(JOBS)
    counts = {m: 0 for m in MACHINES}
    for j, m in assignment.items():
        assert m in ELIGIBLE[j], f"Ineligible: {j} -> {m}"
        counts[m] += 1
    for m, cnt in counts.items():
        assert cnt <= CAPACITY, f"Capacity exceeded on {m}: {cnt}"
    assert counts[EXACT_LINE[0]] == EXACT_LINE[1], f"Exact rule failed: {counts}"
    for ja, jb in CONFLICTS:
        assert assignment[ja] != assignment[jb], f"Conflict: {ja},{jb}"
    for ja, jb in PRECEDENCE:
        assert TIER[assignment[ja]] < TIER[assignment[jb]], f"Precedence: {ja},{jb}"
    assert objective <= OBJECTIVE_TARGET, f"Objective {objective} > {OBJECTIVE_TARGET}"

    print(json.dumps({
        "instance": INSTANCE,
        "assignment": assignment,
        "objective": objective,
        "line_counts": counts,
    }, indent=2))


if __name__ == "__main__":
    solve()
