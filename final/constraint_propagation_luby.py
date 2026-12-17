"""Constraint propagation with randomised restarts (Luby sequence).

Idea
    Model the roster as a CSP over N*D variables with domains {M,A,E,R,B}.
    Search day by day; before branching on a day, run a fixpoint propagation
    loop that repeatedly (a) prunes each nurse's domain from the transition
    rule, the leave marks, the budget K and the 5-in-a-row rule, and (b) does
    a counting / Hall-style check that the day's exact quotas m, a, e can still
    be met by the surviving domains.  Any domain wipe-out fails the day early.

    Because a wrong early decision is expensive and the search is not
    systematic over nurse orderings, the whole search restarts on a Luby
    schedule with a reshuffled nurse order and a fresh RNG.  Restarts are what
    makes this robust on the instances where a fixed ordering thrashes.

Completeness
    Within one restart the day-level search is exhaustive over the quota
    splits it enumerates, but the restart cap means a failure to find a roster
    is not a proof of infeasibility.  Infeasibility is therefore only ever
    reported from the sound analytic pre-checks.
"""

import csv
import itertools
import json
import math
import random
import sys
import time

sys.setrecursionlimit(100000)

BIT_M, BIT_A, BIT_E, BIT_B, BIT_R = 1, 2, 4, 8, 16
BIT = {"M": BIT_M, "A": BIT_A, "E": BIT_E, "B": BIT_B, "R": BIT_R}
COST = {"M": 1, "A": 1, "E": 1, "R": 0, "B": 2}
ALLOWED_AFTER = {
    "":  ("M", "A", "E", "R", "B"),
    "R": ("M", "A", "E", "R", "B"),
    "M": ("A", "E", "R"),
    "A": ("M", "A", "E", "R", "B"),
    "E": ("A", "E", "R"),
    "B": ("E", "R"),
}
ALLOWED_MASK = {k: sum(BIT[s] for s in v) for k, v in ALLOWED_AFTER.items()}
MAX_CONSECUTIVE = 5   # H5: at most 5 worked days in a row


class Instance:
    """A parsed problem instance plus precomputed leave and horizon tables."""

    __slots__ = ("N", "D", "Ns", "Ng", "m", "a", "e", "T", "days", "K", "leaves",
                 "on_leave", "is_surg_day", "surg_from", "workable_from", "b_indep_from")

    def __init__(self, N, D, Ns, Ng, m, a, e, T, days, K, leaves):
        self.N, self.D, self.Ns, self.Ng = N, D, Ns, Ng
        self.m, self.a, self.e = m, a, e
        self.T, self.days, self.K, self.leaves = T, days, K, leaves

        self.on_leave = [[leaves[i * D + d] == "L" for d in range(D)] for i in range(N)]
        self.is_surg_day = [days[d] == "S" for d in range(D)]

        self.surg_from = [0] * (D + 1)
        for d in range(D - 1, -1, -1):
            self.surg_from[d] = self.surg_from[d + 1] + (1 if self.is_surg_day[d] else 0)

        self.workable_from = [[0] * (D + 1) for _ in range(N)]
        for i in range(N):
            wf, ol = self.workable_from[i], self.on_leave[i]
            for d in range(D - 1, -1, -1):
                wf[d] = wf[d + 1] + (0 if ol[d] else 1)

        self.b_indep_from = [[0] * (D + 2) for _ in range(N)]
        for i in range(Ns):
            bi, ol = self.b_indep_from[i], self.on_leave[i]
            for d in range(D - 1, -1, -1):
                if self.is_surg_day[d] and not ol[d]:
                    bi[d] = max(bi[d + 1], 1 + bi[d + 2])
                else:
                    bi[d] = bi[d + 1]

    @property
    def daily_demand(self):
        return self.m + self.a + self.e


def parse_input(path):
    with open(path, "r", newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    return Instance(
        N=int(row["N"]), D=int(row["D"]), Ns=int(row["N_s"]), Ng=int(row["N_g"]),
        m=int(row["m"]), a=int(row["a"]), e=int(row["e"]), T=float(row["T"]),
        days=row["days"], K=int(row["K"]), leaves=row["leaves"])


def infeasible_reason(inst):
    """Cheap necessary conditions; returns a reason string or None."""
    N, D, Ns, K = inst.N, inst.D, inst.Ns, inst.K
    m, a, e = inst.m, inst.a, inst.e
    demand = inst.daily_demand

    if D == 0:
        return None
    if m + a + e > 0 and N == 0:
        return "no nurses available at all"
    if D >= 2 and 2 * m + e > N:
        return "morning/evening transition capacity exceeded"

    for d in range(D):
        if inst.is_surg_day[d]:
            if Ns == 0:
                return "surgical day with no surgical nurses"
            if m == 0 or a == 0:
                return "surgical day requires a B shift but m or a is zero"
            if not any(not inst.on_leave[i][d] for i in range(Ns)):
                return f"every surgical nurse is on leave on surgical day {d}"

    for d in range(D):
        free = sum(1 for i in range(N) if not inst.on_leave[i][d])
        free_surg = sum(1 for i in range(Ns) if not inst.on_leave[i][d])
        bonus = min(free_surg, min(m, a)) if inst.is_surg_day[d] else 0
        if free + bonus < demand:
            return f"day {d} has too few available nurses"

    need = D * demand
    rest_cap = D - D // 6
    n_surg = inst.surg_from[0]
    base_cap = 0
    extra_b = 0
    for i in range(N):
        day_i = min(inst.workable_from[i][0], rest_cap)
        c_i = min(K, day_i)
        base_cap += c_i
        if n_surg and i < Ns:
            b_i = min(K // 2, day_i, inst.b_indep_from[i][0])
            extra_b += max(0, min(K, day_i + b_i) - c_i)
    cap = base_cap + (min(extra_b, n_surg * min(m, a)) if n_surg else 0)
    if cap < need:
        return "total nurse capacity below total demand"

    n_surg = inst.surg_from[0]
    if n_surg:
        b_cap = sum(min(K // 2, inst.b_indep_from[i][0]) for i in range(Ns))
        if b_cap < n_surg:
            return "not enough surgical B capacity for all surgical days"

    if D >= 6:
        win_need = 6 * demand
        for w in range(D - 5):
            s_w = inst.surg_from[w] - inst.surg_from[w + 6]
            if s_w == 0 and 5 * N < win_need:
                return f"window {w}..{w + 5} exceeds 5-of-6 rule without surgical days"
            base_w = extra_w = 0
            for i in range(N):
                ol = inst.on_leave[i]
                wk_i = inst.workable_from[i][w] - inst.workable_from[i][w + 6]
                u_i = min(5, wk_i)
                c_i = min(K, u_i)
                base_w += c_i
                if s_w and i < Ns:
                    indep_w, last_b = 0, w - 2
                    for dd in range(w, w + 6):
                        if inst.is_surg_day[dd] and not ol[dd] and dd - last_b >= 2:
                            indep_w += 1
                            last_b = dd
                    b_w = min(K // 2, indep_w, u_i)
                    extra_w += max(0, min(K, u_i + b_w) - c_i)
            if base_w + (min(extra_w, s_w * min(m, a)) if s_w else 0) < win_need:
                return f"window {w}..{w + 5} capacity below 6-day demand"
    return None


def empty_output(path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({}, fh)


def write_roster(grid, path):
    """grid[i][d] -> the JSON object the verifier expects."""
    solution = {}
    for i, row in enumerate(grid):
        for d, code in enumerate(row):
            solution[f"N{i}_{d}"] = code
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(solution, fh, indent=1)
    return solution


POPCOUNT = [bin(i).count("1") for i in range(32)]


def luby(i):
    """Term i (0-indexed) of the Luby restart sequence 1,1,2,1,1,2,4,1,1,2,...

    Luby, Sinclair and Zuckerman (1993):
        t_k = 2^(j-1)                 when k = 2^j - 1
        t_k = t_(k - 2^(j-1) + 1)     when 2^(j-1) <= k < 2^j - 1
    Iterative so it costs nothing and cannot blow the stack."""
    k = i + 1
    while True:
        j = k.bit_length()
        if k == (1 << j) - 1:
            return 1 << (j - 1)
        k = k - (1 << (j - 1)) + 1


class Solver:
    def __init__(self, inst, deadline, seed):
        self.inst = inst
        self.deadline = deadline
        self.rng = random.Random(seed)
        N, D = inst.N, inst.D
        self.grid = [["R"] * D for _ in range(N)]
        self.worked = [0] * N          # budget units spent (B counts 2)
        self.streak = [0] * N          # consecutive worked days ending yesterday
        self.prev = [""] * N
        self.ticks = 0
        self.budget_ticks = 0
        # Nogood cache: day-entry states already proven to lead nowhere.
        # The state that matters is, per nurse, (budget left, streak, prev
        # code) - two searches reaching the same tuple have identical futures.
        self.nogood = set()
        # True while the current subtree has enumerated rather than sampled
        self.exhaustive = True
        self.proved_infeasible = False

    # ---- domain construction -------------------------------------------------
    def base_mask(self, n, d):
        """Codes nurse n could legally take on day d given history alone."""
        inst = self.inst
        if inst.on_leave[n][d]:
            return BIT_R
        if self.streak[n] >= MAX_CONSECUTIVE:
            return BIT_R
        left = inst.K - self.worked[n]
        if left <= 0:
            return BIT_R
        mask = ALLOWED_MASK[self.prev[n]]
        if left < 2 or n >= inst.Ns or not inst.is_surg_day[d]:
            mask &= ~BIT_B
        return mask | BIT_R

    def propagate(self, d, masks, need_m, need_a, need_e, need_b):
        """Counting check: can the surviving domains still hit the quotas?

        Returns False when the day is provably unsatisfiable.  This is the
        Hall-style bound - for each shift we count how many nurses can still
        take it, and we also bound the total number of duty slots available."""
        cap_m = cap_a = cap_e = cap_b = cap_mab = 0
        duty = 0
        for n in range(self.inst.N):
            mk = masks[n]
            if mk & BIT_M:
                cap_m += 1
            if mk & BIT_A:
                cap_a += 1
            if mk & BIT_E:
                cap_e += 1
            if mk & BIT_B:
                cap_b += 1
            if mk & (BIT_M | BIT_A | BIT_B):
                cap_mab += 1
            if mk & ~BIT_R:
                duty += 1
        # a B covers one M and one A simultaneously
        if (cap_m + cap_b < need_m or cap_a + cap_b < need_a or cap_e < need_e
                or need_b > cap_b or cap_mab < need_m + need_a - need_b):
            return False
        # every duty slot needs a distinct nurse (each B occupies one nurse for two)
        if duty < need_m + need_a + need_e - min(need_b, min(need_m, need_a)):
            return False
        return True

    def lookahead_ok(self, d):
        """Global capacity bound over the days still to be rostered."""
        inst = self.inst
        nxt = d + 1
        if nxt >= inst.D:
            return True
        rem_days = inst.D - nxt
        remaining = rem_days * inst.daily_demand
        rest_cap = rem_days - rem_days // 6

        cap = 0
        extra = 0
        n_surg_days = inst.surg_from[nxt]
        for i in range(inst.N):
            spare = inst.K - self.worked[i]
            day_i = min(inst.workable_from[i][nxt], rest_cap)
            base_i = min(spare, day_i)
            cap += base_i
            if n_surg_days and i < inst.Ns:
                b_i = min(spare // 2, day_i, inst.b_indep_from[i][nxt])
                extra += max(0, min(spare, day_i + b_i) - base_i)
        if n_surg_days:
            cap += min(extra, n_surg_days * min(inst.m, inst.a))
        if cap < remaining:
            return False

        if n_surg_days:
            bcap = sum(min((inst.K - self.worked[i]) // 2, inst.b_indep_from[i][nxt])
                       for i in range(inst.Ns))
            if bcap < n_surg_days:
                return False
        return True

    # ---- search --------------------------------------------------------------
    def state_key(self, d):
        """A canonical signature of the state entering day d.

        Two nurses are interchangeable from here on when they agree on
        (budget left, current streak, yesterday's code) AND on their whole
        future leave pattern and surgical status.  Sorting the per-nurse
        tuples inside each class therefore collapses that permutation
        symmetry, which is what makes the nogood cache small enough to pay
        for itself - without it the same day is re-refuted once per ordering."""
        inst = self.inst
        surg, gen = [], []
        for n in range(inst.N):
            sig = (inst.K - self.worked[n], self.streak[n], self.prev[n],
                   inst.leaves[n * inst.D + d:(n + 1) * inst.D])
            (surg if n < inst.Ns else gen).append(sig)
        surg.sort()
        gen.sort()
        return (d, tuple(surg), tuple(gen))

    def solve_day(self, d, order):
        if time.time() > self.deadline:
            raise TimeoutError
        self.budget_ticks += 1
        if self.budget_ticks > self.tick_cap:
            raise RestartSignal
        inst = self.inst
        if d == inst.D:
            return True

        key = self.state_key(d)
        if key in self.nogood:
            return False

        masks = [self.base_mask(n, d) for n in range(inst.N)]
        duty = sum(1 for n in range(inst.N) if masks[n] & ~BIT_R)
        # how many B shifts to place today: enough to cover demand with available nurses
        if inst.is_surg_day[d]:
            lo = max(1, inst.daily_demand - duty)
            hi = min(inst.m, inst.a, sum(1 for n in range(inst.N) if masks[n] & BIT_B))
        else:
            lo = hi = 0
            if duty < inst.daily_demand:
                return False
        if hi < lo:
            return False

        nbs = list(range(lo, hi + 1))
        if inst.is_surg_day[d] and inst.daily_demand * 6 > inst.N * 5:
            min_h5 = max(lo, inst.daily_demand - (inst.N * 5) // 6)
            target_nb = min(hi, max(min_h5, (min_h5 + hi + 1) // 2))
            nbs.sort(key=lambda b: (0 if b >= min_h5 else 1, abs(b - target_nb), -b))

        saved_exhaustive = self.exhaustive
        self.exhaustive = True
        for nb in nbs:
            if not self.propagate(d, masks, inst.m, inst.a, inst.e, nb):
                continue
            if self.assign(d, order, 0, inst.m - nb, inst.a - nb, inst.e, nb, masks):
                self.exhaustive = saved_exhaustive
                return True
        # Only a search that actually enumerated every option proves this state
        # dead.  When any group was sampled rather than enumerated, "no luck"
        # is not "impossible", and caching it would lose real solutions.
        if self.exhaustive:
            self.nogood.add(key)
        self.exhaustive = saved_exhaustive and self.exhaustive
        return False

    def assign(self, d, order, idx, rem_m, rem_a, rem_e, rem_b, masks):
        """Fill day d by choosing, for each quota in turn, which nurses take it.

        Branching on a whole shift group at once (rather than nurse by nurse)
        collapses the permutation symmetry between interchangeable nurses: the
        order within a group never matters, only the set does.  Nurses are
        offered least-loaded first so the roster stays balanced, and only a
        bounded number of alternative sets is tried per group, which is what
        keeps the branching factor sane at N=50."""
        inst = self.inst
        if time.time() > self.deadline:
            raise TimeoutError
        self.budget_ticks += 1
        if self.budget_ticks > self.tick_cap:
            raise RestartSignal

        quotas = (("B", rem_b, BIT_B), ("M", rem_m, BIT_M),
                  ("A", rem_a, BIT_A), ("E", rem_e, BIT_E))
        # pick the quota with the least slack (fail-first / MRV over groups)
        target = None
        best_slack = None
        m_pool_len = 0
        for code, need, bit in quotas:
            if need <= 0:
                continue
            pool = [n for n in order
                    if masks[n] & bit and self.grid[n][d] == "R"
                    and self.worked[n] + COST[code] <= inst.K]
            if code == "M":
                m_pool_len = len(pool)
            if code == "E" and (rem_b > 0 or rem_m > 0 or rem_a > 0):
                continue
            if len(pool) < need:
                return False
            slack = len(pool) - need
            if best_slack is None or slack < best_slack:
                best_slack, target = slack, (code, need, pool)

        if target is None:
            # every quota met - close the day off
            if not self.lookahead_ok(d):
                return False
            saved_streak = self.streak[:]
            saved_prev = self.prev[:]
            for n in range(inst.N):
                code = self.grid[n][d]
                self.streak[n] = 0 if code == "R" else self.streak[n] + 1
                self.prev[n] = code
            if self.solve_day(d + 1, order):
                return True
            self.streak[:] = saved_streak
            self.prev[:] = saved_prev
            return False

        code, need, pool = target
        cost = COST[code]
        next_is_s = d + 1 < inst.D and inst.is_surg_day[d + 1]
        save_m = (code == "A" and rem_m > 0 and m_pool_len - need < rem_m + self.alt_width)
        pool.sort(key=lambda n: (
            1 if (save_m and (masks[n] & BIT_M)) else 0,
            1 if (next_is_s and n < inst.Ns and not inst.on_leave[n][d + 1]
                  and self.worked[n] + cost + 2 <= inst.K
                  and (code != "A" or self.streak[n] >= 4)) else 0,
            self.worked[n],
            self.streak[n],
            self.jitter[n],
        ))

        # Candidate sets: the greedy (least loaded) set first, then randomised
        # draws from a widened prefix of the pool.  Sampling rather than
        # enumerating C(|pool|, need) is what keeps this tractable at N=50,
        # and the restart loop supplies the diversity a systematic search
        # would have given.
        window = min(len(pool), need + self.alt_width)
        n_subsets = math.comb(len(pool), need) if need <= len(pool) else 0
        if n_subsets <= self.exhaustive_cap:
            # Small pool: enumerate every subset.  Tight little instances are
            # solved (or genuinely refuted) here rather than by luck.
            candidates = list(itertools.combinations(pool, need))
        else:
            self.exhaustive = False
            seen = set()
            candidates = []
            greedy = tuple(pool[:need])
            candidates.append(greedy)
            seen.add(greedy)
            tries = 0
            while len(candidates) < self.set_samples and tries < self.set_samples * 4:
                tries += 1
                pick = tuple(sorted(self.rng.sample(pool[:window], need)))
                if pick not in seen:
                    seen.add(pick)
                    candidates.append(pick)

        for chosen in candidates:
            for n in chosen:
                self.grid[n][d] = code
                self.worked[n] += cost
            if self.assign(d, order, idx,
                           rem_m - (need if code == "M" else 0),
                           rem_a - (need if code == "A" else 0),
                           rem_e - (need if code == "E" else 0),
                           rem_b - (need if code == "B" else 0), masks):
                return True
            for n in chosen:
                self.grid[n][d] = "R"
                self.worked[n] -= cost
        return False

    def attempt(self, tick_cap):
        """One restart. Returns the grid, or None if it hit the node cap."""
        inst = self.inst
        self.tick_cap = tick_cap
        self.budget_ticks = 0
        self.grid = [["R"] * inst.D for _ in range(inst.N)]
        self.worked = [0] * inst.N
        self.streak = [0] * inst.N
        self.prev = [""] * inst.N
        order = list(range(inst.N))
        self.rng.shuffle(order)
        # per-restart tie-break noise, so restarts explore different sets
        self.jitter = [self.rng.random() for _ in range(inst.N)]
        self.alt_width = 2 + self.rng.randrange(6)
        self.set_samples = 3 + self.rng.randrange(4)
        # enumerate subsets outright while that is cheap
        self.exhaustive_cap = 120
        self.exhaustive = True
        self.proved_infeasible = False
        try:
            if self.solve_day(0, order):
                return self.grid
            if self.exhaustive:
                self.proved_infeasible = True
        except RestartSignal:
            return None
        return None


class RestartSignal(Exception):
    pass


def main():
    if len(sys.argv) < 3:
        print("usage: constraint_propagation_luby.py <input_csv_path> <output_json_path>")
        return 1
    inp, outp = sys.argv[1], sys.argv[2]
    inst = parse_input(inp)
    start = time.time()
    deadline = start + max(0.01, inst.T - min(0.5, max(0.05, 0.1 * inst.T)))

    reason = infeasible_reason(inst)
    if reason is not None:
        empty_output(outp)
        return 0

    solver = Solver(inst, deadline, seed=0xC0FFEE)
    unit = 4000 + 40 * inst.N * inst.D      # nodes in one Luby unit
    i = 0
    try:
        while time.time() < deadline:
            grid = solver.attempt(luby(i) * unit)
            if grid is not None:
                write_roster(grid, outp)
                return 0
            if solver.proved_infeasible:
                break
            i += 1
    except TimeoutError:
        pass
    empty_output(outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
