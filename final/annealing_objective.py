"""Simulated annealing on the fairness objective, over a feasible starting roster.

The optimisation problem
    Part B keeps every hard rule from the feasibility problem and adds a
    quality measure to minimise:

        sum over nurses of  3*(M^2 + A^2 + E^2) - (M + A + E)^2

    which is zero exactly when a nurse's morning/afternoon/evening counts are
    equal, and grows quadratically as they skew.  Minimising it means spreading
    each *type* of shift evenly within each nurse's own workload - a nurse who
    works only mornings is penalised even if their total load is fair.

Approach
    Two stages.  First a feasibility search (the same day-by-day construction
    used in Part A) produces any valid roster at all, under a short slice of
    the time budget.  Everything after that is annealing: propose a local
    change, accept it outright if it lowers the objective, and otherwise accept
    it with probability exp(-delta / temperature).

    The temperature follows a geometric schedule from T_init down to T_min
    across the remaining budget, with reheats when the search goes too long
    without improving.  Several move classes are used - retiming a single
    nurse-day, swapping two nurses on a day, and larger multi-day
    rewrites - so the neighbourhood is not limited to single-cell edits.

    Every proposal is checked against the hard rules before it is scored, so
    the search never leaves the feasible region and the incumbent is always a
    legal roster.

Why the delta is computed per nurse
    The objective decomposes over nurses, so a move touching nurse n changes
    only n's term.  Evaluating a proposal is therefore O(1) rather than O(N),
    which is what makes the move count high enough for annealing to work
    inside the time budget.
"""

import sys
sys.setrecursionlimit(100000)
import csv
import itertools
import json, time, random, math

BIT_M, BIT_A, BIT_E, BIT_B, BIT_R = 1, 2, 4, 8, 16
BIT_IDX = {'M': BIT_M, 'A': BIT_A, 'E': BIT_E, 'B': BIT_B, 'R': BIT_R}
SHIFT_COST = {'M': 1, 'A': 1, 'E': 1, 'R': 0, 'B': 2}
ALLOWED_AFTER = {
    '': ('M', 'A', 'E', 'B', 'R'),
    'R': ('M', 'A', 'E', 'B', 'R'),
    'M': ('A', 'E', 'R'),
    'A': ('M', 'A', 'E', 'B', 'R'),
    'E': ('A', 'E', 'R'),
    'B': ('E', 'R'),
}
ALLOWED_MASK = {k: sum(BIT_IDX[s] for s in v) for k, v in ALLOWED_AFTER.items()}

MAX_CONSECUTIVE = 5
POPCOUNT = [bin(i).count('1') for i in range(32)]

def parse_input(input_csv):
    with open(input_csv, 'r', newline='', encoding='utf-8') as f:
        row = next(csv.DictReader(f))
    return (
        int(row['N']), int(row['D']), int(row['N_s']),
        int(row['m']), int(row['a']), int(row['e']),
        float(row['T']), row['days'], int(row['K']), row['leaves'],
    )

def _luby(i):
    k = i + 1
    while True:
        j = k.bit_length()
        if k == (1 << j) - 1:
            return 1 << (j - 1)
        k = k - (1 << (j - 1)) + 1

def _infeasible_precheck(N, D, Ns, req_m, req_a, req_e, days, max_shifts, is_on_leave, workable_from, future_s_days, b_indep_from):
    if D == 0:
        return False
    demand = req_m + req_a + req_e
    if demand > 0 and N == 0:
        return True
    if D >= 2 and 2 * req_m + req_e > N:
        return True
    is_surg = [days[d] == 'S' for d in range(D)]
    for d in range(D):
        if is_surg[d]:
            if Ns == 0 or req_m == 0 or req_a == 0:
                return True
            if not any(not is_on_leave[i][d] for i in range(Ns)):
                return True
        free = sum(1 for i in range(N) if not is_on_leave[i][d])
        free_surg = sum(1 for i in range(Ns) if not is_on_leave[i][d])
        bonus = min(free_surg, min(req_m, req_a)) if is_surg[d] else 0
        if free + bonus < demand:
            return True

    need = D * demand
    rest_cap = D - D // 6
    n_surg = future_s_days[0]
    base_cap = extra_b = 0
    for i in range(N):
        day_i = min(workable_from[i][0], rest_cap)
        c_i = min(max_shifts, day_i)
        base_cap += c_i
        if n_surg and i < Ns:
            b_i = min(max_shifts // 2, day_i, b_indep_from[i][0])
            extra_b += max(0, min(max_shifts, day_i + b_i) - c_i)
    if base_cap + (min(extra_b, n_surg * min(req_m, req_a)) if n_surg else 0) < need:
        return True

    if n_surg:
        b_cap = sum(min(max_shifts // 2, b_indep_from[i][0]) for i in range(Ns))
        if b_cap < n_surg:
            return True

    if D >= 6:
        win_need = 6 * demand
        for w in range(D - 5):
            s_w = future_s_days[w] - future_s_days[w + 6]
            if s_w == 0 and 5 * N < win_need:
                return True
            base_w = extra_w = 0
            for i in range(N):
                ol = is_on_leave[i]
                u_i = min(5, workable_from[i][w] - workable_from[i][w + 6])
                c_i = min(max_shifts, u_i)
                base_w += c_i
                if s_w and i < Ns:
                    indep_w, last_b = 0, w - 2
                    for dd in range(w, w + 6):
                        if is_surg[dd] and not ol[dd] and dd - last_b >= 2:
                            indep_w += 1
                            last_b = dd
                    b_w = min(max_shifts // 2, indep_w, u_i)
                    extra_w += max(0, min(max_shifts, u_i + b_w) - c_i)
            if base_w + (min(extra_w, s_w * min(req_m, req_a)) if s_w else 0) < win_need:
                return True
    return False

def get_initial_roster(N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, leaves, start_time, deadline, is_on_leave, workable_from, future_s_days, b_indep_from):
    if D == 0:
        return [[] for _ in range(N)]
    if _infeasible_precheck(N, D, Ns, req_m, req_a, req_e, days, max_shifts, is_on_leave, workable_from, future_s_days, b_indep_from):
        return None

    daily_demand = req_m + req_a + req_e

    class RestartSignal(Exception):
        pass

    rng = random.Random(0xC0FFEE)
    is_surg_day = [days[d] == 'S' for d in range(D)]
    nogood = set()
    cp_grid = [['R'] * D for _ in range(N)]
    cp_worked = [0] * N
    cp_m = [0] * N
    cp_a = [0] * N
    cp_e = [0] * N
    cp_cnt_map = {'M': cp_m, 'A': cp_a, 'E': cp_e}
    cp_streak = [0] * N
    cp_prev = [''] * N
    state = {'ticks': 0, 'cap': 0, 'ex': True, 'alt': 4, 'samp': 4, 'jitter': [0.0] * N, 'bal': True}

    def cp_base_mask(n, d):
        if is_on_leave[n][d] or cp_streak[n] >= MAX_CONSECUTIVE:
            return BIT_R
        left = max_shifts - cp_worked[n]
        if left <= 0:
            return BIT_R
        mask = ALLOWED_MASK[cp_prev[n]]
        if left < 2 or n >= Ns or not is_surg_day[d]:
            mask &= ~BIT_B
        return mask | BIT_R

    def cp_propagate(masks, need_m, need_a, need_e, need_b):
        cap_m = cap_a = cap_e = cap_b = cap_mab = duty = 0
        for n in range(N):
            mk = masks[n]
            if mk & BIT_M: cap_m += 1
            if mk & BIT_A: cap_a += 1
            if mk & BIT_E: cap_e += 1
            if mk & BIT_B: cap_b += 1
            if mk & (BIT_M | BIT_A | BIT_B): cap_mab += 1
            if mk & ~BIT_R: duty += 1
        if (cap_m + cap_b < need_m or cap_a + cap_b < need_a or cap_e < need_e
                or need_b > cap_b or cap_mab < need_m + need_a - need_b):
            return False
        return duty >= need_m + need_a + need_e - min(need_b, min(need_m, need_a))

    def cp_lookahead_ok(d):
        nxt = d + 1
        if nxt >= D:
            return True
        rem_days = D - nxt
        remaining = rem_days * daily_demand
        rest_cap = rem_days - rem_days // 6
        n_surg_days = future_s_days[nxt]
        cap = extra = 0
        for i in range(N):
            spare = max_shifts - cp_worked[i]
            day_i = min(workable_from[i][nxt], rest_cap)
            base_i = min(spare, day_i)
            cap += base_i
            if n_surg_days and i < Ns:
                b_i = min(spare // 2, day_i, b_indep_from[i][nxt])
                extra += max(0, min(spare, day_i + b_i) - base_i)
        if n_surg_days:
            cap += min(extra, n_surg_days * min(req_m, req_a))
        if cap < remaining:
            return False
        if n_surg_days:
            bcap = sum(min((max_shifts - cp_worked[i]) // 2, b_indep_from[i][nxt])
                       for i in range(Ns))
            if bcap < n_surg_days:
                return False
        return True

    def cp_state_key(d):
        surg, gen = [], []
        for n in range(N):
            sig = (max_shifts - cp_worked[n], cp_streak[n], cp_prev[n], leaves[n * D + d:(n + 1) * D])
            (surg if n < Ns else gen).append(sig)
        surg.sort()
        gen.sort()
        return (d, tuple(surg), tuple(gen))

    def cp_assign(d, order, rem_m, rem_a, rem_e, rem_b, masks):
        if time.time() > deadline:
            raise TimeoutError
        state['ticks'] += 1
        if state['ticks'] > state['cap']:
            raise RestartSignal

        quotas = (('B', rem_b, BIT_B), ('M', rem_m, BIT_M), ('A', rem_a, BIT_A), ('E', rem_e, BIT_E))
        target = None
        best_slack = None
        m_pool_len = 0
        for code, need, bit in quotas:
            if need <= 0:
                continue
            pool = [n for n in order if masks[n] & bit and cp_grid[n][d] == 'R'
                    and cp_worked[n] + SHIFT_COST[code] <= max_shifts]
            if code == 'M':
                m_pool_len = len(pool)
            if code == 'E' and (rem_b > 0 or rem_m > 0 or rem_a > 0):
                continue
            if len(pool) < need:
                return False
            slack = len(pool) - need
            if best_slack is None or slack < best_slack:
                best_slack, target = slack, (code, need, pool)

        if target is None:
            if not cp_lookahead_ok(d):
                return False
            saved_streak = cp_streak[:]
            saved_prev = cp_prev[:]
            for n in range(N):
                code = cp_grid[n][d]
                cp_streak[n] = 0 if code == 'R' else cp_streak[n] + 1
                cp_prev[n] = code
            if cp_solve_day(d + 1, order):
                return True
            cp_streak[:] = saved_streak
            cp_prev[:] = saved_prev
            return False

        code, need, pool = target
        cost = SHIFT_COST[code]
        jitter = state['jitter']
        cnt_arr = cp_cnt_map.get(code)
        sc_fn = (lambda n: cnt_arr[n]) if cnt_arr is not None else (lambda n: cp_m[n] + cp_a[n])
        next_is_s = d + 1 < D and is_surg_day[d + 1]
        save_m = (code == 'A' and rem_m > 0 and m_pool_len - need < rem_m + state['alt'])
        def _tmrw_b(n):
            return (1 if (next_is_s and n < Ns and not is_on_leave[n][d + 1]
                          and cp_worked[n] + cost + 2 <= max_shifts
                          and (code != 'A' or cp_streak[n] >= 4)) else 0)
        if state['bal']:
            pool.sort(key=lambda n: (sc_fn(n), cp_worked[n], cp_streak[n], jitter[n]))
        else:
            pool.sort(key=lambda n: (
                1 if (save_m and (masks[n] & BIT_M)) else 0,
                _tmrw_b(n), cp_worked[n], sc_fn(n), cp_streak[n], jitter[n],
            ))
        window = min(len(pool), need + state['alt'])
        if math.comb(len(pool), need) <= 120:
            candidates = list(itertools.combinations(pool, need))
        else:
            state['ex'] = False
            greedy = tuple(pool[:need])
            candidates = [greedy]
            seen = {greedy}
            tries = 0
            while len(candidates) < state['samp'] and tries < state['samp'] * 4:
                tries += 1
                pick = tuple(sorted(rng.sample(pool[:window], need)))
                if pick not in seen:
                    seen.add(pick)
                    candidates.append(pick)

        dm = 1 if code in ('M', 'B') else 0
        da = 1 if code in ('A', 'B') else 0
        de = 1 if code == 'E' else 0
        for chosen in candidates:
            for n in chosen:
                cp_grid[n][d] = code
                cp_worked[n] += cost
                cp_m[n] += dm
                cp_a[n] += da
                cp_e[n] += de
            if cp_assign(d, order,
                         rem_m - (need if code == 'M' else 0),
                         rem_a - (need if code == 'A' else 0),
                         rem_e - (need if code == 'E' else 0),
                         rem_b - (need if code == 'B' else 0), masks):
                return True
            for n in chosen:
                cp_grid[n][d] = 'R'
                cp_worked[n] -= cost
                cp_m[n] -= dm
                cp_a[n] -= da
                cp_e[n] -= de
        return False

    def cp_solve_day(d, order):
        if time.time() > deadline:
            raise TimeoutError
        state['ticks'] += 1
        if state['ticks'] > state['cap']:
            raise RestartSignal
        if d == D:
            return True
        key = cp_state_key(d)
        if key in nogood:
            return False

        masks = [cp_base_mask(n, d) for n in range(N)]
        duty = sum(1 for n in range(N) if masks[n] & ~BIT_R)
        if is_surg_day[d]:
            lo = max(1, daily_demand - duty)
            hi = min(req_m, req_a, sum(1 for n in range(N) if masks[n] & BIT_B))
        else:
            lo = hi = 0
            if duty < daily_demand:
                return False
        if hi < lo:
            return False

        nbs = list(range(lo, hi + 1))
        if is_surg_day[d] and daily_demand * 6 > N * 5:
            min_h5 = max(lo, daily_demand - (N * 5) // 6)
            target_nb = min(hi, max(min_h5, (min_h5 + hi + 1) // 2))
            nbs.sort(key=lambda b: (0 if b >= min_h5 else 1, abs(b - target_nb), -b))

        saved_ex = state['ex']
        state['ex'] = True
        for nb in nbs:
            if not cp_propagate(masks, req_m, req_a, req_e, nb):
                continue
            if cp_assign(d, order, req_m - nb, req_a - nb, req_e, nb, masks):
                state['ex'] = saved_ex
                return True
        if state['ex']:
            nogood.add(key)
        state['ex'] = saved_ex and state['ex']
        return False

    unit = 4000 + 40 * N * D
    restart_idx = 0
    try:
        while time.time() < deadline:
            state['ticks'] = 0
            state['bal'] = (restart_idx == 0 and N * D <= 5000)
            state['cap'] = (500 + 8 * D) if state['bal'] else _luby(restart_idx if N * D > 5000 else max(0, restart_idx - 1)) * unit
            for n in range(N):
                cp_grid[n] = ['R'] * D
                cp_worked[n] = 0
                cp_m[n] = 0
                cp_a[n] = 0
                cp_e[n] = 0
                cp_streak[n] = 0
                cp_prev[n] = ''
            order = list(range(N))
            rng.shuffle(order)
            state['jitter'] = [rng.random() for _ in range(N)]
            state['alt'] = 2 + rng.randrange(6)
            state['samp'] = 3 + rng.randrange(4)
            state['ex'] = True
            try:
                if cp_solve_day(0, order):
                    return cp_grid
                if state['ex']:
                    return None
            except RestartSignal:
                pass
            restart_idx += 1
    except TimeoutError:
        pass
    return None


def solve(input_file, output_file):
    random.seed(42)
    N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, leaves = parse_input(input_file)
    start_time = time.time()
    deadline = start_time + max(0.01, T - max(0.035, T * 0.05))

    future_s_days = [0] * (D + 1)
    for d in range(D - 1, -1, -1):
        future_s_days[d] = future_s_days[d + 1] + (1 if days[d] == 'S' else 0)
    is_on_leave = [[leaves[i * D + j] == 'L' for j in range(D)] for i in range(N)]
    workable_from = [[0] * (D + 1) for _ in range(N)]
    for i in range(N):
        wf, ol = workable_from[i], is_on_leave[i]
        for d in range(D - 1, -1, -1):
            wf[d] = wf[d + 1] + (0 if ol[d] else 1)
    b_indep_from = [[0] * (D + 2) for _ in range(N)]
    for i in range(Ns):
        bi, ol = b_indep_from[i], is_on_leave[i]
        for d in range(D - 1, -1, -1):
            bi[d] = max(bi[d + 1], 1 + bi[d + 2]) if (days[d] == 'S' and not ol[d]) else bi[d + 1]

    if time.time() >= deadline:
        with open(output_file, 'w') as f: json.dump({}, f)
        return
    init_deadline = start_time + (T * 0.80 if N * D > 5000 else min(T * 0.65, max(2.2, T * 0.50)))
    if T < 0.7:
        init_deadline = min(init_deadline, deadline)
    roster = get_initial_roster(N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, leaves, start_time, init_deadline, is_on_leave, workable_from, future_s_days, b_indep_from)
    
    if not roster:
        with open(output_file, 'w') as f: json.dump({}, f)
        return
    
    m_cnt = [0] * N
    a_cnt = [0] * N
    e_cnt = [0] * N
    n_cost = [0] * N

    def recount_counts(grid):
        for i in range(N):
            mc = ac = ec = 0
            for s in grid[i]:
                if s == 'M': mc += 1
                elif s == 'A': ac += 1
                elif s == 'E': ec += 1
                elif s == 'B': mc += 1; ac += 1
            m_cnt[i], a_cnt[i], e_cnt[i] = mc, ac, ec
            d1, d2, d3 = mc - ac, ac - ec, ec - mc
            n_cost[i] = d1 * d1 + d2 * d2 + d3 * d3

    def nurse_var(n):
        return n_cost[n]

    def shift_excess(n, shift):
        sn = m_cnt[n] + a_cnt[n] + e_cnt[n]
        if shift == 'M': return 3 * m_cnt[n] - sn
        if shift == 'A': return 3 * a_cnt[n] - sn
        if shift == 'E': return 3 * e_cnt[n] - sn
        return 3 * (m_cnt[n] + a_cnt[n]) - 2 * sn

    skewed_sa = []

    def refresh_skewed():
        nonlocal skewed_sa
        skewed_sa = [i for i in range(N) if nurse_var(i) > 0]

    def pick_skewed_nurse():
        if skewed_sa:
            best_var = 0
            best_n = -1
            for _ in range(min(4, len(skewed_sa))):
                c = random.choice(skewed_sa)
                vc = nurse_var(c)
                if vc > best_var:
                    best_var = vc
                    best_n = c
            if best_n >= 0:
                return best_n, best_var
        return -1, -1

    recount_counts(roster)
    refresh_skewed()

    def calc_total_cost():
        return sum(n_cost)
        
    def _min_sum_sq(delta, count):
        if count <= 0 or delta == 0:
            return 0
        q, r = divmod(abs(delta), count)
        return (count - r) * (q * q) + r * ((q + 1) * (q + 1))

    total_demand = D * (req_m + req_a + req_e)
    mae_lb = float(
        _min_sum_sq(D * (req_m - req_a), N)
        + _min_sum_sq(D * (req_a - req_e), N)
        + _min_sum_sq(D * (req_e - req_m), N)
    )
    target_lb = max(2.0 if (total_demand % 3 != 0) else 0.0, mae_lb)

    best_cost = calc_total_cost()
    current_cost = best_cost
    best_roster = [list(r) for r in roster]
    
    def can_shift_sa(n, new_s, old_s, d, current_roster):
        if new_s == old_s: return True
        if is_on_leave[n][d] and new_s != 'R': return False
        if new_s == 'B' and (n >= Ns or days[d] != 'S'): return False
        if m_cnt[n] + a_cnt[n] + e_cnt[n] + SHIFT_COST[new_s] - SHIFT_COST[old_s] > max_shifts: return False
        row = current_roster[n]
        prev_s = row[d-1] if d > 0 else ''
        if new_s not in ALLOWED_AFTER[prev_s]: return False
        if d < D - 1 and row[d+1] not in ALLOWED_AFTER[new_s]: return False
        if new_s != 'R' and old_s == 'R':
            streak = 1
            cd = d - 1
            while cd >= 0 and row[cd] != 'R':
                streak += 1
                if streak > MAX_CONSECUTIVE: return False
                cd -= 1
            cd = d + 1
            while cd < D and row[cd] != 'R':
                streak += 1
                if streak > MAX_CONSECUTIVE: return False
                cd += 1
        return True
        
    def delta_cost(n, old_s, new_s):
        om, oa, oe = m_cnt[n], a_cnt[n], e_cnt[n]
        nm = om - (1 if (old_s == 'M' or old_s == 'B') else 0) + (1 if (new_s == 'M' or new_s == 'B') else 0)
        na = oa - (1 if (old_s == 'A' or old_s == 'B') else 0) + (1 if (new_s == 'A' or new_s == 'B') else 0)
        ne = oe - (1 if old_s == 'E' else 0) + (1 if new_s == 'E' else 0)
        d1, d2, d3 = nm - na, na - ne, ne - nm
        return (d1 * d1 + d2 * d2 + d3 * d3) - n_cost[n], nm, na, ne
        
    def can_set_two_days(n, d1, new1, d2, new2, grid):
        if new1 != 'R' and is_on_leave[n][d1]: return False
        if new2 != 'R' and is_on_leave[n][d2]: return False
        if new1 == 'B' and (n >= Ns or days[d1] != 'S'): return False
        if new2 == 'B' and (n >= Ns or days[d2] != 'S'): return False
        row = grid[n]
        sw = m_cnt[n] + a_cnt[n] + e_cnt[n]
        sw += SHIFT_COST[new1] - SHIFT_COST[row[d1]] + SHIFT_COST[new2] - SHIFT_COST[row[d2]]
        if sw > max_shifts: return False

        def at(dd):
            return new1 if dd == d1 else (new2 if dd == d2 else row[dd])

        for dd in (d1 - 1, d1, d2 - 1, d2):
            if 0 <= dd < D - 1:
                if at(dd + 1) not in ALLOWED_AFTER[at(dd)]:
                    return False

        for d_chk, s_chk in ((d1, new1), (d2, new2)):
            if s_chk != 'R':
                streak = 1
                cd = d_chk - 1
                while cd >= 0 and at(cd) != 'R':
                    streak += 1
                    if streak > MAX_CONSECUTIVE: return False
                    cd -= 1
                cd = d_chk + 1
                while cd < D and at(cd) != 'R':
                    streak += 1
                    if streak > MAX_CONSECUTIVE: return False
                    cd += 1
        return True

    sa_start_time = time.time()
    total_sa_time = max(0.01, deadline - sa_start_time)
    T_init = 8.0
    T_min = 0.01
    iters = 0
    last_improve_time = time.time()
    roster_sa = [list(r) for r in best_roster]

    def accept_move(td, sa_mode):
        if sa_mode == 'zero':
            return td <= 0.001
        return (td < 0 or random.random() < math.exp(-td / max(0.001, temp))) if sa_mode else (td < -0.001)

    def commit_move(td, updates, sa_mode):
        nonlocal current_cost, best_cost, best_roster, last_improve_time
        for n, nm, na, ne in updates:
            m_cnt[n], a_cnt[n], e_cnt[n] = nm, na, ne
            d1, d2, d3 = nm - na, na - ne, ne - nm
            n_cost[n] = d1 * d1 + d2 * d2 + d3 * d3
        if sa_mode:
            current_cost += td
            if current_cost < best_cost - 0.001:
                best_cost = current_cost
                best_roster = [list(r) for r in roster_sa]
                last_improve_time = time.time()
        else:
            best_cost += td

    def try_merge2(d, pool_b, old_b, pool_r, old_r):
        nr = max(pool_r, key=lambda n: shift_excess(n, old_r)) if random.random() < 0.7 else pool_r[0]
        for nb in pool_b:
            if can_shift_sa(nb, 'B', old_b, d, roster_sa):
                dc1, nm1, na1, ne1 = delta_cost(nb, old_b, 'B')
                dc2, nm2, na2, ne2 = delta_cost(nr, old_r, 'R')
                td = dc1 + dc2
                if accept_move(td, True):
                    roster_sa[nb][d] = 'B'
                    roster_sa[nr][d] = 'R'
                    commit_move(td, ((nb, nm1, na1, ne1), (nr, nm2, na2, ne2)), True)
                    return True
        return False

    def try_split2(d, b_on_d, r_on_d, to_b, to_r):
        feas_r = None
        for nb in b_on_d:
            if can_shift_sa(nb, to_b, 'B', d, roster_sa):
                if feas_r is None:
                    feas_r = [nr for nr in r_on_d if can_shift_sa(nr, to_r, 'R', d, roster_sa)]
                    if not feas_r:
                        return False
                nr = max(feas_r, key=lambda n: (-shift_excess(n, to_r), -(m_cnt[n] + a_cnt[n] + e_cnt[n]))) if random.random() < 0.7 else feas_r[0]
                dc1, nm1, na1, ne1 = delta_cost(nb, 'B', to_b)
                dc2, nm2, na2, ne2 = delta_cost(nr, 'R', to_r)
                td = dc1 + dc2
                if accept_move(td, True):
                    roster_sa[nb][d] = to_b
                    roster_sa[nr][d] = to_r
                    commit_move(td, ((nb, nm1, na1, ne1), (nr, nm2, na2, ne2)), True)
                    return True
        return False

    def try_merge3(grid, d, ns, nm, na, sa_mode):
        dc_s, nm_s, na_s, ne_s = delta_cost(ns, 'R', 'B')
        dc_m, nm_m, na_m, ne_m = delta_cost(nm, 'M', 'R')
        dc_a, nm_a, na_a, ne_a = delta_cost(na, 'A', 'R')
        td = dc_s + dc_m + dc_a
        if accept_move(td, sa_mode):
            grid[ns][d] = 'B'
            grid[nm][d] = 'R'
            grid[na][d] = 'R'
            commit_move(td, ((ns, nm_s, na_s, ne_s), (nm, nm_m, na_m, ne_m), (na, nm_a, na_a, ne_a)), sa_mode)
            return True
        return False

    def try_cycle3(grid, d, n1, n2, n3, s1, s2, s3, sa_mode):
        dc1, nm1, na1, ne1 = delta_cost(n1, 'M', s1)
        dc2, nm2, na2, ne2 = delta_cost(n2, 'A', s2)
        dc3, nm3, na3, ne3 = delta_cost(n3, 'E', s3)
        td = dc1 + dc2 + dc3
        if sa_mode is not True and not accept_move(td, sa_mode):
            return False
        if not (can_shift_sa(n1, s1, 'M', d, grid) and
                can_shift_sa(n2, s2, 'A', d, grid) and
                can_shift_sa(n3, s3, 'E', d, grid)):
            return False
        if sa_mode is True and not accept_move(td, sa_mode):
            return False
        grid[n1][d] = s1; grid[n2][d] = s2; grid[n3][d] = s3
        commit_move(td, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2), (n3, nm3, na3, ne3)), sa_mode)
        return True

    def try_swap2(grid, d, n1, n2, sa_mode):
        s1, s2 = grid[n1][d], grid[n2][d]
        if s1 == s2:
            return False
        dc1, nm1, na1, ne1 = delta_cost(n1, s1, s2)
        dc2, nm2, na2, ne2 = delta_cost(n2, s2, s1)
        td = dc1 + dc2
        if sa_mode is not True and not accept_move(td, sa_mode):
            return False
        if can_shift_sa(n1, s2, s1, d, grid) and can_shift_sa(n2, s1, s2, d, grid):
            if sa_mode is not True or accept_move(td, sa_mode):
                grid[n1][d], grid[n2][d] = s2, s1
                commit_move(td, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), sa_mode)
                return True
        return False

    def try_cross_day_trade(d1, d2, n1_cand=-1, n2_cand=-1, sa_mode=True):
        if n1_cand >= 0 and n2_cand >= 0:
            if not (roster_sa[n1_cand][d1] != 'R' and roster_sa[n1_cand][d2] == 'R' and not is_on_leave[n1_cand][d2]
                    and roster_sa[n2_cand][d1] == 'R' and not is_on_leave[n2_cand][d1] and roster_sa[n2_cand][d2] != 'R'):
                return False
            n1, n2 = n1_cand, n2_cand
        else:
            w2 = [n for n in range(N) if roster_sa[n][d1] == 'R' and not is_on_leave[n][d1] and roster_sa[n][d2] != 'R']
            if not w2:
                return False
            if n1_cand >= 0 and roster_sa[n1_cand][d1] != 'R' and roster_sa[n1_cand][d2] == 'R' and not is_on_leave[n1_cand][d2]:
                n1 = n1_cand
            else:
                w1 = [n for n in range(N) if roster_sa[n][d1] != 'R' and roster_sa[n][d2] == 'R' and not is_on_leave[n][d2]]
                if not w1:
                    return False
                n1 = random.choice(w1)
            n2 = n2_cand if n2_cand in w2 else random.choice(w2)
        s1 = roster_sa[n1][d1]
        s2 = roster_sa[n2][d2]
        dc1, nm1, na1, ne1 = delta_cost(n1, s1, s2)
        dc2, nm2, na2, ne2 = delta_cost(n2, s2, s1)
        total_delta = dc1 + dc2
        if sa_mode is not True and not accept_move(total_delta, sa_mode):
            return False
        if days[d1] == 'S' and s1 == 'B' and s2 != 'B':
            if sum(1 for n in range(Ns) if roster_sa[n][d1] == 'B') < 2:
                return False
        if days[d2] == 'S' and s2 == 'B' and s1 != 'B':
            if sum(1 for n in range(Ns) if roster_sa[n][d2] == 'B') < 2:
                return False
        if can_set_two_days(n1, d1, 'R', d2, s2, roster_sa) and can_set_two_days(n2, d1, s1, d2, 'R', roster_sa):
            if sa_mode is not True or accept_move(total_delta, sa_mode):
                roster_sa[n1][d1] = 'R'; roster_sa[n1][d2] = s2
                roster_sa[n2][d1] = s1; roster_sa[n2][d2] = 'R'
                commit_move(total_delta, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), sa_mode)
                return True
        return False
    
    surgical_days = [dd for dd in range(D) if days[dd] == 'S']
    has_surgical = len(surgical_days) > 0 and Ns >= 1 and N >= 2

    swap_wheel = []
    if has_surgical:
        swap_wheel.extend(['merge_split'] * 2)
    if D >= 2:
        swap_wheel.extend(['cross_day_trade'] * 4)
        swap_wheel.extend(['cross_day_bridge'] * (2 if Ns < N else 1))
    swap_wheel.extend(['cycle3'] * 2)
    swap_wheel.extend(['consolidation'] * 3)
    swap_wheel.extend(['rebalancing'] * 3)
    swap_wheel.extend(['standard'] * 6)
    wheel_len = len(swap_wheel)

    epoch_len = max(15000, min(65000, N * D * 30))
    _t_est = max(0.01, T - max(0.035, T * 0.05))
    if _t_est < 3.0:
        epoch_len = min(epoch_len, max(4000 if _t_est < 0.7 else 9000, int(_t_est * 4500)))
    epoch_iters = 0
    epoch_T = T_init
    epoch_start_best = best_cost
    no_improve_epochs = 0
    total_reheats = 0
    max_reheats = 12
    sa_stagnation_limit = min(total_sa_time * 0.65, 8.0)
    sa_hard_deadline = deadline - min(0.8, total_sa_time * 0.08)

    avg_w = total_demand / max(1, N)

    def run_zero_walk(w_deadline):
        nonlocal roster_sa, current_cost
        _rand = random.random
        _nc = n_cost
        skewed_list = [i for i in range(N) if _nc[i] > 0]
        off_avg = [i for i in range(N) if abs((m_cnt[i] + a_cnt[i] + e_cnt[i]) - avg_w) > 0.5]
        def _pick_pair(sk_n, oa_n):
            n1 = skewed_list[int(_rand() * sk_n)]
            if _rand() < 0.46 and sk_n > 1:
                v1 = _nc[n1]
                c = skewed_list[int(_rand() * sk_n)]
                vc = _nc[c]
                if vc > v1: n1, v1 = c, vc
                c = skewed_list[int(_rand() * sk_n)]
                if _nc[c] > v1: n1 = c
            r = _rand()
            if oa_n and r < 0.4:
                n2 = off_avg[int(_rand() * oa_n)]
            elif r < 0.75:
                n2 = skewed_list[int(_rand() * sk_n)]
            else:
                n2 = int(_rand() * N)
            return n1, n2
        w_iters = 0
        while best_cost > target_lb + 0.001 and skewed_list:
            w_iters += 1
            if not (w_iters & 255) and time.time() >= w_deadline:
                break
            sk_n = len(skewed_list)
            oa_n = len(off_avg)
            n1, n2 = _pick_pair(sk_n, oa_n)
            d1 = int(_rand() * D)
            if roster_sa[n1][d1] == 'R':
                d1 = int(_rand() * D)
            zeroed = False
            if n1 != n2 and try_swap2(roster_sa, d1, n1, n2, 'zero'):
                if _nc[n1] == 0 or _nc[n2] == 0:
                    zeroed = True
            if D >= 2 and best_cost > target_lb + 0.001:
                n1, n2 = _pick_pair(sk_n, oa_n)
                if n1 != n2:
                    r1, r2 = roster_sa[n1], roster_sa[n2]
                    l1, l2 = is_on_leave[n1], is_on_leave[n2]
                    d0 = int(_rand() * D)
                    d1 = d2 = -1
                    for _k in range(D):
                        dd = (d0 + _k) % D
                        if r1[dd] != 'R' and r2[dd] == 'R' and not l2[dd]:
                            if d1 < 0:
                                d1 = dd
                        elif r2[dd] != 'R' and r1[dd] == 'R' and not l1[dd]:
                            if d2 < 0:
                                d2 = dd
                        if d1 >= 0 and d2 >= 0:
                            break
                    if d1 >= 0 and d2 >= 0:
                        if try_cross_day_trade(d1, d2, n1, n2, 'zero') and (_nc[n1] == 0 or _nc[n2] == 0):
                            zeroed = True
            if zeroed or not (w_iters & 255):
                skewed_list = [i for i in range(N) if _nc[i] > 0]
                off_avg = [i for i in range(N) if abs((m_cnt[i] + a_cnt[i] + e_cnt[i]) - avg_w) > 0.5]

    while best_cost > target_lb + 0.001:
        iters += 1
        epoch_iters += 1

        if not (iters & 127):
            refresh_skewed()
        if not (iters & 255):
            curr_t = time.time()
            if curr_t >= sa_hard_deadline:
                break
            if no_improve_epochs >= 1 and (curr_t - last_improve_time) > sa_stagnation_limit:
                break

        progress = min(1.0, epoch_iters / epoch_len)
        temp = epoch_T * ((T_min / epoch_T) ** progress)

        current_swap = swap_wheel[iters % wheel_len]

        if current_swap == 'merge_split':
            d = random.choice(surgical_days)
            
            if random.random() < 0.5:
                m_on_d = [n for n in range(N) if roster_sa[n][d] == 'M']
                a_on_d = [n for n in range(N) if roster_sa[n][d] == 'A']
                if m_on_d and a_on_d:
                    random.shuffle(m_on_d)
                    random.shuffle(a_on_d)
                    merged = try_merge2(d, m_on_d, 'M', a_on_d, 'A') or try_merge2(d, a_on_d, 'A', m_on_d, 'M')
                    if not merged:
                        resting_surg = [n for n in range(Ns) if roster_sa[n][d] == 'R' and can_shift_sa(n, 'B', 'R', d, roster_sa)]
                        if resting_surg:
                            random.shuffle(resting_surg)
                            for ns in resting_surg[:2]:
                                if merged: break
                                for nm in m_on_d[:3]:
                                    if merged: break
                                    for na in a_on_d[:3]:
                                        if try_merge3(roster_sa, d, ns, nm, na, True):
                                            merged = True
                                            break
            else:
                b_on_d = [n for n in range(Ns) if roster_sa[n][d] == 'B']
                r_on_d = [n for n in range(N) if roster_sa[n][d] == 'R']
                if len(b_on_d) >= 2 and r_on_d:
                    random.shuffle(b_on_d)
                    random.shuffle(r_on_d)
                    if not try_split2(d, b_on_d, r_on_d, 'M', 'A'):
                        try_split2(d, b_on_d, r_on_d, 'A', 'M')
        elif current_swap == 'cross_day_bridge':
            d1, d2 = random.sample(range(D), 2)
            carriers = [n for n in range(N) if roster_sa[n][d1] in ('M', 'A', 'E') and roster_sa[n][d2] == 'R' and not is_on_leave[n][d2]]
            if carriers:
                nA = random.choice(carriers)
                s = roster_sa[nA][d1]
                if can_set_two_days(nA, d1, 'R', d2, s, roster_sa):
                    r_on_d1 = [n for n in range(N) if roster_sa[n][d1] == 'R' and not is_on_leave[n][d1]]
                    s_on_d2 = [n for n in range(N) if roster_sa[n][d2] == s]
                    if r_on_d1 and s_on_d2:
                        if random.random() < 0.7:
                            n1, bv = r_on_d1[0], -shift_excess(r_on_d1[0], s)
                            for _rn in r_on_d1[1:]:
                                _v = -shift_excess(_rn, s)
                                if _v > bv: n1, bv = _rn, _v
                        else:
                            n1 = random.choice(r_on_d1)
                        if random.random() < 0.7:
                            n2, bv = s_on_d2[0], shift_excess(s_on_d2[0], s)
                            for _sn in s_on_d2[1:]:
                                _v = shift_excess(_sn, s)
                                if _v > bv: n2, bv = _sn, _v
                        else:
                            n2 = random.choice(s_on_d2)
                        if n1 != n2 and can_shift_sa(n1, s, 'R', d1, roster_sa):
                            dc1, nm1, na1, ne1 = delta_cost(n1, 'R', s)
                            dc2, nm2, na2, ne2 = delta_cost(n2, s, 'R')
                            total_delta = dc1 + dc2
                            if accept_move(total_delta, True):
                                roster_sa[nA][d1] = 'R'
                                roster_sa[nA][d2] = s
                                roster_sa[n1][d1] = s
                                roster_sa[n2][d2] = 'R'
                                commit_move(total_delta, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), True)

        elif current_swap == 'cross_day_trade':
            n1_cand = random.choice(skewed_sa) if skewed_sa else -1
            if n1_cand >= 0 and random.random() < 0.70:
                work_days = [dd for dd in range(D) if roster_sa[n1_cand][dd] != 'R']
                rest_days = [dd for dd in range(D) if roster_sa[n1_cand][dd] == 'R' and not is_on_leave[n1_cand][dd]]
                if work_days and rest_days:
                    d1 = random.choice(work_days)
                    d2 = random.choice(rest_days)
                else:
                    d1, d2 = random.sample(range(D), 2)
            else:
                d1, d2 = random.sample(range(D), 2)

            try_cross_day_trade(d1, d2, n1_cand)

        elif current_swap == 'cycle3':
            d = random.randint(0, D - 1)
            m_on_d, a_on_d, e_on_d = [], [], []
            for n in range(N):
                sc_n = roster_sa[n][d]
                if sc_n == 'M': m_on_d.append(n)
                elif sc_n == 'A': a_on_d.append(n)
                elif sc_n == 'E': e_on_d.append(n)
            if m_on_d and a_on_d and e_on_d:
                n1 = random.choice(m_on_d)
                n2 = random.choice(a_on_d)
                n3 = random.choice(e_on_d)
                if not try_cycle3(roster_sa, d, n1, n2, n3, 'A', 'E', 'M', True):
                    try_cycle3(roster_sa, d, n1, n2, n3, 'E', 'M', 'A', True)

        elif current_swap == 'consolidation':
            n1, best_var = pick_skewed_nurse()
            if best_var > 0:
                sc = m_cnt[n1] + a_cnt[n1] + e_cnt[n1]
                avg = sc / 3.0
                excess = []
                if m_cnt[n1] > avg + 0.01: excess.append('M')
                if a_cnt[n1] > avg + 0.01: excess.append('A')
                if e_cnt[n1] > avg + 0.01: excess.append('E')
                if 'M' in excess and 'A' in excess and any(roster_sa[n1][dd] == 'B' for dd in range(D)):
                    excess.append('B')
                if excess:
                    target_shift = random.choice(excess)
                    days_with = [dd for dd in range(D) if roster_sa[n1][dd] == target_shift]
                    if days_with:
                        d = random.choice(days_with)
                        r_nurses = [n for n in range(N) if roster_sa[n][d] == 'R'
                                    and can_shift_sa(n, target_shift, 'R', d, roster_sa)]
                        if r_nurses:
                            n2 = max(r_nurses, key=lambda n: (-shift_excess(n, target_shift), -(m_cnt[n] + a_cnt[n] + e_cnt[n]))) if random.random() < 0.8 else random.choice(r_nurses)
                            dc1, nm1, na1, ne1 = delta_cost(n1, target_shift, 'R')
                            dc2, nm2, na2, ne2 = delta_cost(n2, 'R', target_shift)
                            total_delta = dc1 + dc2
                            if accept_move(total_delta, True):
                                roster_sa[n1][d] = 'R'
                                roster_sa[n2][d] = target_shift
                                commit_move(total_delta, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), True)

        elif current_swap == 'rebalancing':
            n1, best_var = pick_skewed_nurse()
            if best_var > 0:
                sc = m_cnt[n1] + a_cnt[n1] + e_cnt[n1]
                avg = sc / 3.0
                deficit = []
                if m_cnt[n1] < avg - 0.01: deficit.append('M')
                if a_cnt[n1] < avg - 0.01: deficit.append('A')
                if e_cnt[n1] < avg - 0.01: deficit.append('E')
                if deficit:
                    want_shift = random.choice(deficit)
                    rest_days = [dd for dd in range(D) if roster_sa[n1][dd] == 'R' and not is_on_leave[n1][dd]]
                    if rest_days:
                        d = random.choice(rest_days)
                        if can_shift_sa(n1, want_shift, 'R', d, roster_sa):
                            donors = [n for n in range(N) if roster_sa[n][d] == want_shift]
                            if donors:
                                n2 = max(donors, key=lambda n: (shift_excess(n, want_shift), m_cnt[n] + a_cnt[n] + e_cnt[n])) if random.random() < 0.8 else random.choice(donors)
                                dc1, nm1, na1, ne1 = delta_cost(n1, 'R', want_shift)
                                dc2, nm2, na2, ne2 = delta_cost(n2, want_shift, 'R')
                                total_delta = dc1 + dc2
                                if accept_move(total_delta, True):
                                    roster_sa[n1][d] = want_shift
                                    roster_sa[n2][d] = 'R'
                                    commit_move(total_delta, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), True)

        elif current_swap == 'standard':
            d = random.randint(0, D - 1)
            if random.random() < 0.75 and skewed_sa and N >= 2:
                n1 = random.choice(skewed_sa)
                n2 = random.choice(skewed_sa) if (len(skewed_sa) >= 2 and random.random() < 0.5) else random.randint(0, N - 1)
                if n1 == n2:
                    n2 = (n1 + 1 + random.randrange(N - 1)) % N
            elif N >= 2:
                n1, n2 = random.sample(range(N), 2)
            else:
                n1, n2 = 0, 0

            try_swap2(roster_sa, d, n1, n2, True)

        if epoch_iters >= epoch_len:
            if best_cost < epoch_start_best - 0.001:
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
            curr_t = time.time()
            if no_improve_epochs >= 3 or total_reheats >= max_reheats or curr_t >= sa_hard_deadline or (curr_t - last_improve_time) > sa_stagnation_limit:
                break
            total_reheats += 1
            epoch_iters = 0
            epoch_start_best = best_cost
            roster_sa = [list(r) for r in best_roster]
            current_cost = best_cost
            recount_counts(roster_sa)
            refresh_skewed()
            if no_improve_epochs >= 1:
                epoch_T = 5.0
                temp = 50.0
                for _p in range(min(400, max(120, N * D // 4))):
                    p_swap = swap_wheel[_p % wheel_len]
                    if p_swap == 'standard' and N >= 2:
                        n1_p, n2_p = random.sample(range(N), 2)
                        try_swap2(roster_sa, random.randint(0, D - 1), n1_p, n2_p, True)
                    elif p_swap == 'cross_day_trade' and D >= 2:
                        d1_p, d2_p = random.sample(range(D), 2)
                        try_cross_day_trade(d1_p, d2_p)
            else:
                epoch_T = max(0.8, T_init * (0.7 ** total_reheats))
                
    if best_cost > target_lb + 0.001 and N >= 2 and D >= 1 and time.time() < deadline:
        rem_t = deadline - time.time()
        walk_cap = min(3.5, max(0.6, rem_t * 0.85))
        walk_deadline = min(deadline if T < 0.7 else start_time + T * 0.96, time.time() + walk_cap)
        roster_sa = [list(r) for r in best_roster]
        recount_counts(roster_sa)
        current_cost = best_cost
        run_zero_walk(walk_deadline)

    roster_final = best_roster
    recount_counts(roster_final)

    cleanup_deadline = min(start_time + max(0.01, T - max(0.03, T * 0.02)), time.time() + 1.5)
    improved = True
    while improved and time.time() < cleanup_deadline and best_cost > target_lb + 0.001:
        improved = False
        for d in range(D):
            if improved or time.time() >= cleanup_deadline: break
            for n1 in range(N):
                if improved: break
                for n2 in range(n1 + 1, N):
                    if try_swap2(roster_final, d, n1, n2, False):
                        improved = True
                        break

        if not improved and has_surgical and time.time() < cleanup_deadline:
            for d in surgical_days:
                if improved: break
                m_on_d = [n for n in range(N) if roster_final[n][d] == 'M']
                a_on_d = [n for n in range(N) if roster_final[n][d] == 'A']
                resting_surg = [n for n in range(Ns) if roster_final[n][d] == 'R' and can_shift_sa(n, 'B', 'R', d, roster_final)]
                if resting_surg and m_on_d and a_on_d:
                    for ns in resting_surg:
                        if improved: break
                        for nm in m_on_d:
                            if improved: break
                            for na in a_on_d:
                                if try_merge3(roster_final, d, ns, nm, na, False):
                                    improved = True
                                    break

        if not improved and time.time() < cleanup_deadline:
            for d in range(D):
                if improved: break
                m_on_d = [n for n in range(N) if roster_final[n][d] == 'M']
                a_on_d = [n for n in range(N) if roster_final[n][d] == 'A']
                e_on_d = [n for n in range(N) if roster_final[n][d] == 'E']
                for n1 in m_on_d:
                    if improved: break
                    for n2 in a_on_d:
                        if improved: break
                        for n3 in e_on_d:
                            if (try_cycle3(roster_final, d, n1, n2, n3, 'A', 'E', 'M', False) or
                                try_cycle3(roster_final, d, n1, n2, n3, 'E', 'M', 'A', False)):
                                improved = True
                                break

        if not improved and D >= 2 and time.time() < cleanup_deadline:
            b_counts_d = [sum(1 for n in range(Ns) if roster_final[n][d] == 'B') for d in range(D)]
            skewed = [n for n in range(N) if nurse_var(n) > 0]
            for n1 in skewed:
                if improved or time.time() >= cleanup_deadline: break
                work_d = [d for d in range(D) if roster_final[n1][d] != 'R']
                rest_d = [d for d in range(D) if roster_final[n1][d] == 'R' and not is_on_leave[n1][d]]
                for d1 in work_d:
                    if improved or time.time() >= cleanup_deadline: break
                    s1 = roster_final[n1][d1]
                    for d2 in rest_d:
                        if improved: break
                        for n2 in range(N):
                            s2 = roster_final[n2][d2]
                            if s2 == 'R' or roster_final[n2][d1] != 'R' or is_on_leave[n2][d1]:
                                continue
                            if days[d1] == 'S' and s1 == 'B' and s2 != 'B' and b_counts_d[d1] < 2:
                                continue
                            if days[d2] == 'S' and s2 == 'B' and s1 != 'B' and b_counts_d[d2] < 2:
                                continue
                            dc1, nm1, na1, ne1 = delta_cost(n1, s1, s2)
                            dc2, nm2, na2, ne2 = delta_cost(n2, s2, s1)
                            if dc1 + dc2 < -0.001:
                                if can_set_two_days(n1, d1, 'R', d2, s2, roster_final) and can_set_two_days(n2, d1, s1, d2, 'R', roster_final):
                                    roster_final[n1][d1] = 'R'; roster_final[n1][d2] = s2
                                    roster_final[n2][d1] = s1; roster_final[n2][d2] = 'R'
                                    commit_move(dc1 + dc2, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), False)
                                    improved = True
                                    break

        if not improved and time.time() < cleanup_deadline:
            top_hi = sorted((n for n in range(N) if n_cost[n] > 0), key=n_cost.__getitem__, reverse=True)[:4]
            for n1 in top_hi:
                if improved or time.time() >= cleanup_deadline: break
                for d1 in range(D):
                    if improved or time.time() >= cleanup_deadline: break
                    s1 = roster_final[n1][d1]
                    for nx in range(N):
                        if nx == n1: continue
                        s2 = roster_final[nx][d1]
                        if s1 == s2: continue
                        dc1, nm1, na1, ne1 = delta_cost(n1, s1, s2)
                        dc2, nm2, na2, ne2 = delta_cost(nx, s2, s1)
                        if dc1 + dc2 == 0 and can_shift_sa(n1, s2, s1, d1, roster_final) and can_shift_sa(nx, s1, s2, d1, roster_final):
                            om1, oa1, oe1, oc1 = m_cnt[n1], a_cnt[n1], e_cnt[n1], n_cost[n1]
                            om2, oa2, oe2, oc2 = m_cnt[nx], a_cnt[nx], e_cnt[nx], n_cost[nx]
                            roster_final[n1][d1], roster_final[nx][d1] = s2, s1
                            commit_move(0, ((n1, nm1, na1, ne1), (nx, nm2, na2, ne2)), False)
                            for d2 in range(D):
                                if improved: break
                                for ny in range(N):
                                    if ny != nx and try_swap2(roster_final, d2, nx, ny, False):
                                        improved = True
                                        break
                            if improved: break
                            roster_final[n1][d1], roster_final[nx][d1] = s1, s2
                            m_cnt[n1], a_cnt[n1], e_cnt[n1], n_cost[n1] = om1, oa1, oe1, oc1
                            m_cnt[nx], a_cnt[nx], e_cnt[nx], n_cost[nx] = om2, oa2, oe2, oc2
                
    solution = {f"N{i}_{j}": roster_final[i][j] for i in range(N) for j in range(D)}
    with open(output_file, 'w') as f:
        json.dump(solution, f, indent=4)

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])