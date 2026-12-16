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
sys.setrecursionlimit(20000)
import itertools
import json, time, random, math

BIT_M, BIT_A, BIT_E, BIT_B, BIT_R = 1, 2, 4, 8, 16
SHIFT_COST = {'M': 1, 'A': 1, 'E': 1, 'R': 0, 'B': 2}
ALLOWED_AFTER = {
    '': ['M', 'A', 'E', 'B', 'R'],
    'R': ['M', 'A', 'E', 'B', 'R'],
    'M': ['A', 'E', 'R'],
    'A': ['M', 'A', 'E', 'B', 'R'],
    'E': ['A', 'E', 'R'],
    'B': ['E', 'R'],
}
ALLOWED_MASK = {
    '': BIT_M | BIT_A | BIT_E | BIT_B | BIT_R,
    'R': BIT_M | BIT_A | BIT_E | BIT_B | BIT_R,
    'M': BIT_A | BIT_E | BIT_R,
    'A': BIT_M | BIT_A | BIT_E | BIT_B | BIT_R,
    'E': BIT_A | BIT_E | BIT_R,
    'B': BIT_E | BIT_R
}

MAX_CONSECUTIVE = 5
RANK = {'R': 0, 'M': 1, 'A': 2, 'E': 3, 'B': 4}

def parse_input(input_csv):
    with open(input_csv, 'r') as f:
        f.readline()
        vals = f.readline().strip().split(',')
    
    N = int(vals[0])
    D = int(vals[1])
    Ns = int(vals[2])
    req_m = int(vals[4])
    req_a = int(vals[5])
    req_e = int(vals[6])
    T = float(vals[7])
    days = vals[8]
    max_shifts = int(vals[9])
    leaves = vals[10]
    return N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, leaves

def get_initial_roster(N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, start_time, deadline, is_on_leave, workable_from, future_s_days):
    total_shifts_needed = D * (req_m + req_a + req_e)

    for d in range(D):
        if days[d] == 'S':
            if not any(not is_on_leave[i][d] for i in range(Ns)):
                return None

    num_s_days = future_s_days[0]
    if num_s_days > 0:
        max_b_supply = Ns * min(max_shifts // 2, (D + 1) // 2)
        if max_b_supply < num_s_days:
            return None

    max_workable_days = D - D // 6
    rest_capped_supply = N * min(max_shifts, max_workable_days)
    if rest_capped_supply < total_shifts_needed:
        return None

    phase1_deadline = start_time + min(T * 0.05, 1)

    cb_roster = [[''] * D for _ in range(N)]
    cb_shifts_worked = [0] * N
    cb_consecutive_work = [0] * N

    def can_assign_cb(n, d, shift):
        if shift == 'B' and n >= Ns:
            return False
        if cb_shifts_worked[n] + SHIFT_COST[shift] > max_shifts:
            return False
        if cb_consecutive_work[n] >= MAX_CONSECUTIVE:
            return False
        prev = cb_roster[n][d - 1] if d > 0 else ''
        return shift in ALLOWED_AFTER[prev]

    def apply_rest_cb(d, current_used):
        old_streaks = []
        for n in range(N):
            if not current_used[n]:
                cb_roster[n][d] = 'R'
                old_streaks.append((n, cb_consecutive_work[n]))
                cb_consecutive_work[n] = 0
        return old_streaks

    def revert_rest_cb(d, old_streaks):
        for n, old_cw in old_streaks:
            cb_roster[n][d] = ''
            cb_consecutive_work[n] = old_cw

    def backtrack_cb(d):
        if d == D: return True
        if time.time() > phase1_deadline: return False

        shift_sets = []
        if days[d] == 'G':
            shift_sets.append([('M', req_m), ('A', req_a), ('E', req_e)])
        else:
            for b in range(1, min(req_m, req_a) + 1):
                shift_sets.append([('B', b), ('M', req_m - b), ('A', req_a - b), ('E', req_e)])

        for sset in shift_sets:
            def assign_groups_cb(idx, current_used):
                if time.time() > phase1_deadline: return False

                if idx == len(sset):
                    rem_b_cap = sum((max_shifts - cb_shifts_worked[i]) // 2 for i in range(Ns))
                    if rem_b_cap < future_s_days[d + 1]:
                        return False
                    old_streaks = apply_rest_cb(d, current_used)
                    if backtrack_cb(d + 1): return True
                    revert_rest_cb(d, old_streaks)
                    return False

                shift, count = sset[idx]
                if count == 0:
                    return assign_groups_cb(idx + 1, current_used)

                capable = [
                    n for n in range(N)
                    if not current_used[n] and not is_on_leave[n][d] and can_assign_cb(n, d, shift)
                ]

                rem_s = future_s_days[d + 1]
                rem_b_cap = sum((max_shifts - cb_shifts_worked[i]) // 2 for i in range(Ns)) if rem_s > 0 else 0
                scarcity = rem_s / max(1, rem_b_cap) if rem_s > 0 else 0.0

                def nurse_score_cb(n, s):
                    score = (cb_shifts_worked[n] / max(1, max_shifts)) * 100.0 + cb_consecutive_work[n] * 3.0
                    if n < Ns and s in ('M', 'A', 'E') and rem_s > 0:
                        if rem_b_cap <= rem_s + 2:
                            b_left = max_shifts - cb_shifts_worked[n]
                            if b_left % 2 == 0:
                                score += 50.0
                        if scarcity > 0.8:
                            score += 30.0 * scarcity
                    if d + 1 < D and is_on_leave[n][d + 1]:
                        score -= 5.0
                    if d + 1 < D and days[d + 1] == 'S' and n < Ns:
                        if s in ('M', 'E', 'B'):
                            score += 30.0
                    return score

                capable.sort(key=lambda x: nurse_score_cb(x, shift))
                pool = capable[:count + 8]

                comb_counter = 0
                for subset in itertools.combinations(pool, count):
                    comb_counter += 1
                    if comb_counter > 15: break

                    for n in subset:
                        cb_roster[n][d] = shift
                        cb_shifts_worked[n] += (2 if shift == 'B' else 1)
                        cb_consecutive_work[n] += 1
                        current_used[n] = True

                    if assign_groups_cb(idx + 1, current_used):
                        return True

                    for n in subset:
                        cb_roster[n][d] = ''
                        cb_shifts_worked[n] -= (2 if shift == 'B' else 1)
                        cb_consecutive_work[n] -= 1
                        current_used[n] = False

                return False

            if assign_groups_cb(0, [False] * N):
                return True

        return False

    cb_success = backtrack_cb(0)
    if cb_success:
        return cb_roster

    roster = [[''] * D for _ in range(N)]
    shifts_worked = [0] * N
    consecutive_work = [0] * N
    base = [0] * N
    tick = [0]

    def compute_base(d):
        surgical_day = (days[d] == 'S')
        for n in range(N):
            if is_on_leave[n][d] or consecutive_work[n] >= MAX_CONSECUTIVE:
                base[n] = BIT_R
                continue
            budget_left = max_shifts - shifts_worked[n]
            if budget_left <= 0:
                base[n] = BIT_R
                continue
            mask = ALLOWED_MASK[roster[n][d - 1] if d > 0 else '']
            if budget_left < 2 or not (n < Ns and surgical_day):
                mask &= ~BIT_B
            base[n] = mask | BIT_R

    def backtrack(d, idx, rem_m, rem_a, rem_e, b_count, order_n):
        tick[0] += 1
        if not (tick[0] & 1023):
            if time.time() > deadline:
                raise TimeoutError

        if idx == N:
            if rem_m != 0 or rem_a != 0 or rem_e != 0: return False
            if days[d] == 'S' and b_count == 0: return False

            nd = d + 1
            if nd == D: return True

            rem_s = future_s_days[nd]
            if rem_s > 0 and sum(max_shifts - shifts_worked[i] for i in range(Ns)) < rem_s * 2:
                return False

            saved = base[:]
            compute_base(nd)
            depth = nd * N
            epsilon = 0.8 * (1.0 - (depth / (D * N)))
            if random.random() < epsilon:
                next_order = list(range(N))
                random.shuffle(next_order)
            else:
                next_order = sorted(range(N), key=lambda x: (shifts_worked[x], consecutive_work[x]))
            if backtrack(nd, 0, req_m, req_a, req_e, 0, next_order): return True
            base[:] = saved
            return False

        n = order_n[idx]
        nurses_left = N - idx
        surgical_left = sum(1 for k in range(idx, N) if order_n[k] < Ns)

        if (rem_m + rem_a + rem_e) > (surgical_left * 2) + (nurses_left - surgical_left):
            return False
        if rem_m > nurses_left or rem_a > nurses_left or rem_e > nurses_left:
            return False
        if days[d] == 'S' and b_count == 0 and surgical_left == 0:
            return False

        avail = 0
        if rem_m > 0: avail |= BIT_M
        if rem_a > 0: avail |= BIT_A
        if rem_e > 0: avail |= BIT_E
        if rem_m > 0 and rem_a > 0: avail |= BIT_B
        avail |= BIT_R

        mask = base[n] & avail

        twin = -1
        if idx > 0:
            p = order_n[idx - 1]
            if (p < Ns) == (n < Ns) and is_on_leave[p][d] == is_on_leave[n][d]:
                if shifts_worked[p] == shifts_worked[n] and consecutive_work[p] == consecutive_work[n]:
                    if (roster[p][d - 1] if d > 0 else '') == (roster[n][d - 1] if d > 0 else ''):
                        if workable_from[p][d] == workable_from[n][d]:
                            twin = p

        rem_s = future_s_days[d + 1]
        scarcity = rem_s / max(1, Ns)

        def shift_priority(s):
            weight = 0
            if s == 'B': weight = rem_m + rem_a + 20
            elif s == 'M': weight = rem_m
            elif s == 'A': weight = rem_a
            elif s == 'E': weight = rem_e

            if rem_s > 0 and n < Ns:
                if scarcity > 1.2:
                    if s in ('M', 'A', 'E'): weight -= int(15 * scarcity)
                    if d + 1 < D and days[d + 1] == 'S' and s in ('M', 'E', 'B'): weight -= int(25 * scarcity)

            if d + 1 < D and is_on_leave[n][d + 1] and s != 'R': weight += 10
            return weight

        order = []
        if mask & BIT_B: order.append(('B', shift_priority('B')))
        if mask & BIT_M: order.append(('M', shift_priority('M')))
        if mask & BIT_A: order.append(('A', shift_priority('A')))
        if mask & BIT_E: order.append(('E', shift_priority('E')))
        order.sort(key=lambda x: x[1], reverse=True)

        domain = [x[0] for x in order]
        domain.append('R')
        budget_n = max_shifts - shifts_worked[n]
        workable_n = workable_from[n][d]
        if not (budget_n >= workable_n and workable_n > 0) and len(domain) > 1:
            if (rem_m + rem_a + rem_e) < nurses_left:
                domain.insert(0, domain.pop())

        for shift in domain:
            if twin >= 0 and RANK[shift] > RANK[roster[twin][d]]: continue
            shift_cost = SHIFT_COST[shift]

            prev_streak = consecutive_work[n]
            roster[n][d] = shift
            shifts_worked[n] += shift_cost
            consecutive_work[n] = 0 if shift == 'R' else prev_streak + 1

            nm = rem_m - (1 if shift in ('M', 'B') else 0)
            na = rem_a - (1 if shift in ('A', 'B') else 0)
            ne = rem_e - (1 if shift == 'E' else 0)
            nb = b_count + (1 if shift == 'B' else 0)

            if backtrack(d, idx + 1, nm, na, ne, nb, order_n): return True

            roster[n][d] = ''
            shifts_worked[n] -= shift_cost
            consecutive_work[n] = prev_streak

        return False

    success = False
    compute_base(0)
    
    epsilon = 0.8
    init_order = list(range(N))
    if random.random() < epsilon:
        random.shuffle(init_order)
        
    try:
        success = backtrack(0, 0, req_m, req_a, req_e, 0, init_order)
    except (TimeoutError, RecursionError):
        success = False

    if success:
        return roster
    return None


def solve(input_file, output_file):
    random.seed(42)
    N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, leaves = parse_input(input_file)
    start_time = time.time()
    deadline = start_time + T * 0.95
    
    future_s_days = [sum(1 for dd in range(d, D) if days[dd] == 'S') for d in range(D + 1)]
    is_on_leave = [[leaves[i * D + j] == 'L' for j in range(D)] for i in range(N)]
    workable_from = [[sum(0 if is_on_leave[i][dd] else 1 for dd in range(d, D)) for d in range(D + 1)] for i in range(N)]
    

    init_deadline = start_time + min(1.5, T * 0.20)
    roster = get_initial_roster(N, D, Ns, req_m, req_a, req_e, T, days, max_shifts, start_time, init_deadline, is_on_leave, workable_from, future_s_days)
    
    if not roster:
        with open(output_file, 'w') as f: json.dump({}, f)
        return
    
    m_cnt = [0] * N
    a_cnt = [0] * N
    e_cnt = [0] * N

    def recount_counts(grid):
        for i in range(N):
            mc = ac = ec = 0
            for s in grid[i]:
                if s == 'M': mc += 1
                elif s == 'A': ac += 1
                elif s == 'E': ec += 1
                elif s == 'B': mc += 1; ac += 1
            m_cnt[i], a_cnt[i], e_cnt[i] = mc, ac, ec

    def nurse_var(n):
        s = m_cnt[n] + a_cnt[n] + e_cnt[n]
        return (3 * m_cnt[n] - s)**2 + (3 * a_cnt[n] - s)**2 + (3 * e_cnt[n] - s)**2

    def shift_excess(n, shift):
        sn = m_cnt[n] + a_cnt[n] + e_cnt[n]
        if shift == 'M': return 3 * m_cnt[n] - sn
        if shift == 'A': return 3 * a_cnt[n] - sn
        if shift == 'E': return 3 * e_cnt[n] - sn
        return 3 * (m_cnt[n] + a_cnt[n]) - 2 * sn

    def pick_skewed_nurse():
        best_var = -1
        best_n = -1
        for _ in range(4):
            c = random.randint(0, N - 1)
            if m_cnt[c] + a_cnt[c] + e_cnt[c] == 0:
                continue
            vc = nurse_var(c)
            if vc > best_var:
                best_var = vc
                best_n = c
        return best_n, best_var

    recount_counts(roster)

    def calc_total_cost():
        return sum(nurse_var(i) for i in range(N)) / 3.0
        
    total_demand = D * (req_m + req_a + req_e)
    target_lb = 2.0 if (total_demand % 3 != 0) else 0.0

    best_cost = calc_total_cost()
    current_cost = best_cost
    best_roster = [list(r) for r in roster]
    
    def can_shift_sa(n, new_s, old_s, d, current_roster):
        if new_s == old_s: return True
        if is_on_leave[n][d] and new_s != 'R': return False
        current_sw = m_cnt[n] + a_cnt[n] + e_cnt[n]
        if current_sw + SHIFT_COST[new_s] - SHIFT_COST[old_s] > max_shifts: return False
        if new_s == 'B' and n >= Ns: return False
        if new_s == 'B' and days[d] != 'S': return False
        prev_s = current_roster[n][d-1] if d > 0 else ''
        if new_s not in ALLOWED_AFTER[prev_s]: return False
        next_s = current_roster[n][d+1] if d < D - 1 else ''
        if next_s and next_s not in ALLOWED_AFTER[new_s]: return False
        if new_s != 'R' and old_s == 'R':
            streak = 1
            cd = d - 1
            while cd >= 0 and current_roster[n][cd] != 'R': streak += 1; cd -= 1
            cd = d + 1
            while cd < D and current_roster[n][cd] != 'R': streak += 1; cd += 1
            if streak > MAX_CONSECUTIVE: return False
        return True
        
    def delta_cost(n, old_s, new_s):
        om, oa, oe = m_cnt[n], a_cnt[n], e_cnt[n]
        omu = (om + oa + oe) / 3.0
        oc = 3.0 * ((om - omu)**2 + (oa - omu)**2 + (oe - omu)**2)
        nm = om - (1 if old_s in ('M','B') else 0) + (1 if new_s in ('M','B') else 0)
        na = oa - (1 if old_s in ('A','B') else 0) + (1 if new_s in ('A','B') else 0)
        ne = oe - (1 if old_s == 'E' else 0) + (1 if new_s == 'E' else 0)
        nmu = (nm + na + ne) / 3.0
        nc = 3.0 * ((nm - nmu)**2 + (na - nmu)**2 + (ne - nmu)**2)
        return nc - oc, nm, na, ne
        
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
    total_sa_time = max(0.1, deadline - sa_start_time)
    T_init = 8.0
    T_min = 0.01
    iters = 0
    last_improve_time = time.time()
    roster_sa = [list(r) for r in best_roster]

    def accept_move(td, sa_mode):
        return (td < 0 or random.random() < math.exp(-td / max(0.001, temp))) if sa_mode else (td < -0.001)

    def commit_move(td, updates, sa_mode):
        nonlocal current_cost, best_cost, best_roster, last_improve_time
        for n, nm, na, ne in updates:
            m_cnt[n], a_cnt[n], e_cnt[n] = nm, na, ne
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
        feas_r = [nr for nr in r_on_d if can_shift_sa(nr, to_r, 'R', d, roster_sa)]
        if not feas_r:
            return False
        for nb in b_on_d:
            if can_shift_sa(nb, to_b, 'B', d, roster_sa):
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
        if not (can_shift_sa(n1, s1, 'M', d, grid) and
                can_shift_sa(n2, s2, 'A', d, grid) and
                can_shift_sa(n3, s3, 'E', d, grid)):
            return False
        dc1, nm1, na1, ne1 = delta_cost(n1, 'M', s1)
        dc2, nm2, na2, ne2 = delta_cost(n2, 'A', s2)
        dc3, nm3, na3, ne3 = delta_cost(n3, 'E', s3)
        td = dc1 + dc2 + dc3
        if accept_move(td, sa_mode):
            grid[n1][d] = s1; grid[n2][d] = s2; grid[n3][d] = s3
            commit_move(td, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2), (n3, nm3, na3, ne3)), sa_mode)
            return True
        return False

    def try_swap2(grid, d, n1, n2, sa_mode):
        s1, s2 = grid[n1][d], grid[n2][d]
        if s1 != s2 and can_shift_sa(n1, s2, s1, d, grid) and can_shift_sa(n2, s1, s2, d, grid):
            dc1, nm1, na1, ne1 = delta_cost(n1, s1, s2)
            dc2, nm2, na2, ne2 = delta_cost(n2, s2, s1)
            td = dc1 + dc2
            if accept_move(td, sa_mode):
                grid[n1][d], grid[n2][d] = s2, s1
                commit_move(td, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), sa_mode)
                return True
        return False
    
    surgical_days = [dd for dd in range(D) if days[dd] == 'S']
    has_surgical = len(surgical_days) > 0 and Ns >= 1 and N >= 2

    swap_wheel = []
    if has_surgical:
        swap_wheel.extend(['merge_split'] * 2)
    if D >= 2:
        swap_wheel.extend(['cross_day_trade'] * 4)
        swap_wheel.append('cross_day_bridge')
    swap_wheel.extend(['cycle3'] * 2)
    swap_wheel.extend(['consolidation'] * 3)
    swap_wheel.extend(['rebalancing'] * 3)
    swap_wheel.extend(['standard'] * 6)
    wheel_len = len(swap_wheel)

    epoch_len = max(20000, min(100000, N * D * 45))
    if total_sa_time < 3.0:
        epoch_len = min(epoch_len, max(12000, int(total_sa_time * 35000)))
    epoch_iters = 0
    epoch_T = T_init
    epoch_start_best = best_cost
    no_improve_epochs = 0
    total_reheats = 0
    max_reheats = 10
    sa_stagnation_limit = min(total_sa_time * 0.45, 5.0)
    sa_hard_deadline = deadline - min(0.8, total_sa_time * 0.08)

    while best_cost > target_lb + 0.001:
        iters += 1
        epoch_iters += 1

        if not (iters & 511):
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
                            for ns in resting_surg:
                                if merged: break
                                for nm in m_on_d:
                                    if merged: break
                                    for na in a_on_d:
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
                        n1 = max(r_on_d1, key=lambda n: -shift_excess(n, s)) if random.random() < 0.7 else random.choice(r_on_d1)
                        n2 = max(s_on_d2, key=lambda n: shift_excess(n, s)) if random.random() < 0.7 else random.choice(s_on_d2)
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
            n1_cand = -1
            for _ in range(4):
                c = random.randint(0, N - 1)
                if m_cnt[c] + a_cnt[c] + e_cnt[c] > 0 and nurse_var(c) > 0:
                    n1_cand = c
                    break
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

            w1 = [n for n in range(N) if roster_sa[n][d1] != 'R' and roster_sa[n][d2] == 'R' and not is_on_leave[n][d2]]
            w2 = [n for n in range(N) if roster_sa[n][d1] == 'R' and not is_on_leave[n][d1] and roster_sa[n][d2] != 'R']
            if w1 and w2:
                n1 = n1_cand if n1_cand in w1 else random.choice(w1)
                n2 = random.choice(w2)
                s1 = roster_sa[n1][d1]
                s2 = roster_sa[n2][d2]
                h7_ok = True
                if days[d1] == 'S' and s1 == 'B' and s2 != 'B':
                    if sum(1 for n in range(Ns) if roster_sa[n][d1] == 'B') < 2: h7_ok = False
                if days[d2] == 'S' and s2 == 'B' and s1 != 'B':
                    if sum(1 for n in range(Ns) if roster_sa[n][d2] == 'B') < 2: h7_ok = False
                if h7_ok and can_set_two_days(n1, d1, 'R', d2, s2, roster_sa) and can_set_two_days(n2, d1, s1, d2, 'R', roster_sa):
                    dc1, nm1, na1, ne1 = delta_cost(n1, s1, s2)
                    dc2, nm2, na2, ne2 = delta_cost(n2, s2, s1)
                    total_delta = dc1 + dc2
                    if accept_move(total_delta, True):
                        roster_sa[n1][d1] = 'R'; roster_sa[n1][d2] = s2
                        roster_sa[n2][d1] = s1; roster_sa[n2][d2] = 'R'
                        commit_move(total_delta, ((n1, nm1, na1, ne1), (n2, nm2, na2, ne2)), True)

        elif current_swap == 'cycle3':
            d = random.randint(0, D - 1)
            m_on_d = [n for n in range(N) if roster_sa[n][d] == 'M']
            a_on_d = [n for n in range(N) if roster_sa[n][d] == 'A']
            e_on_d = [n for n in range(N) if roster_sa[n][d] == 'E']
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
                        donors = [n for n in range(N) if roster_sa[n][d] == want_shift]
                        if donors and can_shift_sa(n1, want_shift, 'R', d, roster_sa):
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
            if random.random() < 0.75 and N >= 4:
                c1, c2, c3, c4 = random.sample(range(N), 4)
                n1 = c1 if nurse_var(c1) > nurse_var(c2) else c2
                n2 = c3 if nurse_var(c3) > nurse_var(c4) else c4
                if n1 == n2: n1, n2 = random.sample(range(N), 2)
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
            epoch_T = max(0.8, T_init * (0.7 ** total_reheats))
            roster_sa = [list(r) for r in best_roster]
            current_cost = best_cost
            recount_counts(roster_sa)
                
    roster_final = best_roster
    recount_counts(roster_final)

    cleanup_deadline = min(start_time + T * 0.98, time.time() + 1.5)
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
                
    solution = {f"N{i}_{j}": roster_final[i][j] for i in range(N) for j in range(D)}
    with open(output_file, 'w') as f:
        json.dump(solution, f, indent=4)

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])