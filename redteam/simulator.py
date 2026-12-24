"""A second blackjack simulator, written from the rules and not from the package's code.

It exists to attack the detector, so it shares nothing with countwatch/sim.py: a mistake
would have to be made twice to go unnoticed.

Ranks are 1..10 for blackjack value (1=ace); the card log keeps 13 ranks (1..13).
Every table is simulated card by card with cut card, burn card, splits, doubles and insurance.
"""

import numpy as np
from numba import njit

# ---- player parameter columns ----
NAMES = """bet base spread tc_lo tc_hi round_tc follow noise_p cov_jump cov_win off_top
sys count_err err ins_mode ins_p dev play_style enter leave two_spot sit_p back_p stop_loss
stop_win p1 p2 p3 join quit est_half leave_shoe""".split()
C = {n: i for i, n in enumerate(NAMES)}

# written out as constants so numba can see them
(
    P_bet,
    P_base,
    P_spread,
    P_tc_lo,
    P_tc_hi,
    P_round_tc,
    P_follow,
    P_noise_p,
    P_cov_jump,
    P_cov_win,
    P_off_top,
    P_sys,
    P_count_err,
    P_err,
    P_ins_mode,
    P_ins_p,
    P_dev,
    P_play_style,
    P_enter,
    P_leave,
    P_two_spot,
    P_sit_p,
    P_back_p,
    P_stop_loss,
    P_stop_win,
    P_p1,
    P_p2,
    P_p3,
    P_join,
    P_quit,
    P_est_half,
    P_leave_shoe,
) = range(32)
NP = len(NAMES)

# bet policies
(
    FLAT,
    RANDOM,
    MARTINGALE,
    PAROLI,
    P1326,
    OSCAR,
    DALEMBERT,
    COUNTER,
    CHASER,
    DRIFT,
    DEPTH,
    LOWCARDS,
    DEALERBUST,
    NEWSHOE,
    BIGPLAYER,
    CARDMEM,
    SHOEPRESS,
    HOTHAND,
    COPYCAT,
) = range(19)
SYSTEMS = np.array(
    [  # rank  A    2   3   4   5   6   7   8   9   10
        [-1, 1, 1, 1, 1, 1, 0, 0, 0, -1],  # 0 Hi-Lo
        [-1, 1, 1, 1, 1, 1, 1, 0, 0, -1],  # 1 KO (unbalanced)
        [0, 0, 1, 1, 1, 1, 0, 0, 0, -1],  # 2 Hi-Opt I
        [0, 1, 1, 2, 2, 2, 1, 0, -1, -2],  # 3 Omega II
        [-1, 0.5, 1, 1, 1.5, 1, 0.5, 0, -0.5, -1],  # 4 Wong Halves
        [-1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 5 Ace-Five
        [-1, 1, 1, 1, 1, 1, 0.5, 0, 0, -1],
    ],
    float,
)  # 6 Red-7 (average of red/black 7), 2 approximated
SYS_SCALE = SCALE = np.array([1, 1, 1, 0.5, 1, 2.2, 1.0])  # put each system's true count on a Hi-Lo-like scale


def player(**k):
    v = np.zeros(NP)
    d = dict(
        base=25,
        spread=1,
        tc_lo=1,
        tc_hi=4,
        follow=1,
        noise_p=0,
        cov_jump=0,
        enter=-99,
        leave=-99,
        stop_loss=0,
        stop_win=0,
        join=0,
        quit=10**9,
        est_half=1,
    )
    d.update(k)
    for a, b in d.items():
        v[C[a]] = b
    return v


# ---- basic strategy, 4-8 decks S17 DAS. codes: H0 S1 D2(else hit) d3(else stand) P4 R5(else hit)
HARD = {
    4: "HHHHHHHHHH",
    5: "HHHHHHHHHH",
    6: "HHHHHHHHHH",
    7: "HHHHHHHHHH",
    8: "HHHHHHHHHH",
    9: "HDDDDHHHHH",
    10: "DDDDDDDDHH",
    11: "DDDDDDDDDH",
    12: "HHSSSHHHHH",
    13: "SSSSSHHHHH",
    14: "SSSSSHHHHH",
    15: "SSSSSHHHRH",
    16: "SSSSSHHRRR",
    17: "S" * 10,
    18: "S" * 10,
    19: "S" * 10,
    20: "S" * 10,
    21: "S" * 10,
}
SOFT = {
    12: "HHHHHHHHHH",
    13: "HHHDDHHHHH",
    14: "HHHDDHHHHH",
    15: "HHDDDHHHHH",
    16: "HHDDDHHHHH",
    17: "HDDDDHHHHH",
    18: "SddddSSHHH",
    19: "S" * 10,
    20: "S" * 10,
    21: "S" * 10,
}
PAIR = {
    1: "P" * 10,
    2: "PPPPPPHHHH",
    3: "PPPPPPHHHH",
    4: "HHHPPHHHHH",
    5: "DDDDDDDDHH",
    6: "PPPPPHHHHH",
    7: "PPPPPPHHHH",
    8: "P" * 10,
    9: "PPPPPSPPSS",
    10: "S" * 10,
}
_c = {"H": 0, "S": 1, "D": 2, "d": 3, "P": 4, "R": 5}


def _tab(d, n):
    t = np.zeros((n, 11), np.int8)
    for k, s in d.items():
        for j, ch in enumerate(s):
            up = j + 2 if j < 9 else 1
            t[k, up] = _c[ch]
    return t


THARD, TSOFT, TPAIR = _tab(HARD, 22), _tab(SOFT, 22), _tab(PAIR, 11)
# hard-total index plays: total, up, index, action at/above, action below (Hi-Lo true count)
IDX = np.array(
    [
        [16, 10, 0, 1, 0],
        [15, 10, 4, 1, 0],
        [10, 10, 4, 2, 0],
        [12, 3, 2, 1, 0],
        [12, 2, 3, 1, 0],
        [11, 1, 1, 2, 0],
        [9, 2, 1, 2, 0],
        [10, 1, 4, 2, 0],
        [9, 7, 3, 2, 0],
        [16, 9, 5, 1, 0],
        [13, 2, -1, 1, 0],
        [12, 4, 0, 1, 0],
        [12, 5, -2, 1, 0],
        [12, 6, -1, 1, 0],
        [13, 3, -2, 1, 0],
    ],
    float,
)

# rules vector
R_DECKS, R_PEN, R_H17, R_DAS, R_LS, R_RSA, R_BJ, R_MIN, R_MAX, R_CSM = range(10)


def rules(decks=6, pen=0.75, h17=0, das=1, ls=0, rsa=0, bj=1.5, tmin=25, tmax=2000, csm=0):
    return np.array([decks, pen, h17, das, ls, rsa, bj, tmin, tmax, csm], float)


@njit(cache=True)
def _shuffle(shoe):
    for i in range(len(shoe) - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        shoe[i], shoe[j] = shoe[j], shoe[i]


@njit(cache=True)
def _tot(cards, n):
    s = 0
    a = 0
    for i in range(n):
        s += cards[i]
        a += cards[i] == 1
    if a and s + 10 <= 21:
        return s + 10, True
    return s, False


@njit(cache=True)
def own_metric(s, rc, D, dr):
    if s == 1:
        return 1 + (rc - 4 * D + 8) * 3 / 8.0
    if s == 6:
        return (rc - 2 * (D - dr)) / dr
    return rc / dr * SCALE[s]


@njit(cache=True)
def simulate(seed, P, rules, n_rounds, log, THARD, TSOFT, TPAIR, IDX, SYSTEMS, SYS_SCALE):
    """One table for n_rounds. Returns per-round, per-round-seat, card and decision logs."""
    np.random.seed(seed)
    ns = P.shape[0]
    D = int(rules[0])
    N = 52 * D
    shoe = np.zeros(N, np.int64)
    for i in range(N):
        shoe[i] = i % 13 + 1
    _shuffle(shoe)
    pos = 1  # burn card, unseen
    cut = int(N * rules[1])
    true_rc = 0.0
    seen = 0
    rc = np.zeros(ns)  # each player's own running count
    # logs
    L = n_rounds if log else 1
    r_shoe = np.zeros(L, np.int64)
    r_tc = np.zeros(L)
    r_rc = np.zeros(L)
    r_seen = np.zeros(L, np.int64)
    s_bet = np.zeros((L, ns))
    s_net = np.zeros((L, ns))
    s_ins = np.zeros((L, ns), np.int8)
    s_ntc = np.zeros((L, ns))
    s_spots = np.zeros((L, ns), np.int8)
    CMAX = L * (ns + 1) * 6 + 100
    c_rank = np.zeros(CMAX, np.int8)
    c_round = np.zeros(CMAX, np.int32)
    c_own = np.zeros(CMAX, np.int8)
    c_hole = np.zeros(CMAX, np.int8)
    nc = 0
    d_i = np.zeros((CMAX, 9), np.int32)
    d_tc = np.zeros(CMAX)
    nd = 0
    tot_net = np.zeros(ns)
    tot_sq = np.zeros(ns)
    tot_bet = np.zeros(ns)
    hands = np.zeros(ns)
    # state
    last_bet = np.zeros(ns)
    last_res = np.zeros(ns, np.int64)
    streak = np.zeros(ns, np.int64)
    lvl = np.ones(ns)
    prof = np.zeros(ns)
    seq = np.zeros(ns)
    active = np.zeros(ns, np.bool_)
    gone = np.zeros(ns, np.bool_)
    skip_shoe = np.full(ns, -1)
    for p in range(ns):
        lvl[p] = 1.0
        last_bet[p] = 0.0
    lows_last = 0.0
    dealer_bust = False
    shoe_id = 0
    shoe_net = np.zeros(ns)
    new_shoe = True
    hc = np.zeros((ns, 8, 22), np.int64)
    hn = np.zeros((ns, 8), np.int64)
    nh = np.zeros(ns, np.int64)
    hb = np.zeros((ns, 8))
    hstate = np.zeros((ns, 8), np.int64)
    bets = np.zeros(ns)
    ins = np.zeros(ns)
    nspots = np.ones(ns)
    last_net = np.zeros(ns)
    mem = np.zeros(ns)
    ord13 = np.zeros(80, np.int64)
    for r in range(n_rounds):
        if pos >= cut or rules[9] > 0:
            _shuffle(shoe)
            pos = 1
            true_rc = 0.0
            seen = 0
            rc[:] = 0
            shoe_id += 1
            new_shoe = True
            shoe_net[:] = 0
        rem = (N - seen) / 52.0
        tc = true_rc / rem
        # ---- bets, decided from information visible before the deal ----
        for p in range(ns):
            q = P[p]
            bets[p] = 0
            ins[p] = 0
            nh[p] = 0
            if r < q[P_join] or r >= q[P_quit] or gone[p]:
                continue
            dr = rem
            if q[P_est_half] > 0:
                dr = max(0.5, np.round(rem * 2) / 2)
            s = int(q[P_sys])
            if s == 1 or s == 6:  # unbalanced: bet by running count, IRC removes pivot
                m = (rc[p] - 2 * (D - rem)) / dr if s == 6 else ((rc[p] - 4 * D + 4) + 4) / 2.2 + 0.0
                if s == 1:
                    # KO key count (-4 with IRC -20 in six decks) is about TC+1, pivot +4 is TC+4
                    m = 1 + (rc[p] - 4 * D + 4 + 4) * 3 / 8.0
            else:
                m = rc[p] / dr * SYS_SCALE[s]
            if q[P_count_err] > 0:
                m += np.random.normal() * q[P_count_err]
            s_n = m
            # presence
            if skip_shoe[p] == shoe_id:
                active[p] = False
                continue
            if q[P_enter] > -90 or q[P_leave] > -90:
                if active[p]:
                    if q[P_leave] > -90 and m < q[P_leave] and not (new_shoe and q[P_enter] <= -90):
                        active[p] = False
                        if q[P_leave_shoe] > 0:
                            skip_shoe[p] = shoe_id
                elif q[P_enter] <= -90:
                    active[p] = new_shoe or m >= q[P_leave] + 1
                else:
                    active[p] = m >= q[P_enter]
            elif q[P_sit_p] > 0:
                if active[p]:
                    active[p] = np.random.random() >= q[P_sit_p]
                else:
                    active[p] = np.random.random() < q[P_back_p]
            else:
                active[p] = True
            if not active[p]:
                continue
            base = q[P_base]
            k = int(q[P_bet])
            lo = rules[7]
            u = 1.0
            S = q[P_spread]
            if k == RANDOM:
                u = 1 + np.random.random() * (S - 1)
                if q[P_p1] > 0 and last_bet[p] > 0 and np.random.random() > q[P_p1]:
                    u = last_bet[p] / base
            elif k == MARTINGALE:
                if last_res[p] < 0:
                    lvl[p] = lvl[p] * 2 if lvl[p] * 2 <= S else 1
                elif last_res[p] > 0:
                    lvl[p] = 1
                u = lvl[p]
            elif k == PAROLI:
                if last_res[p] > 0:
                    lvl[p] = lvl[p] * 2 if lvl[p] * 2 <= S else 1
                elif last_res[p] < 0:
                    lvl[p] = 1
                u = lvl[p]
            elif k == P1326:
                if last_res[p] > 0:
                    seq[p] = (seq[p] + 1) % 4
                elif last_res[p] < 0:
                    seq[p] = 0
                u = (1.0, 3.0, 2.0, 6.0)[int(seq[p])]
            elif k == OSCAR:
                if last_bet[p] > 0:
                    seq[p] += last_net[p] / base
                    if seq[p] >= 1:
                        seq[p] = 0
                        lvl[p] = 1
                    elif last_res[p] > 0:
                        lvl[p] = min(lvl[p] + 1, 1 - seq[p], S)
                u = max(1.0, lvl[p])
            elif k == DALEMBERT:
                if last_res[p] < 0:
                    lvl[p] = min(S, lvl[p] + 1)
                elif last_res[p] > 0:
                    lvl[p] = max(1, lvl[p] - 1)
                u = lvl[p]
            elif k == COUNTER or k == BIGPLAYER:
                x = m
                if q[P_round_tc] == 1:
                    x = np.floor(m)
                elif q[P_round_tc] == 2:
                    x = np.round(m)
                f = (x - q[P_tc_lo]) / max(1e-9, q[P_tc_hi] - q[P_tc_lo])
                f = min(1.0, max(0.0, f))
                u = 1 + f * (S - 1)
                if k == BIGPLAYER:
                    u = S
                if q[P_follow] < 1 and np.random.random() > q[P_follow]:
                    u = last_bet[p] / base if last_bet[p] > 0 else 1.0
                if new_shoe and q[P_off_top] > 0:
                    u = q[P_off_top]
                if last_bet[p] > 0:
                    lb = last_bet[p] / base
                    if q[P_cov_win] > 0:
                        if u > lb and last_res[p] <= 0:
                            u = lb
                        if u < lb and last_res[p] > 0:
                            u = lb
                    if q[P_cov_jump] > 0:
                        u = min(u, lb * q[P_cov_jump])
                        u = max(u, lb / q[P_cov_jump])
            elif k == CHASER:  # raises when behind overall, by how far behind
                u = 1 + (S - 1) * min(1.0, max(0.0, -prof[p] / (base * q[P_p1])))
            elif k == DRIFT:  # presses up through the night
                u = 1 + (S - 1) * min(1.0, (r - q[P_join]) / q[P_p1])
                u *= np.exp(np.random.normal() * 0.15)
            elif k == DEPTH:  # bets more deeper into the shoe
                u = 1 + (S - 1) * min(1.0, seen / (N * rules[1]))
                u *= np.exp(np.random.normal() * 0.15)
            elif k == LOWCARDS:  # hunch: "lots of small cards last hand, tens are due"
                u = 1 + (S - 1) * min(1.0, max(0.0, lows_last / q[P_p1]))
            elif (
                k == CARDMEM
            ):  # remembers small-v-big cards over recent rounds: p1 scale, p2 memory 0-1, p3 chance to act
                if last_bet[p] == 0 or np.random.random() < q[P_p3]:
                    lvl[p] = 1 + (S - 1) * min(1.0, max(0.0, mem[p] / q[P_p1]))
                u = lvl[p]
            elif k == COPYCAT:  # friend who copies how much seat p1 raised last round, with chance p3
                z = int(q[P_p1])
                if last_bet[z] > 0 and np.random.random() < q[P_p3]:
                    lvl[p] = min(S, last_bet[z] / P[z, P_base])
                u = lvl[p]
            elif k == DEALERBUST:
                u = S if dealer_bust else 1.0
            elif k == NEWSHOE:  # starts each shoe small, presses while winning the shoe
                u = 1 + (S - 1) * min(1.0, max(0.0, shoe_net[p] / (base * q[P_p1])))
            elif k == SHOEPRESS:  # big first hands then settles
                u = S if seen < 60 else 1.0
            elif k == HOTHAND:  # up on wins, down on losses, sticky and sloppy
                if last_res[p] > 0 and np.random.random() < q[P_p1]:
                    lvl[p] = min(S, lvl[p] * 1.5)
                elif last_res[p] < 0 and np.random.random() < q[P_p1]:
                    lvl[p] = max(1.0, lvl[p] / 1.5)
                u = lvl[p]
            if q[P_noise_p] > 0 and np.random.random() < q[P_noise_p]:
                u = 1 + np.random.random() * (max(S, 2.0) - 1)
            b = np.round(base * u / 5) * 5
            b = min(rules[8], max(lo, b))
            bets[p] = b
            nsp = 1
            if q[P_two_spot] > 0 and m >= q[P_two_spot]:
                nsp = 2
            nh[p] = nsp
            nspots[p] = nsp
            for h in range(nsp):
                hb[p, h] = b
                hn[p, h] = 0
                hstate[p, h] = 0
            if log:
                s_bet[r, p] = b
                s_ntc[r, p] = s_n
                s_spots[r, p] = nsp
        if log:
            r_shoe[r] = shoe_id
            r_tc[r] = tc
            r_rc[r] = true_rc
            r_seen[r] = seen
        # ---- deal ----
        round_low = 0.0
        ndl = 0
        dc = np.zeros(22, np.int64)
        hole13 = 0
        for pas in range(2):
            for p in range(ns):
                for h in range(nh[p]):
                    c = shoe[pos]
                    pos += 1
                    v = min(c, 10)
                    hc[p, h, hn[p, h]] = v
                    hn[p, h] += 1
                    t = 1.0 if 2 <= v <= 6 else (-1.0 if v == 10 or v == 1 else 0.0)
                    true_rc += t
                    seen += 1
                    round_low += t
                    for z in range(ns):
                        rc[z] += SYSTEMS[int(P[z, P_sys]), v - 1]
                    if log:
                        c_rank[nc] = c
                        c_round[nc] = r
                        c_own[nc] = p
                        nc += 1
            c = shoe[pos]
            pos += 1
            dc[ndl] = min(c, 10)
            ndl += 1
            if pas == 0:
                v = min(c, 10)
                t = 1.0 if 2 <= v <= 6 else (-1.0 if v == 10 or v == 1 else 0.0)
                true_rc += t
                seen += 1
                round_low += t
                for z in range(ns):
                    rc[z] += SYSTEMS[int(P[z, P_sys]), v - 1]
                if log:
                    c_rank[nc] = c
                    c_round[nc] = r
                    c_own[nc] = -1
                    nc += 1
            else:
                hole13 = c
        up = dc[0]
        dbj = (dc[0] == 1 and dc[1] == 10) or (dc[0] == 10 and dc[1] == 1)
        if up == 1:
            for p in range(ns):
                if nh[p] == 0:
                    continue
                q = P[p]
                mo = int(q[P_ins_mode])
                take = False
                s = int(q[P_sys])
                dr = max(0.5, (N - seen) / 52.0)
                if mo == 1:
                    take = np.random.random() < q[P_ins_p]
                elif mo == 2:
                    take = own_metric(s, rc[p], D, dr) >= 3
                elif mo == 3:  # insures good hands and blackjacks, a common civilian habit
                    tt, _ = _tot(hc[p, 0], 2)
                    take = tt >= 20 and np.random.random() < q[P_ins_p]
                elif mo == 4:  # insures when the bet is big
                    take = bets[p] >= 3 * q[P_base] or np.random.random() < q[P_ins_p]
                if take:
                    ins[p] = bets[p] / 2 * nh[p]
                if log:
                    s_ins[r, p] = 2 if take else 1
        # ---- play ----
        alive = False
        if not dbj:
            for p in range(ns):
                q = P[p]
                s = int(q[P_sys])
                dev = q[P_dev] > 0
                first = nh[p]
                h = 0
                while h < nh[p]:
                    split_h = hstate[p, h] >= 10
                    if hstate[p, h] == 11:  # split ace, one card (already dealt)
                        if not (rules[5] > 0 and hc[p, h, 1] == 1 and nh[p] < 4):
                            alive = True
                            h += 1
                            continue
                    while True:
                        n = hn[p, h]
                        tt, soft = _tot(hc[p, h], n)
                        if tt >= 21:
                            break
                        can2 = n == 2 and hstate[p, h] != 11 and (not split_h or rules[3] > 0)
                        pair = n == 2 and hc[p, h, 0] == hc[p, h, 1] and nh[p] < 4
                        if hstate[p, h] == 11 and not (pair and rules[5] > 0):
                            break
                        a = THARD[tt, up] if not soft else TSOFT[tt, up]
                        if pair:
                            a = TPAIR[hc[p, h, 0], up]
                        dr = max(0.5, (N - seen) / 52.0)
                        ptc = own_metric(s, rc[p], D, dr)
                        if dev and not soft and a != 4:
                            for i in range(IDX.shape[0]):
                                if IDX[i, 0] == tt and IDX[i, 1] == up:
                                    if a == 5 and n == 2 and rules[4] > 0 and not split_h:
                                        break
                                    a = int(IDX[i, 3]) if ptc >= IDX[i, 2] else int(IDX[i, 4])
                        st = int(q[P_play_style])
                        if st == 1 and not soft and tt >= 12 and a == 0:
                            a = 1  # never busts
                        elif st == 2 and a != 4:
                            a = 0 if tt < 17 else 1  # mimics the dealer
                        elif st == 3 and tt == 16 and up == 10 and not soft and a != 4:
                            a = 1 if np.random.random() < 0.5 else 0
                        if q[P_err] > 0 and np.random.random() < q[P_err]:
                            if a == 0 and (soft or tt >= 12):
                                a = 1
                            elif a == 1 and tt < 17:
                                a = 0
                            elif a >= 2:
                                a = 0 if tt < 17 else 1
                        if a == 5:
                            if n == 2 and rules[4] > 0 and not split_h:
                                a = 5
                            else:
                                a = 0
                        if a == 2 and not can2:
                            a = 0
                        if a == 3:
                            a = 2 if can2 else 1
                        if hstate[p, h] == 11 and a != 4:
                            break
                        if log and nd < CMAX:
                            d_i[nd, 0] = r
                            d_i[nd, 1] = p
                            d_i[nd, 2] = h
                            d_i[nd, 3] = tt
                            d_i[nd, 4] = soft
                            d_i[nd, 5] = pair
                            d_i[nd, 6] = up
                            d_i[nd, 7] = n
                            d_i[nd, 8] = a
                            d_tc[nd] = true_rc / ((N - seen) / 52.0)
                            nd += 1
                        if a == 1:
                            break
                        if a == 5:
                            hstate[p, h] = -5
                            break
                        if a == 4:
                            g = nh[p]
                            nh[p] += 1
                            hb[p, g] = hb[p, h]
                            hc[p, g, 0] = hc[p, h, 1]
                            hn[p, g] = 1
                            hn[p, h] = 1
                            f = 11 if hc[p, h, 0] == 1 else 10
                            hstate[p, h] = f
                            hstate[p, g] = f
                            split_h = True
                            for w in (h, g):
                                c = shoe[pos]
                                pos += 1
                                v = min(c, 10)
                                hc[p, w, 1] = v
                                hn[p, w] = 2
                                t = 1.0 if 2 <= v <= 6 else (-1.0 if v == 10 or v == 1 else 0.0)
                                true_rc += t
                                seen += 1
                                round_low += t
                                for z in range(ns):
                                    rc[z] += SYSTEMS[int(P[z, P_sys]), v - 1]
                                if log:
                                    c_rank[nc] = c
                                    c_round[nc] = r
                                    c_own[nc] = p
                                    nc += 1
                            continue
                        c = shoe[pos]
                        pos += 1
                        v = min(c, 10)
                        hc[p, h, n] = v
                        hn[p, h] += 1
                        t = 1.0 if 2 <= v <= 6 else (-1.0 if v == 10 or v == 1 else 0.0)
                        true_rc += t
                        seen += 1
                        round_low += t
                        for z in range(ns):
                            rc[z] += SYSTEMS[int(P[z, P_sys]), v - 1]
                        if log:
                            c_rank[nc] = c
                            c_round[nc] = r
                            c_own[nc] = p
                            nc += 1
                        if a == 2:
                            hb[p, h] *= 2
                            break
                    tt, _ = _tot(hc[p, h], hn[p, h])
                    nat = tt == 21 and hn[p, h] == 2 and hstate[p, h] < 10
                    if tt <= 21 and hstate[p, h] != -5 and not nat:
                        alive = True
                    h += 1
        # dealer hole card is always exposed, then draws if a hand is live
        c = hole13
        v = min(c, 10)
        t = 1.0 if 2 <= v <= 6 else (-1.0 if v == 10 or v == 1 else 0.0)
        true_rc += t
        seen += 1
        round_low += t
        for z in range(ns):
            rc[z] += SYSTEMS[int(P[z, P_sys]), v - 1]
        if log:
            c_rank[nc] = c
            c_round[nc] = r
            c_own[nc] = -1
            c_hole[nc] = 1
            nc += 1
        dt, dsoft = _tot(dc, ndl)
        if alive:
            while dt < 17 or (dt == 17 and dsoft and rules[2] > 0):
                c = shoe[pos]
                pos += 1
                v = min(c, 10)
                dc[ndl] = v
                ndl += 1
                t = 1.0 if 2 <= v <= 6 else (-1.0 if v == 10 or v == 1 else 0.0)
                true_rc += t
                seen += 1
                round_low += t
                for z in range(ns):
                    rc[z] += SYSTEMS[int(P[z, P_sys]), v - 1]
                if log:
                    c_rank[nc] = c
                    c_round[nc] = r
                    c_own[nc] = -1
                    nc += 1
                dt, dsoft = _tot(dc, ndl)
        dealer_bust = dt > 21
        lows_last = round_low
        for z in range(ns):
            mem[z] = mem[z] * P[z, P_p2] + round_low
        new_shoe = False
        # ---- settle ----
        for p in range(ns):
            if bets[p] == 0:
                continue
            net = 0.0
            if ins[p] > 0:
                net += 2 * ins[p] if dbj else -ins[p]
            for h in range(nh[p]):
                tt, _ = _tot(hc[p, h], hn[p, h])
                b = hb[p, h]
                nat = tt == 21 and hn[p, h] == 2 and hstate[p, h] < 10
                if dbj:
                    net += 0 if nat else -b
                elif nat:
                    net += b * rules[6]
                elif hstate[p, h] == -5:
                    net -= b / 2
                elif tt > 21:
                    net -= b
                elif dt > 21 or tt > dt:
                    net += b
                elif tt < dt:
                    net -= b
            last_net[p] = net
            last_bet[p] = bets[p]
            last_res[p] = 1 if net > 0 else (-1 if net < 0 else 0)
            streak[p] = streak[p] + last_res[p] if streak[p] * last_res[p] >= 0 else last_res[p]
            prof[p] += net
            shoe_net[p] += net
            tot_net[p] += net
            tot_sq[p] += (net / bets[p]) ** 2
            tot_bet[p] += bets[p] * nspots[p]
            hands[p] += 1
            if log:
                s_net[r, p] = net
            q = P[p]
            if (q[P_stop_loss] > 0 and prof[p] <= -q[P_stop_loss] * q[P_base]) or (
                q[P_stop_win] > 0 and prof[p] >= q[P_stop_win] * q[P_base]
            ):
                gone[p] = True
    return (
        (r_shoe, r_tc, r_rc, r_seen),
        (s_bet, s_net, s_ins, s_ntc, s_spots),
        (c_rank[:nc], c_round[:nc], c_own[:nc], c_hole[:nc]),
        (d_i[:nd], d_tc[:nd]),
        (tot_net, tot_sq, tot_bet, hands),
    )


def run(seed, players, rls=None, n_rounds=400, log=True):
    return simulate(
        seed,
        np.array(players),
        rules() if rls is None else rls,
        n_rounds,
        log,
        THARD,
        TSOFT,
        TPAIR,
        IDX,
        SYSTEMS,
        SYS_SCALE,
    )
