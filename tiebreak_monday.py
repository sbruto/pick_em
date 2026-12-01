#!/usr/bin/env python
"""Sunday-night / Monday-morning tiebreak optimizer.

By Monday the week's picks are locked except the Monday game, so we know exactly who is
tied with (or within reach of) Hannah. Pick her tiebreak number against that group.

    python tiebreak_monday.py --week 7 --total 44.3 --fav DAL --dog PHI --p-fav 0.66 \\
        --tied "Justin Broederdorf" "Ralph Llewellyn pSXgla" "Brade Schweitzer" \\
        [--hannah-pick DAL] [--guesses "Brade Schweitzer:44" "Justin Broederdorf:48"] \\
        [--entry Hannah|Sean]

  --tied      rivals currently tied with Hannah at the top (ignore anyone 1+ behind)
  --behind    rivals ONE point behind Hannah (they join the tie only if their Monday pick
              wins and Hannah's loses). Optional.
  --guesses   rivals' tiebreak numbers if visible on the pool page; otherwise each is
              sampled from that rival's own history (league/week_NN.csv tb_vs_vegas)
  --total     this week's vegas total for the Monday game (notebook / email prints it)
  --fav/--dog/--p-fav   Monday game vegas favorite, dog, P(fav) (notebook edge table)

Model: the Monday pick of each rival is predicted from profiles.py (fan teams included).
Actual total = vegas total + a draw from this season's (actual - closing line)
distribution (ESPN closing O/U; right-skewed, mean ~+1). For each candidate number N,
P(Hannah wins the tiebreak) = sum over Monday outcomes of P(outcome) x P(N closest
among the rivals still tied after that outcome). Exact ties on distance split the prize.
"""
import argparse
import csv
import glob
import json
import os
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import profiles as P  # noqa: E402

A_NAME, B_NAME = 'Hannah Brady', 'Sean Bruton'
N_SIM = 40000
# Data-derived prior (sim_data/nfl_totals_prior.json, built from nflverse games.csv,
# regular season 2010-2025, ~4300 games with closing totals): relative key-number weights
# (frequency / 5-point envelope) and the (actual - closing line) distribution.
PRIOR_PATH = os.path.join(HERE, 'sim_data', 'nfl_totals_prior.json')
try:
    _PRIOR = json.load(open(PRIOR_PATH))
    REL_KEY = {int(k): v for k, v in _PRIOR['rel_key_weight'].items()}
    PRIOR_DIFFS = np.array(_PRIOR['diffs'])
except Exception:
    _PRIOR, REL_KEY, PRIOR_DIFFS = None, None, None

# fallback only (approximate, hand-entered) if the prior file is missing
KEY_FREQ = {24: 1.2, 27: 1.4, 30: 1.6, 31: 1.8, 33: 1.7, 34: 2.5, 35: 1.6, 36: 1.8, 37: 3.0,
            38: 2.5, 39: 1.9, 40: 2.7, 41: 3.3, 42: 2.3, 43: 2.9, 44: 3.2, 45: 2.7, 46: 2.3,
            47: 3.1, 48: 2.6, 49: 2.2, 50: 2.4, 51: 2.8, 52: 2.2, 53: 1.7, 54: 2.1, 55: 2.1,
            56: 1.6, 57: 1.5, 58: 1.5, 59: 1.2, 60: 1.2, 61: 1.3, 62: 1.1}


def actual_minus_line(season=2026, weeks=None, cache=os.path.join(HERE, 'league', 'closing_totals.json')):
    """(actual total - closing O/U) for every completed game this season, cached."""
    rows = json.load(open(cache)) if os.path.exists(cache) else []
    have = {(r[0], r[1]) for r in rows}
    H = {'User-Agent': 'Mozilla/5.0'}
    get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30))
    for w in (weeks or range(1, 19)):
        try:
            d = get(f"https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week={w}&dates={season}")
        except Exception:
            break
        if not d['events']:
            break
        new = 0
        for e in d['events']:
            c = e['competitions'][0]
            if not c['status']['type']['completed'] or (w, e['shortName']) in have:
                continue
            tot = sum(int(x['score']) for x in c['competitors'])
            try:
                s = get(f"https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={e['id']}")
                ou = [o.get('overUnder') for o in s.get('pickcenter', []) if o.get('overUnder')]
                if ou:
                    rows.append([w, e['shortName'], tot, float(ou[0])]); new += 1
            except Exception:
                pass
        if new == 0 and any(not e['competitions'][0]['status']['type']['completed'] for e in d['events']):
            break
    json.dump(rows, open(cache, 'w'))
    return np.array([r[2] - r[3] for r in rows])


def key_weight(T):
    """Key-number multiplier ~1.0: each total's long-run frequency divided by a smoothed
    (5-point moving average) envelope, so only the LOCAL clustering remains (2010-2025
    data: bumps at 30/33/37/40/41/43/44/47/51/54/55/58, dips at 31/32/35/38/42/45/46/49/
    53/56/59/60). The overall shape of where totals fall comes from the offset kernel,
    not from here. Outside the table -> 1.0."""
    if REL_KEY:
        return np.array([REL_KEY.get(int(t), 1.0) for t in T])
    ks = sorted(KEY_FREQ)
    f = np.array([KEY_FREQ[k] for k in ks])
    env = np.convolve(np.pad(f, 2, mode='edge'), np.ones(5) / 5, mode='valid')
    rel = dict(zip(ks, f / env))
    w = np.array([rel.get(int(t), 1.0) for t in T])
    # taper to 1.0 at the edges of the table where the estimate is weakest
    lo, hi = ks[0] + 2, ks[-1] - 2
    w = np.where((T < lo) | (T > hi), 1.0, w)
    return w


def offset_distribution(this_season=None):
    """(actual - closing line) sample: the 2010-2025 prior (~4300 games) plus this season's
    games (weighted x5 so the current season has a say but cannot dominate)."""
    parts = []
    if PRIOR_DIFFS is not None:
        parts.append(PRIOR_DIFFS)
    if this_season is not None and len(this_season):
        parts.append(np.repeat(np.asarray(this_season, dtype=float), 5))
    d = np.concatenate(parts) if parts else np.random.default_rng(0).normal(0.5, 13.2, 4000)
    print(f"offset sample: n={len(d)}, mean {d.mean():+.2f}, median {np.median(d):+.1f}, sd {d.std():.1f}, P(over) {np.mean(d > 0):.1%}")
    return d


def default_tiebreak(total, k=3, offsets=range(-15, 16), seed=0):
    """Default when the tie group is not yet known: the integer that maximizes
    P(closest) against k rivals drawn from the league's guess history (k=3 ~ the median
    size of the top-score group so far), with the actual total modeled as an integer with
    key-number weighting. Comes out ~line + 7/8: rivals cluster at/below the line and
    totals skew slightly high, so the open side is above, and the more rivals the
    further out you go (k=2 -> +4, k=5 -> +11). Falls back to floor(total)+5 if the
    league data files are missing. Returns (number, p_win)."""
    try:
        rows = json.load(open(os.path.join(HERE, 'league', 'closing_totals.json')))
        diffs = offset_distribution(np.array([r[2] - r[3] for r in rows]))
        riv = []
        for f in sorted(glob.glob(os.path.join(HERE, 'league', 'week_[0-9][0-9].csv'))):
            for r in csv.DictReader(open(f)):
                if r['tb_vs_vegas'] not in ('', 'None') and r['name'] not in (A_NAME, B_NAME):
                    riv.append(float(r['tb_vs_vegas']))
        riv = np.array(riv)
        assert len(diffs) > 30 and len(riv) > 30
        bw = 2.0 if PRIOR_DIFFS is not None else 4.0
    except Exception:
        return int(np.floor(total)) + 5, None
    rng = np.random.default_rng(seed); n = 30000
    T = np.arange(int(total) - 30, int(total) + 31)
    smooth = np.exp(-0.5 * ((T[:, None] - total - diffs[None, :]) / bw) ** 2).sum(axis=1)
    pT = smooth * key_weight(T); pT /= pT.sum()
    a = rng.choice(T, n, p=pT).astype(float)
    r = np.round(total + rng.choice(riv, (n, k)))
    dr = np.abs(a[:, None] - r).min(axis=1)
    best = (None, -1.0)
    for off in offsets:
        g = int(np.floor(total)) + off
        d = np.abs(a - g)
        p = np.mean(d < dr) + 0.5 * np.mean(d == dr)
        if p > best[1]:
            best = (g, float(p))
    return best


def rival_guess_history(name):
    """That rival's past (tiebreak - vegas total) offsets."""
    return rival_tb_history(name)[1]


def rival_tb_history(name):
    """(raw guesses, offsets from the line) for a rival, oldest first."""
    raw, off = [], []
    for f in sorted(glob.glob(os.path.join(HERE, 'league', 'week_[0-9][0-9].csv'))):
        for r in csv.DictReader(open(f)):
            if r['name'] == name and r['tb_vs_vegas'] not in ('', 'None') and r['tiebreak'] not in ('', 'None'):
                raw.append(float(r['tiebreak'])); off.append(float(r['tb_vs_vegas']))
    return np.array(raw), np.array(off)


def tb_habit(raw, off):
    """'fixed' if the rival's raw numbers vary clearly less than their offsets from the line
    (they write a habitual number, e.g. 37 every week), 'line' if the reverse, else 'either'.
    Found 2026-11-30: ~half the league writes a habitual number regardless of the line."""
    if len(raw) < 3:
        return 'line'
    if raw.std() < 0.85 * off.std():
        return 'fixed'
    if off.std() < 0.85 * raw.std():
        return 'line'
    return 'either'


def sample_guesses(raw, off, total, n, rng):
    """Sample a rival's tiebreak tonight according to their habit. Recent weeks weighted x2."""
    if len(raw) == 0:
        return np.round(total + rng.normal(-1, 7, n)), 'none'
    w = np.linspace(1.0, 2.0, len(raw)); w /= w.sum()
    habit = tb_habit(raw, off)
    i = rng.choice(len(raw), n, p=w)
    if habit == 'fixed':
        g = raw[i] + rng.normal(0, 0.5, n)
    elif habit == 'line':
        g = total + off[i] + rng.normal(0, 1.0, n)
    else:   # mix the two
        use_raw = rng.random(n) < 0.5
        g = np.where(use_raw, raw[i] + rng.normal(0, 0.5, n), total + off[i] + rng.normal(0, 1.0, n))
    return np.round(g), habit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--total', type=float, required=True, help='vegas total for the Monday game')
    ap.add_argument('--fav', required=True); ap.add_argument('--dog', required=True)
    ap.add_argument('--p-fav', type=float, required=True)
    ap.add_argument('--tied', nargs='*', default=[])
    ap.add_argument('--behind', nargs='*', default=[], help='rivals one point behind Hannah')
    ap.add_argument('--guesses', nargs='*', default=[], help='"Name:number" if visible')
    ap.add_argument('--entry', default=A_NAME.split()[0], help='Hannah or Sean')
    ap.add_argument('--our-pick', default=None, help="our Monday pick (default: favorite)")
    args = ap.parse_args()

    us = A_NAME if args.entry.lower().startswith('h') else B_NAME
    our_pick = args.our_pick or args.fav
    rng = np.random.default_rng(0)

    hist = P.load_history()
    profs = P.build_profiles(hist)
    P.CLOSE_BOOST = P.fit_close_boost(hist, profs)
    game = [{'fav': args.fav, 'dog': args.dog, 'p_fav': args.p_fav, 'cbs_fav': 50.0}]

    known = {}
    for g in args.guesses:
        n, v = g.rsplit(':', 1); known[n.strip()] = float(v)

    rivals = []
    for name in args.tied + args.behind:
        pr = profs.get(name)
        p_fav_pick = P.predict({name: pr}, game)[name][0] if pr else 0.7
        raw_h, off_h = rival_tb_history(name)
        rivals.append({'name': name, 'tied': name in args.tied, 'p_fav_pick': p_fav_pick,
                       'known': known.get(name), 'hist': off_h, 'raw': raw_h,
                       'habit': tb_habit(raw_h, off_h)})
    print(f"week {args.week}: {us} vs {len(args.tied)} tied + {len(args.behind)} one back; "
          f"Monday {args.fav} ({args.p_fav:.0%}) vs {args.dog}, vegas total {args.total}, our pick {our_pick}")
    print(f"{'rival':24} {'tied':>4} {'P(picks fav)':>12} {'guess':>7} {'habit':>6}  past numbers")
    for r in rivals:
        g = f"{r['known']:.0f}" if r['known'] is not None else 'sampled'
        print(f"{r['name'][:24]:24} {str(r['tied']):>4} {r['p_fav_pick']:12.2f} {g:>7} {r['habit']:>6}  {r['raw'].astype(int).tolist()}")

    diffs = offset_distribution(actual_minus_line())

    # simulate the actual total as an INTEGER with NFL key-number clustering: a smooth
    # kernel over this season's (actual - line) offsets, re-weighted by the long-run
    # frequency of each final total (37, 41, 44, 47, 51 ... are common; 3/6/7-point
    # scoring makes some totals rare). 93 games is too few to estimate key numbers
    # directly, so the historical prior carries that part.
    T = np.arange(int(args.total) - 30, int(args.total) + 31)
    bw = 2.0 if PRIOR_DIFFS is not None else 4.0
    smooth = np.exp(-0.5 * ((T[:, None] - args.total - diffs[None, :]) / bw) ** 2).sum(axis=1)
    pT = smooth * key_weight(T); pT /= pT.sum()
    actual = rng.choice(T, N_SIM, p=pT).astype(float)
    fav_wins = rng.random(N_SIM) < args.p_fav
    we_win_game = fav_wins if our_pick == args.fav else ~fav_wins
    # each rival: monday pick, whether they end tied with us after the game
    # Final scores relative to our current score: us +1 if our Monday pick wins; a tied rival
    # +1 if theirs wins; a one-back rival -1 + (theirs wins). We can only win if our final
    # score is the maximum; then the tiebreak is among everyone else at that maximum.
    our_final = we_win_game.astype(int)
    finals, guesses = [], []
    for r in rivals:
        picks_fav = rng.random(N_SIM) < r['p_fav_pick']
        r_wins = np.where(picks_fav, fav_wins, ~fav_wins)
        finals.append(r_wins.astype(int) - (0 if r['tied'] else 1))
        if r['known'] is not None:
            guesses.append(np.full(N_SIM, r['known']))
        else:
            guesses.append(sample_guesses(r['raw'], r['hist'], args.total, N_SIM, rng)[0])
    finals = np.array(finals); guesses = np.array(guesses)
    top_ok = our_final >= (finals.max(axis=0) if len(finals) else -9)
    still = (finals == our_final[None, :]) & top_ok[None, :]

    lo, hi = int(np.floor(args.total)) - 15, int(np.ceil(args.total)) + 15
    print(f"\n{'guess':>5} {'P(win tiebreak)':>15}")
    best = (None, -1)
    results = []
    for N in range(lo, hi + 1):
        d = np.abs(actual - N)
        dr = np.where(still, np.abs(actual[None, :] - guesses), np.inf)   # rivals not tied don't compete
        dmin = dr.min(axis=0)
        n_tied_closer = (dr <= dmin + 1e-9).sum(axis=0)
        win = top_ok & (d < dmin)
        split = top_ok & np.isclose(d, dmin) & ~(d < dmin)
        p = win.mean() + (split / (n_tied_closer + 1)).mean()
        results.append((N, p))
        if p > best[1]:
            best = (N, p)
    for N, p in results:
        print(f"{N:>5} {p:15.3f}{'  <-- best' if N == best[0] else ''}")
    print(f"\nbest tiebreak for {us}: {best[0]}  (P(win the week) {best[1]:.1%}; "
          f"P(no rival still tied) {(~still.any(axis=0)).mean():.1%})")
    print("note: P(win) above is UNCONDITIONAL (includes losing the Monday pick).")


if __name__ == '__main__':
    main()
