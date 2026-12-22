"""Builds every table, figure and quoted number of the manuscript from the result files. Nothing is typed by hand.
Usage: python -P tools/make_paper_assets.py
Writes paper/tables/*.tex, paper/figures/*.pdf + *.png, paper/facts.txt"""
import re
import os, json, csv
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); R = lambda *p: os.path.join(ROOT, 'results', *p)
TAB = os.path.join(ROOT, 'paper', 'tables'); FIG = os.path.join(ROOT, 'paper', 'figures'); os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
J = lambda *p: json.load(open(R(*p)))
facts = []; F = lambda s='': facts.append(s)
CONDS = [('random', 'k8'), ('random', 'k16'), ('cluster', 'k8'), ('cluster', 'k16')]
CLAB = {('random', 'k8'): '8, random', ('random', 'k16'): '16, random', ('cluster', 'k8'): '8, neighbouring', ('cluster', 'k16'): '16, neighbouring'}
M5 = ['spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit']
MLAB = {'spline': 'Spline', 'cal': 'Calibration fill', 'spline+cc': 'Spline + correction', 'cal+cc': 'Calibration fill + correction', 'dropfit': 'Drop and refit'}


def wp(a, b):
    # differences are rounded so that equal accuracies stored with different last digits count as zero differences and ties
    d = np.round(np.asarray(a, float) - np.asarray(b, float), 10)
    return (wilcoxon(d).pvalue if np.any(d != 0) else 1.0), int((d < 0).sum()), int((d > 0).sum())


def pfmt(p):
    return f'{p:.3f}' if p >= 0.001 else f'{p:.1e}'


def boot(d, seed=0):
    d = np.asarray(d, float); g = np.random.default_rng(seed); b = d[g.integers(len(d), size=(10000, len(d)))].mean(1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def sg(x):
    return '0.0' if abs(x) < 0.05 else f'{x:+.1f}'


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def write(name, text):
    text = re.sub(r'(?<![\w.])(\d\.\d)e-0?(\d+)', r'$\1\\times10^{-\2}$', text)
    open(os.path.join(TAB, name), 'w', encoding='utf-8').write(text)


# ---------------------------------------------------------------- Table 1: benchmark participants and masks
ref = J('v2_ref', 'lostcal_ref30.json'); dref = J('v2_ref', 'dropfit_ref30.json'); S30 = list(ref)
pub = {}
for row in csv.DictReader(open(R('ref_preprint', 'physionet_downstream_participant_units.csv'))):
    if row['subject'] in ref:
        pub.setdefault(row['model'], {}).setdefault({'moderate': 'k8', 'severe': 'k16'}[row['severity']], {})[row['subject']] = (
            float(row['prediction_flip_rate']), float(row['balanced_accuracy']), float(row['mae_miss']))
PUBLAB = {'spherical_spline': 'Spherical spline', 'saits': 'SAITS', 'ddpm_hdc': 'DDPM-HDC', 'mcfm_hdc': 'MCFM-HDC', 'zuna_1_1': 'ZUNA 1.1'}
assert all(len(pub[m][k]) == 30 for m in PUBLAB for k in ('k8', 'k16')), 'published rows missing'
rows = []; F('TABLE 1 (benchmark participants and masks, 30 participants)')
F(f' clean balanced accuracy {100*np.mean([ref[s]["acc_full"] for s in S30]):.1f}')
for m, lab in PUBLAB.items():
    c = []
    for k in ('k8', 'k16'):
        v = np.array([pub[m][k][s] for s in S30]); c += [f'{100*v[:,0].mean():.1f}', f'{100*v[:,1].mean():.1f}', f'{v[:,2].mean():.2f}']
    rows.append((lab + ' (published)', c))
ours = [('spline', 'Spherical spline (re-run)'), ('cal', 'Calibration fill'), ('spline+cc', 'Spline + correction'), ('cal+cc', 'Calibration fill + correction')]
for m, lab in ours:
    c = []
    for k in ('k8', 'k16'):
        c += [f'{100*np.mean([ref[s][k][m]["chg"] for s in S30]):.1f}', f'{100*np.mean([ref[s][k][m]["bacc"] for s in S30]):.1f}',
              f'{np.mean([ref[s][k][m]["mae"] for s in S30]):.2f}' if 'mae' in ref[S30[0]][k][m] else 'n/a']
    rows.append((lab, c))
c = []
for k in ('k8', 'k16'):
    c += [f'{100*np.mean([dref[s][k]["chg"] for s in S30]):.1f}', f'{100*np.mean([dref[s][k]["bacc"] for s in S30]):.1f}', 'n/a']
rows.append(('Drop and refit', c))
t = ('\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{8 channels lost} & \\multicolumn{3}{c}{16 channels lost} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n'
     'Method & Change & Acc. & Error & Change & Acc. & Error \\\\\n\\midrule\n')
for i, (lab, c) in enumerate(rows):
    t += lab + ' & ' + ' & '.join(c) + ' \\\\\n' + ('\\midrule\n' if i == 4 else '')
write('tab_benchmark.tex', t + '\\bottomrule\n\\end{tabular}\n')
for lab, c in rows:
    F(f' {lab}: k8 change {c[0]} acc {c[1]} error {c[2]} | k16 change {c[3]} acc {c[4]} error {c[5]}')
for k in ('k8', 'k16'):
    for a_name, a in (('cal+cc', [ref[s][k]['cal+cc']['chg'] for s in S30]), ('dropfit', [dref[s][k]['chg'] for s in S30])):
        for m, lab in PUBLAB.items():
            p, lo, hi = wp(a, [pub[m][k][s][0] for s in S30]); F(f' {k} prediction change, {a_name} vs published {lab}: lower for {lo}, higher for {hi} of 30, p {pfmt(p)}')
    p, lo, hi = wp([dref[s][k]['chg'] for s in S30], [ref[s][k]['cal+cc']['chg'] for s in S30]); F(f' {k} prediction change, dropfit vs cal+cc: lower for {lo}, higher for {hi}, p {pfmt(p)}')
    v = np.array([pub['spherical_spline'][k][s] for s in S30]); o = np.array([[ref[s][k]['spline'][q] for q in ('chg', 'bacc', 'mae')] for s in S30])
    F(f' {k} reproduction of the published spline values: max abs difference change {np.abs(v[:,0]-o[:,0]).max():.4f}, acc {np.abs(v[:,1]-o[:,1]).max():.4f}, error {np.abs(v[:,2]-o[:,2]).max():.4f}')
    p, lo, hi = wp([ref[s][k]['cal']['mae'] for s in S30], [ref[s][k]['spline']['mae'] for s in S30]); F(f' {k} error cal vs spline: lower for {lo} of 30, p {pfmt(p)}')
    p, lo, hi = wp([ref[s][k]['cal']['chg'] for s in S30], [ref[s][k]['spline']['chg'] for s in S30]); F(f' {k} prediction change, cal vs spline: lower for {lo}, higher for {hi} of 30, p {pfmt(p)}')
# balanced accuracy with per-trial loss: drop and refit against the two corrected fills (added after the manuscript was drafted; no settings file)
F('PER-TRIAL LOSS, BALANCED ACCURACY: drop and refit minus each corrected fill (percentage points, 95% bootstrap interval, Wilcoxon p unadjusted)')
te80 = J('v2_test', 'riem.json'); pw80 = J('v2_test', 'persist_riem.json'); S80 = list(te80); S24 = [s for s in S30 if s in te80]
for k in ('k8', 'k16'):
    sets = (('30 benchmark participants, benchmark channel sets', S30, lambda s, n: dref[s][k]['bacc'] if n == 'dropfit' else ref[s][k][n]['bacc']),
            (f'the {len(S24)} of them in the test group, benchmark channel sets', S24, lambda s, n: dref[s][k]['bacc'] if n == 'dropfit' else ref[s][k][n]['bacc']),
            (f'the same {len(S24)}, our per-trial channel sets', S24, lambda s, n: te80[s][k][n]['bacc']),
            (f'the same {len(S24)}, whole-session random loss', S24, lambda s, n: pw80[s]['random'][k][n]['bacc']),
            ('80 test participants, our per-trial channel sets', S80, lambda s, n: te80[s][k][n]['bacc']),
            ('80 test participants, whole-session random loss', S80, lambda s, n: pw80[s]['random'][k][n]['bacc']))
    for lab, SS, get in sets:
        d_ = np.array([get(s, 'dropfit') for s in SS])
        for n in ('cal+cc', 'spline+cc'):
            o_ = np.array([get(s, n) for s in SS]); bb = boot(100 * (d_ - o_)); pq = wp(o_, d_)
            F(f' {k}, {lab}: dropfit {100*d_.mean():.1f}, {n} {100*o_.mean():.1f}; difference {bb[0]:+.1f} [{bb[1]:+.1f}, {bb[2]:+.1f}], refit higher for {pq[1]}, lower for {pq[2]} of {len(SS)}, p {pfmt(pq[0])}')
F()

# ---------------------------------------------------------------- data for the main tables
ts = {'EEGMMIDB': J('v2_test', 'persist_riem.json'), 'Cho 2017': J('v2_cho', 'riem.json')}
csp = {'EEGMMIDB': J('v2_csp', 'eegmmidb.json'), 'Cho 2017': J('v2_csp', 'cho.json')}
pt = J('v2_test', 'riem.json')                                   # per-trial random loss, EEGMMIDB
sens = J('v2_cho', 'sens_riem.json'); sens = {s: v for s, v in sens.items() if not v.get('excluded')}


def dec_table(name, data, title):
    F(title)
    t = '\\begin{tabular}{llrrrrr}\n\\toprule\nData set & Lost channels & ' + ' & '.join(['Spline', 'Cal.\\ fill', 'Spline + corr.', 'Cal.\\ fill + corr.', 'Drop and refit']) + ' \\\\\n\\midrule\n'
    for ds, r in data.items():
        S = list(r); af = np.array([r[s]['acc_full'] for s in S])
        F(f' {ds}: {len(S)} participants, all-channel balanced accuracy {100*af.mean():.1f}, {int((af <= 0.55).sum())} at or below 55%')
        for i, (kind, k) in enumerate(CONDS):
            g = lambda n, q='chg': np.array([r[s][kind][k][n][q] for s in S])
            best = min(M5, key=lambda n: g(n).mean())
            cells = [('\\textbf{%.1f}' if n == best else '%.1f') % (100 * g(n).mean()) + f' ({100*g(n, "bacc").mean():.1f})' for n in M5]
            t += (f'{ds} ($n={len(S)}$)' if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'
            F(f'  {CLAB[(kind,k)]}: ' + '; '.join(f'{n} {100*g(n).mean():.1f} ({100*g(n,"bacc").mean():.1f})' for n in M5))
            for a, b in (('cal+cc', 'spline'), ('cal+cc', 'spline+cc'), ('dropfit', 'cal+cc'), ('dropfit', 'spline'), ('cal', 'spline')):
                p, lo, hi = wp(g(a), g(b)); F(f'    change {a} vs {b}: {100*g(a).mean():.1f} vs {100*g(b).mean():.1f}, relative {100*(1-g(a).mean()/g(b).mean()):+.0f}%, lower for {lo}, higher for {hi} of {len(S)}, p {pfmt(p)}')
        t += '\\midrule\n' if ds == 'EEGMMIDB' else ''
    write(name, t + '\\bottomrule\n\\end{tabular}\n'); F()


dec_table('tab_ts.tex', ts, 'TABLE 2 (tangent-space decoder, whole-session loss; prediction change % (balanced accuracy %))')
dec_table('tab_csp.tex', csp, 'TABLE 3 (CSP + LDA decoder, whole-session loss; prediction change % (balanced accuracy %))')

F('PER-TRIAL RANDOM LOSS, EEGMMIDB 80 test participants (confirmatory run), tangent-space decoder')
S = list(pt); F(f' all-channel balanced accuracy {100*np.mean([pt[s]["acc_full"] for s in S]):.1f}')
new = [s for s in S if s not in ref]; CONF = []
for k in ('k8', 'k16'):
    g = lambda n, q='chg', SS=S: np.array([pt[s][k][n][q] for s in SS])
    F(f' {k}: ' + '; '.join(f'{n} {100*g(n).mean():.1f} ({100*g(n,"bacc").mean():.1f})' for n in M5))
    for a, b, SS in (('cal+cc', 'spline', S), ('cal+cc', 'spline', new), ('dropfit', 'cal+cc', S)):
        p, lo, hi = wp(g(a, SS=SS), g(b, SS=SS)); F(f'   change {a} vs {b} (n={len(SS)}): {100*g(a,SS=SS).mean():.1f} vs {100*g(b,SS=SS).mean():.1f}, relative {100*(1-g(a,SS=SS).mean()/g(b,SS=SS).mean()):+.0f}%, lower for {lo}, higher for {hi}, p {pfmt(p)}')
    CONF.append(wp(g('cal+cc'), g('spline'))[0]); CONF.append(wp(g('cal', 'mae'), g('spline', 'mae'))[0])
    p, lo, hi = wp(g('cal', 'mae'), g('spline', 'mae')); F(f'   error cal {g("cal","mae").mean():.2f} vs spline {g("spline","mae").mean():.2f} uV, lower for {lo} of {len(S)}, p {pfmt(p)}')
F()

# ---------------------------------------------------------------- Table 4: reconstruction error
F('TABLE 4 (error on the lost samples)')
pm = J('v2_test', 'persist_riem.json'); ch = J('v2_cho', 'riem.json')
t = '\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{EEGMMIDB ($n=80$), $\\mu$V} & \\multicolumn{3}{c}{Cho 2017 ($n=52$), stored units} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nLost channels & Spline & Cal.\\ fill & Ratio & Spline & Cal.\\ fill & Ratio \\\\\n\\midrule\n'
for kind, k in CONDS:
    cells = []
    for nm, r in (('EEGMMIDB', pm), ('Cho 2017', ch)):
        S = list(r); a = np.array([r[s][kind][k]['cal']['mae'] for s in S]); b = np.array([r[s][kind][k]['spline']['mae'] for s in S]); p, lo, hi = wp(a, b)
        cells += [f'{b.mean():.2f}', f'{a.mean():.2f}', f'{np.mean(a/b):.2f}']
        F(f' {nm} {CLAB[(kind,k)]}: spline {b.mean():.2f}, cal {a.mean():.2f}, mean per-participant ratio {np.mean(a/b):.2f}, ratio of means {a.mean()/b.mean():.2f}, lower for {lo} of {len(S)}, p {pfmt(p)}')
    t += f'{CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'
write('tab_error.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()

# ---------------------------------------------------------------- Table 5: EEGNet
F('TABLE 5 (EEGNet; prediction change % (balanced accuracy %))')
dp = {'EEGMMIDB': J('v2_test', 'persist_deep.json'), 'Cho 2017': J('v2_cho', 'deep.json')}
t = ('\\begin{tabular}{llrrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{Standard training} & \\multicolumn{3}{c}{Channel-dropout training} & \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n'
     'Data set & Lost channels & Zero & Spline & Cal.\\ fill & Zero & Spline & Cal.\\ fill & $p$ \\\\\n\\midrule\n')
praw = []; pacc = []
for ds, r in dp.items():
    S = list(r); F(f' {ds}: {len(S)} participants, all-channel balanced accuracy standard {100*np.mean([r[s]["acc_full"]["plain"] for s in S]):.1f}, channel-dropout {100*np.mean([r[s]["acc_full"]["chdrop"] for s in S]):.1f}')
    for i, (kind, k) in enumerate(CONDS):
        g = lambda m, n, q='chg': np.array([r[s][kind][m][k][n][q] for s in S])
        cells = [f'{100*g(m, n).mean():.1f} ({100*g(m, n, "bacc").mean():.1f})' for m in ('plain', 'chdrop') for n in ('zero', 'spline', 'cal')]
        p, lo, hi = wp(g('plain', 'cal'), g('plain', 'spline')); praw.append(p)
        t += (f'{ds} ($n={len(S)}$)' if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + f' & {pfmt(p)} \\\\\n'
        F(f'  {CLAB[(kind,k)]}: ' + '; '.join(f'{m} {n} {100*g(m,n).mean():.1f} ({100*g(m,n,"bacc").mean():.1f})' for m in ('plain', 'chdrop') for n in ('zero', 'spline', 'cal', 'spline+res', 'cal+res')))
        F(f'    standard network, cal vs spline: relative {100*(1-g("plain","cal").mean()/g("plain","spline").mean()):+.0f}%, lower for {lo}, higher for {hi} of {len(S)}, p {pfmt(p)}; in trials of the test set: {g("plain","cal").mean():.4f} vs {g("plain","spline").mean():.4f} as fractions')
        p2, lo2, hi2 = wp(g('chdrop', 'cal'), g('chdrop', 'spline')); F(f'    dropout network, cal vs spline: lower for {lo2}, higher for {hi2}, p {pfmt(p2)}')
        p3, lo3, hi3 = wp(g('plain', 'cal'), g('chdrop', 'spline')); F(f'    standard + cal vs dropout + spline: {100*g("plain","cal").mean():.1f} vs {100*g("chdrop","spline").mean():.1f}, lower for {lo3}, higher for {hi3}, p {pfmt(p3)}')
        p4, lo4, hi4 = wp(g('plain', 'cal', 'bacc'), g('plain', 'spline', 'bacc')); pacc.append(p4); F(f'    standard network balanced accuracy, cal vs spline: {100*g("plain","cal","bacc").mean():.1f} vs {100*g("plain","spline","bacc").mean():.1f}, p {pfmt(p4)}')
    t += '\\midrule\n' if ds == 'EEGMMIDB' else ''
write('tab_eegnet.tex', t + '\\bottomrule\n\\end{tabular}\n')
F(' Holm-adjusted p, standard network balanced accuracy cal vs spline, 4 EEGMMIDB conditions: ' + ', '.join(pfmt(x) for x in holm(pacc[:4])) + ' | 4 Cho conditions: ' + ', '.join(pfmt(x) for x in holm(pacc[4:])))
F(' Holm-adjusted p, standard network cal vs spline, 4 EEGMMIDB conditions: ' + ', '.join(pfmt(x) for x in holm(praw[:4])) + ' | 4 Cho conditions: ' + ', '.join(pfmt(x) for x in holm(praw[4:])))
dc = J('v2_test', 'deep.json'); S = list(dc); F(' EEGMMIDB per-trial random loss (confirmatory run), standard network:')
for k in ('k8', 'k16'):
    a = np.array([dc[s]['plain'][k]['cal']['chg'] for s in S]); b = np.array([dc[s]['plain'][k]['spline']['chg'] for s in S]); p, lo, hi = wp(a, b)
    CONF.append(p)
    F(f'  {k}: cal {100*a.mean():.1f} vs spline {100*b.mean():.1f}, relative {100*(1-a.mean()/b.mean()):+.0f}%, lower for {lo}, higher for {hi} of {len(S)}, p {pfmt(p)}; of 15 test trials: {15*a.mean():.2f} vs {15*b.mean():.2f}')
F(' Confirmatory run, Holm over the six tests (C2 k8, C3 k8, C2 k16, C3 k16, C1 k8, C1 k16): ' + ', '.join(pfmt(x) for x in holm(CONF)))
dv = J('v2_dev', 'deep.json'); S = list(dv); F(f' Development rule (24 participants, per-trial random loss): cal+res vs spline, standard network')
for k in ('k8', 'k16'):
    a = np.mean([dv[s]['plain'][k]['cal+res']['chg'] for s in S]); b = np.mean([dv[s]['plain'][k]['spline']['chg'] for s in S]); c = np.mean([dv[s]['plain'][k]['cal']['chg'] for s in S])
    F(f'  {k}: cal+res {100*a:.1f}, spline {100*b:.1f}, relative reduction {100*(1-a/b):.1f}% (rule needed 20%); cal {100*c:.1f}')
for k in ('k8', 'k16'):
    a = np.mean([dv[s]['plain'][k]['cal+res']['chg'] for s in S]); z = np.mean([dv[s]['chdrop'][k]['zero']['chg'] for s in S])
    F(f'  second part of the rule, {k}: cal+res on the standard network {100*a:.1f}, zero fill on the channel-dropout network {100*z:.1f}')
lc = J('v2_dev', 'lostcal.json'); S = list(lc); F(f' Development rule for the fill ({len(S)} participants, per-trial random loss, tangent-space decoder): cal (ridge 0.01) vs spline; rule: prediction change at least 20% lower (relative, median over participants) and error lower for at least 18 of 24')
for k in ('k8', 'k16'):
    g = lambda n, q: np.array([lc[s][k][n][q] for s in S]); sp, ca = g('spline', 'chg'), g('cal_lam0.01', 'chg')
    F(f'  {k}: cal {100*ca.mean():.1f}, spline {100*sp.mean():.1f}; reduction of the means {100*(1-ca.mean()/sp.mean()):.1f}%, of the medians {100*(1-np.median(ca)/np.median(sp)):.1f}%, median of the per-participant reductions {100*np.median(1-ca/sp):.1f}%; error lower for {int((g("cal_lam0.01","mae") < g("spline","mae")).sum())} of {len(S)}')
cf = J('v2_test', 'riem.json'); S = list(cf); F(f' EEGMMIDB confirmatory run, calibration fill without correction against spline, tangent-space decoder ({len(S)} participants)')
for k in ('k8', 'k16'):
    g = lambda n: np.array([cf[s][k][n]['chg'] for s in S]); pv, lo, hi = wp(g('cal'), g('spline'))
    F(f'  {k}: cal {100*g("cal").mean():.1f}, spline {100*g("spline").mean():.1f}; lower for {lo}, higher for {hi}; unadjusted p {pfmt(pv)}')
F(' ' + open(R('v2_timing.txt'), encoding='utf-8').read().strip().replace('\n', '\n  '))
am = J('v2_amplitude.json')['ratio_of_medians']; F(f' Stored amplitudes, Cho 2017 over EEGMMIDB (ratio of the medians over participants, prepared trials): standard deviation {am["sd"]:.1f}, median absolute value {am["median_abs"]:.1f}, median peak-to-peak range {am["peak_to_peak"]:.1f}')
F()

# ---------------------------------------------------------------- Table 6: accuracy change with intervals
F('TABLE 6 (balanced accuracy minus all-channel accuracy, percentage points, 95% bootstrap interval)')
t = '\\begin{tabular}{lllrrr}\n\\toprule\nDecoder & Data set & Lost channels & Spline & Cal.\\ fill + corr. & Drop and refit \\\\\n\\midrule\n'
for dname, data in (('Tangent space', ts), ('CSP + LDA', csp)):
    for ds, r in data.items():
        S = list(r)
        for i, (kind, k) in enumerate(CONDS):
            cells = []
            for n in ('spline', 'cal+cc', 'dropfit'):
                m, lo, hi = boot(100 * np.array([r[s][kind][k][n]['bacc'] - r[s]['acc_full'] for s in S])); cells.append(f'${sg(m)}$ [${sg(lo)}$, ${sg(hi)}$]')
            t += (dname if (i == 0 and ds == 'EEGMMIDB') else '') + ' & ' + (ds if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'
            F(f' {dname}, {ds}, {CLAB[(kind,k)]}: ' + '; '.join(c.replace('$', '') for c in cells))
    t += '\\midrule\n' if dname == 'Tangent space' else ''
write('tab_acc.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()

# ---------------------------------------------------------------- Table 7: sensitivity
F('TABLE 7 (Cho 2017 sensitivity: average reference, bad trials removed; tangent-space decoder)')
S = list(sens); af = np.array([sens[s]['acc_full'] for s in S]); F(f' {len(S)} participants; all-channel balanced accuracy {100*af.mean():.1f}; median test trials {int(np.median([sens[s]["n_test"] for s in S]))}')
t = '\\begin{tabular}{lrrrrr}\n\\toprule\nLost channels & ' + ' & '.join(['Spline', 'Cal.\\ fill', 'Spline + corr.', 'Cal.\\ fill + corr.', 'Drop and refit']) + ' \\\\\n\\midrule\n'
for kind, k in CONDS:
    g = lambda n, q='chg': np.array([sens[s][kind][k][n][q] for s in S])
    t += f'{CLAB[(kind, k)]} & ' + ' & '.join(f'{100*g(n).mean():.1f} ({100*g(n, "bacc").mean():.1f})' for n in M5) + ' \\\\\n'
    F(f'  {CLAB[(kind,k)]}: ' + '; '.join(f'{n} {100*g(n).mean():.1f} ({100*g(n,"bacc").mean():.1f})' for n in M5) + f'; error ratio cal/spline {np.mean(g("cal","mae")/g("spline","mae")):.2f}')
    for a, b in (('cal+cc', 'spline'), ('cal+cc', 'spline+cc'), ('dropfit', 'cal+cc')):
        p, lo, hi = wp(g(a), g(b)); F(f'    change {a} vs {b}: relative {100*(1-g(a).mean()/g(b).mean()):+.0f}%, lower for {lo}, higher for {hi} of {len(S)}, p {pfmt(p)}')
write('tab_sens.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()

# ---------------------------------------------------------------- variance / log-determinant
vp = R('v2_variance.json')
if os.path.exists(vp):
    var = json.load(open(vp)); F('DESCRIPTIVE: variance ratio of filled channels (8-30 Hz) and log-determinant difference per lost channel')
    t = '\\begin{tabular}{llrrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{Variance ratio} & \\multicolumn{4}{c}{Log-determinant difference per lost channel} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\nData set & Lost channels & Spline & Cal.\\ fill & Spline & Cal.\\ fill & Spline + corr. & Cal.\\ fill + corr. \\\\\n\\midrule\n'
    for ds, lab in (('eegmmidb', 'EEGMMIDB'), ('cho', 'Cho 2017')):
        S = list(var[ds])
        for i, (kind, k) in enumerate(CONDS):
            v = [np.mean([var[ds][s][kind][k][n] for s in S]) for n in ('spline', 'cal')]; l = [np.mean([var[ds][s][kind][k]['logdet'][n] for s in S]) for n in ('spline', 'cal', 'spline+cc', 'cal+cc')]
            t += (lab if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(f'{x:.2f}' for x in v) + ' & ' + ' & '.join(f'${x:+.2f}$' for x in l) + ' \\\\\n'
            F(f' {lab} {CLAB[(kind,k)]}: variance ratio spline {v[0]:.2f}, cal {v[1]:.2f}; log-det diff per lost channel spline {l[0]:+.2f}, cal {l[1]:+.2f}, spline+cc {l[2]:+.2f}, cal+cc {l[3]:+.2f}')
        t += '\\midrule\n' if ds == 'eegmmidb' else ''
    write('tab_mech.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()


# ---------------------------------------------------------------- Table 9: paired differences in balanced accuracy
F('TABLE 9 (paired difference in balanced accuracy, percentage points [95% bootstrap interval], Wilcoxon p; whole-session loss)')
t = '\\begin{tabular}{lllrrrr}\n\\toprule\n &  &  & \\multicolumn{2}{c}{Refit minus cal.\\ fill + corr.} & \\multicolumn{2}{c}{Refit minus spline} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nDecoder & Data set & Lost channels & Difference & $p$ & Difference & $p$ \\\\\n\\midrule\n'
pp = {'cal+cc': [], 'spline': []}
for dname, data in (('Tangent space', ts), ('CSP + LDA', csp)):
    for ds, r in data.items():
        S = list(r)
        for i, (kind, k) in enumerate(CONDS):
            g = lambda n: 100 * np.array([r[s][kind][k][n]['bacc'] for s in S]); cells = []; line = f' {dname}, {ds}, {CLAB[(kind,k)]}:'
            for other in ('cal+cc', 'spline'):
                d = g('dropfit') - g(other); m, lo, hi = boot(d); p, nl, nh = wp(g('dropfit'), g(other)); pp[other].append(p)
                cells += [f'${sg(m)}$ [${sg(lo)}$, ${sg(hi)}$]', pfmt(p)]
                line += f' refit minus {other} {sg(m)} [{sg(lo)}, {sg(hi)}], refit lower for {nl}, higher for {nh} of {len(S)}, p {pfmt(p)};'
            t += (dname if (i == 0 and ds == 'EEGMMIDB') else '') + ' & ' + (ds if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'; F(line)
    t += '\\midrule\n' if dname == 'Tangent space' else ''
write('tab_paired.tex', t + '\\bottomrule\n\\end{tabular}\n')
for other in ('cal+cc', 'spline'):
    h = holm(pp[other]); F(f' Holm over the 16 tests, refit vs {other}: ' + ', '.join(pfmt(x) for x in h) + f' | below 0.05: {int((h < 0.05).sum())} of 16; unadjusted below 0.05: {int((np.array(pp[other]) < 0.05).sum())}')
F()

# ---------------------------------------------------------------- Table 10: good performers (calibration-selected: docs/SETTINGS_CALSEL.md)
calsel = {'EEGMMIDB': J('v2_calsel', 'eegmmidb.json'), 'Cho 2017': J('v2_calsel', 'cho.json')}


def subtable(fname, title, pick):
    F(title)
    t = '\\begin{tabular}{lllrrrrrr}\n\\toprule\n &  &  & \\multicolumn{3}{c}{Accuracy minus all-channel accuracy} & \\multicolumn{3}{c}{Prediction change (\\%)} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nDecoder & Data set & Lost channels & Spline & Cal.\\ fill + corr. & Refit & Spline & Cal.\\ fill + corr. & Refit \\\\\n\\midrule\n'
    P1, P2, best = [], [], 0
    for dname, data, dk in (('Tangent space', ts, 'ts'), ('CSP + LDA', csp, 'csp')):
        for ds, r in data.items():
            S = [s for s in r if pick(ds, dk, s, r)]; F(f' {dname}, {ds}: {len(S)} of {len(r)} participants selected, their all-channel test balanced accuracy {100*np.mean([r[s]["acc_full"] for s in S]):.1f}')
            for i, (kind, k) in enumerate(CONDS):
                cells = []; line = f'  {CLAB[(kind,k)]}:'; ms = []
                for n in ('spline', 'cal+cc', 'dropfit'):
                    m, lo, hi = boot(100 * np.array([r[s][kind][k][n]['bacc'] - r[s]['acc_full'] for s in S])); ms.append(m); cells.append(f'${sg(m)}$ [${sg(lo)}$, ${sg(hi)}$]'); line += f' {n} acc {sg(m)} [{sg(lo)}, {sg(hi)}]'
                best += int(ms[2] > ms[0] and ms[2] > ms[1])
                for n in ('spline', 'cal+cc', 'dropfit'):
                    c = 100 * np.mean([r[s][kind][k][n]['chg'] for s in S]); cells.append(f'{c:.1f}'); line += f' {n} change {c:.1f}'
                g = lambda n, q: np.array([r[s][kind][k][n][q] for s in S])
                p1 = wp(g('dropfit', 'bacc'), g('cal+cc', 'bacc'))[0]; p2 = wp(g('dropfit', 'bacc'), g('spline', 'bacc'))[0]; p3 = wp(g('cal+cc', 'chg'), g('spline', 'chg'))[0]; p4 = wp(g('dropfit', 'chg'), g('cal+cc', 'chg'))[0]; P1.append(p1); P2.append(p2)
                d1 = boot(100 * (g('dropfit', 'bacc') - g('cal+cc', 'bacc'))); d2 = boot(100 * (g('dropfit', 'bacc') - g('spline', 'bacc')))
                F(line + f' | refit minus cal+cc {sg(d1[0])} [{sg(d1[1])}, {sg(d1[2])}], refit minus spline {sg(d2[0])} [{sg(d2[1])}, {sg(d2[2])}] | p: acc refit vs cal+cc {pfmt(p1)}, acc refit vs spline {pfmt(p2)}, change cal+cc vs spline {pfmt(p3)}, change refit vs cal+cc {pfmt(p4)}')
                t += (dname if (i == 0 and ds == 'EEGMMIDB') else '') + ' & ' + (f'{ds} ($n={len(S)}$)' if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'
        t += '\\midrule\n' if dname == 'Tangent space' else ''
    h1, h2 = holm(P1), holm(P2)
    F(f' refit has the smallest mean loss in {best} of 16 rows')
    F(' Holm over 16, acc refit vs cal+cc: ' + ', '.join(pfmt(x) for x in h1) + f' | below 0.05: {int((h1 < 0.05).sum())}; unadjusted below 0.05: {int((np.array(P1) < 0.05).sum())}')
    F(' Holm over 16, acc refit vs spline: ' + ', '.join(pfmt(x) for x in h2) + f' | below 0.05: {int((h2 < 0.05).sum())}; unadjusted below 0.05: {int((np.array(P2) < 0.05).sum())}')
    write(fname, t + '\\bottomrule\n\\end{tabular}\n'); F()


subtable('tab_sub_test.tex', 'TABLE 10a (participants with all-channel TEST balanced accuracy above 70%; whole-session loss)', lambda ds, dk, s, r: r[s]['acc_full'] > 0.70)
subtable('tab_sub.tex', 'TABLE 10b (participants with cross-validated CALIBRATION balanced accuracy above 70%; docs/SETTINGS_CALSEL.md)', lambda ds, dk, s, r: calsel[ds][s][dk]['cv_acc'] > 0.70)
F('REFIT REFERENCE (decoder refitted with all channels on a bootstrap resample of the calibration trials; 10 draws)')
for ds, r in calsel.items():
    for dk, dname in (('ts', 'Tangent space'), ('csp', 'CSP + LDA')):
        v = lambda q: 100 * np.mean([r[s][dk][q] for s in r])
        F(f' {ds}, {dname}: prediction change {v("boot_chg"):.1f}, balanced accuracy {v("boot_bacc"):.1f} (all-channel decoder {v("acc_full"):.1f}); cross-validated calibration accuracy mean {v("cv_acc"):.1f}')
F()

# ---------------------------------------------------------------- Table 11: corrupted channels with a detector (docs/SETTINGS_CORRUPT.md)
F('TABLE 11 (corrupted channels found by a variance detector; tangent-space decoder; prediction change % (balanced accuracy %); 5 draws)')
cor = {'EEGMMIDB': J('v2_corrupt', 'eegmmidb.json'), 'Cho 2017': J('v2_corrupt', 'cho.json')}
t = '\\begin{tabular}{llrrrrr}\n\\toprule\n &  & \\multicolumn{2}{c}{No handling} & \\multicolumn{3}{c}{Flagged channels handled} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\nData set & Corrupted channels & Flat line & Noise & Spline & Cal.\\ fill + corr. & Drop and refit \\\\\n\\midrule\n'
for ds, r in cor.items():
    S = list(r); fc = np.array([r[s]['flag_clean'] for s in S]); e1, e2 = [], []
    F(f' {ds}: {len(S)} participants, all-channel balanced accuracy {100*np.mean([r[s]["acc_full"] for s in S]):.1f}; with nothing corrupted the detector flags {fc.mean():.2f} channels per participant on average, at least one channel for {int((fc > 0).sum())} participants, maximum {int(fc.max())}')
    for i, (kind, k) in enumerate(CONDS):
        g = lambda typ, n, q='chg': np.array([r[s][typ][kind][k][n][q] for s in S]); h = lambda typ, q: np.array([r[s][typ][kind][k][q] for s in S])
        c = lambda typ, n: f'{100*g(typ, n).mean():.1f} ({100*g(typ, n, "bacc").mean():.1f})'
        t += (f'{ds} ($n={len(S)}$)' if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join([c('flat', 'none'), c('noise', 'none'), c('flat', 'spline'), c('flat', 'cal+cc'), c('flat', 'dropfit')]) + ' \\\\\n'
        for typ in ('flat', 'noise'):
            F(f'  {typ}, {CLAB[(kind,k)]}: detected {100*h(typ,"sens").mean():.1f}% of corrupted channels (minimum over participants {100*h(typ,"sens").min():.1f}%), false alarms per draw {h(typ,"false_alarms").mean():.2f}, draws not handled {int(h(typ,"skipped").sum())}; ' + '; '.join(f'{n} {c(typ, n)}' for n in ('none', 'spline', 'cal+cc', 'dropfit')))
            for n in ('spline', 'cal+cc', 'dropfit'):
                e1.append(wp(g(typ, 'none'), g(typ, n))[0])
            pa, pb = wp(g(typ, 'dropfit', 'bacc'), g(typ, 'cal+cc', 'bacc'))[0], wp(g(typ, 'dropfit', 'bacc'), g(typ, 'spline', 'bacc'))[0]; e2 += [pa, pb]
            F(f'    balanced accuracy, refit minus cal+cc {100*(g(typ,"dropfit","bacc")-g(typ,"cal+cc","bacc")).mean():+.1f} points, p {pfmt(pa)}; refit minus spline {100*(g(typ,"dropfit","bacc")-g(typ,"spline","bacc")).mean():+.1f} points, p {pfmt(pb)}; none minus all-channel {100*(g(typ,"none","bacc")-np.array([r[s]["acc_full"] for s in S])).mean():+.1f}, refit minus all-channel {100*(g(typ,"dropfit","bacc")-np.array([r[s]["acc_full"] for s in S])).mean():+.1f}')
    h1, h2 = holm(e1), holm(e2)
    F(f'  E1 (no handling changes more predictions than each method; 24 tests): largest unadjusted p {pfmt(max(e1))}, largest Holm-adjusted p {pfmt(h1.max())}')
    F(f'  E2 (refit accuracy against cal+cc and against spline; 16 tests): Holm-adjusted p ' + ', '.join(pfmt(x) for x in h2) + f' | refit vs cal+cc below 0.05 in {int((h2[0::2] < 0.05).sum())} of 8, refit vs spline below 0.05 in {int((h2[1::2] < 0.05).sum())} of 8')
    hf = holm([x for i, x in enumerate(e2) if i % 4 < 2])
    F('  E2 with flat line and noise counted once (8 tests, flat-line rows): Holm-adjusted p ' + ', '.join(pfmt(x) for x in hf))
    t += '\\midrule\n' if ds == 'EEGMMIDB' else ''
write('tab_corrupt.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()

# ---------------------------------------------------------------- main-text accuracy table (losses + paired differences with Holm) and compact EEGNet table
t = '\\begin{tabular}{lllrrrrrrr}\n\\toprule\n &  &  & \\multicolumn{3}{c}{Accuracy minus all-channel accuracy} & \\multicolumn{2}{c}{Refit minus cal.\\ fill + corr.} & \\multicolumn{2}{c}{Refit minus spline} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nDecoder & Data set & Lost channels & Spline & Cal.\\ fill + corr. & Refit & Difference & $p_{\\mathrm{adj}}$ & Difference & $p_{\\mathrm{adj}}$ \\\\\n\\midrule\n'
hh = {o: holm(pp[o]) for o in pp}; j = 0
for dname, data in (('Tangent space', ts), ('CSP + LDA', csp)):
    for ds, r in data.items():
        S = list(r)
        for i, (kind, k) in enumerate(CONDS):
            g = lambda n: 100 * np.array([r[s][kind][k][n]['bacc'] for s in S]); af = 100 * np.array([r[s]['acc_full'] for s in S])
            cells = [f'${sg((g(n) - af).mean())}$' for n in ('spline', 'cal+cc', 'dropfit')]
            for o in ('cal+cc', 'spline'):
                m, lo, hi = boot(g('dropfit') - g(o)); cells += [f'${sg(m)}$ [${sg(lo)}$, ${sg(hi)}$]', pfmt(hh[o][j])]
            j += 1
            t += (dname if (i == 0 and ds == 'EEGMMIDB') else '') + ' & ' + (f'{ds} ($n={len(S)}$)' if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'
    t += '\\midrule\n' if dname == 'Tangent space' else ''
write('tab_acc2.tex', t + '\\bottomrule\n\\end{tabular}\n')
F(' Ranges over the 16 conditions: refit minus spline ' + f'{min(100*np.mean([r[s][kind][k]["dropfit"]["bacc"]-r[s][kind][k]["spline"]["bacc"] for s in r]) for data in (ts, csp) for r in data.values() for kind, k in CONDS):+.1f} to {max(100*np.mean([r[s][kind][k]["dropfit"]["bacc"]-r[s][kind][k]["spline"]["bacc"] for s in r]) for data in (ts, csp) for r in data.values() for kind, k in CONDS):+.1f}; refit minus cal+cc ' + f'{min(100*np.mean([r[s][kind][k]["dropfit"]["bacc"]-r[s][kind][k]["cal+cc"]["bacc"] for s in r]) for data in (ts, csp) for r in data.values() for kind, k in CONDS):+.1f} to {max(100*np.mean([r[s][kind][k]["dropfit"]["bacc"]-r[s][kind][k]["cal+cc"]["bacc"] for s in r]) for data in (ts, csp) for r in data.values() for kind, k in CONDS):+.1f}')
F(' Holm below 0.05 by data set, refit vs cal+cc: tangent EEGMMIDB ' + str(int((hh['cal+cc'][0:4] < 0.05).sum())) + ', tangent Cho ' + str(int((hh['cal+cc'][4:8] < 0.05).sum())) + ', CSP EEGMMIDB ' + str(int((hh['cal+cc'][8:12] < 0.05).sum())) + ', CSP Cho ' + str(int((hh['cal+cc'][12:16] < 0.05).sum())) + ' (of 4 each)')
t = '\\begin{tabular}{llrrrrrr}\n\\toprule\n &  & \\multicolumn{3}{c}{Standard training} & \\multicolumn{3}{c}{Channel-dropout training} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nData set & Lost channels & Spline & Cal.\\ fill & $p$ & Spline & Cal.\\ fill & $p$ \\\\\n\\midrule\n'
for ds, r in dp.items():
    S = list(r)
    for i, (kind, k) in enumerate(CONDS):
        g = lambda m, n, q='chg': np.array([r[s][kind][m][k][n][q] for s in S]); cells = []
        for m in ('plain', 'chdrop'):
            cells += [f'{100*g(m, n).mean():.1f} ({100*g(m, n, "bacc").mean():.1f})' for n in ('spline', 'cal')] + [pfmt(wp(g(m, 'cal'), g(m, 'spline'))[0])]
        t += (f'{ds} ($n={len(S)}$)' if i == 0 else '') + f' & {CLAB[(kind, k)]} & ' + ' & '.join(cells) + ' \\\\\n'
    t += '\\midrule\n' if ds == 'EEGMMIDB' else ''
write('tab_eegnet2.tex', t + '\\bottomrule\n\\end{tabular}\n')
pb = []
for k in ('k8', 'k16'):
    for m in PUBLAB:
        for ours in ('cal+cc', 'dropfit'):
            o = [ref[s][k]['cal+cc']['chg'] for s in S30] if ours == 'cal+cc' else [dref[s][k]['chg'] for s in S30]
            pb.append(wp(o, [pub[m][k][s][0] for s in S30])[0])
F(f' Benchmark participants: Holm over the 20 tests (cal+cc and refit against five published rows, two loss levels), largest adjusted p {pfmt(holm(pb).max())}, largest unadjusted p {pfmt(max(pb))}')
F()

# ---------------------------------------------------------------- BCI Competition IV 2a (two sessions; docs/SETTINGS_BCI2A.md)
F('BCI IV 2a (9 participants, 22 channels, 4 classes, fit on session T, test on session E)')
F(' ' + open(R('v2_bci2a', 'check.txt')).read().strip().splitlines()[-1])
bref, bper = J('v2_bci2a', 'ref.json'), J('v2_bci2a', 'persist.json'); S9 = [str(i) for i in range(1, 10)]
afb = np.array([bper[s]['acc_full'] for s in S9]); F(f' all-channel balanced accuracy {100*afb.mean():.1f} (range {100*afb.min():.1f} to {100*afb.max():.1f}); chance is 25%')
bp_ = {}; bm_ = {}
for row in csv.DictReader(open(R('ref_preprint', 'bci_downstream_restored_participant_seed_metrics.csv'))):
    bp_.setdefault((row['model'], {'moderate': 'k3', 'severe': 'k6'}[row['severity']], row['subject']), []).append((float(row['prediction_flip_rate']), float(row['balanced_accuracy'])))
for row in csv.DictReader(open(R('ref_preprint', 'bci_figure2bc_absolute_participant_units.csv'))):
    bm_[(row['model'], {'moderate': 'k3', 'severe': 'k6'}[row['severity']], row['subject'])] = float(row['mae_miss'])
bpub = lambda m, k, q: np.array([np.mean([v[q] for v in bp_[(m, k, s)]]) for s in S9])
assert all(len(bp_[(m, k, s)]) == (1 if m == 'spherical_spline' else 3) for m in PUBLAB for k in ('k3', 'k6') for s in S9)
t = '\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{3 channels lost} & \\multicolumn{3}{c}{6 channels lost} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nMethod & Change & Acc. & Error & Change & Acc. & Error \\\\\n\\midrule\n'
for m, lab in PUBLAB.items():
    c = []
    for k in ('k3', 'k6'):
        c += [f'{100*bpub(m, k, 0).mean():.1f}', f'{100*bpub(m, k, 1).mean():.1f}', f'{np.mean([bm_[(m, k, s)] for s in S9]):.2f}']
    t += lab + ' (published) & ' + ' & '.join(c) + ' \\\\\n'; F(f'  published {lab}: ' + ' | '.join(c))
t += '\\midrule\n'
for m, lab in [('spline', 'Spherical spline (re-run)'), ('cal', 'Calibration fill'), ('spline+cc', 'Spline + correction'), ('cal+cc', 'Calibration fill + correction'), ('dropfit', 'Drop and refit')]:
    c = []
    for k in ('k3', 'k6'):
        c += [f'{100*np.mean([bref[s][k][m]["chg"] for s in S9]):.1f}', f'{100*np.mean([bref[s][k][m]["bacc"] for s in S9]):.1f}', f'{np.mean([bref[s][k][m]["mae"] for s in S9]):.2f}' if 'mae' in bref[S9[0]][k][m] else 'n/a']
    t += lab + ' & ' + ' & '.join(c) + ' \\\\\n'; F(f'  ours {lab}: ' + ' | '.join(c))
write('tab_bci_ref.tex', t + '\\bottomrule\n\\end{tabular}\n')
pb, pa = [], []
for k in ('k3', 'k6'):
    for m in PUBLAB:
        for ours in ('cal+cc', 'dropfit'):
            o = np.array([bref[s][k][ours]['chg'] for s in S9]); pv = wp(o, bpub(m, k, 0))[0]; pb.append(pv)
            ob = np.array([bref[s][k][ours]['bacc'] for s in S9]); pa.append(wp(ob, bpub(m, k, 1))[0])
            F(f'  {k} {ours} vs published {PUBLAB[m]}: change lower for {int((o < bpub(m, k, 0)).sum())} of 9, p {pfmt(pv)}; accuracy higher for {int((ob > bpub(m, k, 1)).sum())} of 9, p {pfmt(pa[-1])}')
F(f'  Holm over 20 (prediction change): largest adjusted p {pfmt(holm(pb).max())}; Holm over 20 (accuracy): largest adjusted p {pfmt(holm(pa).max())}')
ec = [wp([bref[s][k]['cal']['mae'] for s in S9], [bref[s][k]['spline']['mae'] for s in S9]) for k in ('k3', 'k6')]
F(f'  error cal vs spline: lower for {ec[0][1]} and {ec[1][1]} of 9, p {pfmt(ec[0][0])}, {pfmt(ec[1][0])}')
BC = [('random', 'k3'), ('random', 'k6'), ('cluster', 'k3'), ('cluster', 'k6')]; BL = {('random', 'k3'): '3, random', ('random', 'k6'): '6, random', ('cluster', 'k3'): '3, neighbouring', ('cluster', 'k6'): '6, neighbouring'}
t = '\\begin{tabular}{lrrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Prediction change (balanced accuracy)} & \\multicolumn{2}{c}{Refit minus spline} & \\multicolumn{2}{c}{Refit minus cal.\\ fill + corr.} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\nLost channels & Spline & Cal.\\ fill + corr. & Refit & Difference & $p_{\\mathrm{adj}}$ & Difference & $p_{\\mathrm{adj}}$ \\\\\n\\midrule\n'
b1, b2, b3, rowsb = [], [], [], []
for kind, k in BC:
    g = lambda n, q='bacc': np.array([bper[s][kind][k][n][q] for s in S9])
    p1, lo1, hi1 = wp(g('dropfit'), g('spline')); p2, lo2, hi2 = wp(g('dropfit'), g('cal+cc')); p3, lo3, hi3 = wp(g('cal+cc', 'chg'), g('spline', 'chg')); b1.append(p1); b2.append(p2); b3.append(p3)
    d1, d2 = boot(100 * (g('dropfit') - g('spline'))), boot(100 * (g('dropfit') - g('cal+cc')))
    rowsb.append((kind, k, g, d1, d2, p2))
    F(f' whole-session {BL[(kind,k)]}: ' + '; '.join(f'{n} {100*g(n,"chg").mean():.1f} ({100*g(n).mean():.1f})' for n in ('spline', 'cal', 'spline+cc', 'cal+cc', 'dropfit')) + f' | loss vs all-channel: spline {sg(100*(g("spline")-afb).mean())}, cal+cc {sg(100*(g("cal+cc")-afb).mean())}, refit {sg(100*(g("dropfit")-afb).mean())}')
    F(f'   B1 refit minus spline accuracy {sg(d1[0])} [{sg(d1[1])}, {sg(d1[2])}], refit higher for {hi1}, lower for {lo1} of 9, p {pfmt(p1)} | B2 refit minus cal+cc {sg(d2[0])} [{sg(d2[1])}, {sg(d2[2])}], higher for {hi2}, lower for {lo2}, p {pfmt(p2)} | B3 change cal+cc vs spline lower for {lo3}, higher for {hi3}, p {pfmt(p3)} | refit vs cal+cc change p {pfmt(wp(g("dropfit","chg"), g("cal+cc","chg"))[0])}; error cal {g("cal","mae").mean():.2f} vs spline {g("spline","mae").mean():.2f}')
h1, h2, h3 = holm(b1), holm(b2), holm(b3)
F(f' B1 Holm-adjusted p: ' + ', '.join(pfmt(x) for x in h1) + ' | B3 Holm-adjusted p: ' + ', '.join(pfmt(x) for x in h3))
F(f' refit minus cal+cc accuracy, Holm-adjusted p over the four conditions (added after the runs): ' + ', '.join(pfmt(x) for x in h2))
for i, (kind, k, g, d1, d2, p2) in enumerate(rowsb):
    c = lambda n: f'{100*g(n,"chg").mean():.1f} ({100*g(n).mean():.1f})'
    t += f'{BL[(kind, k)]} & {c("spline")} & {c("cal+cc")} & {c("dropfit")} & ${sg(d1[0])}$ [${sg(d1[1])}$, ${sg(d1[2])}$] & {pfmt(h1[i])} & ${sg(d2[0])}$ [${sg(d2[1])}$, ${sg(d2[2])}$] & {pfmt(h2[i])} \\\\\n'
write('tab_bci.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()

# ---------------------------------------------------------------- Riemannian imputation comparator and dimension-matched reference
OLDW = {'EEGMMIDB': (J('v2_test', 'persist_riem.json'), J('v2_rcj', 'eegmmidb.json'), J('v2_dimref', 'eegmmidb.json'), ('k8', 'k16'), (56, 48, 32, 16), 64),
        'Cho 2017': (J('v2_cho', 'riem.json'), J('v2_rcj', 'cho.json'), J('v2_dimref', 'cho.json'), ('k8', 'k16'), (56, 48, 32, 16), 64),
        'BCI IV 2a': (J('v2_bci2a', 'persist.json'), J('v2_rcj', 'bci2a.json'), J('v2_dimref', 'bci2a.json'), ('k3', 'k6'), (19, 16, 11), 22)}
F('RIEMANNIAN IMPUTATION (Rodrigues, Congedo, Jutten 2019; arm rcj) with the fixed tangent-space decoder, whole-session loss')
t = '\\begin{tabular}{llrrrrrrrr}\n\\toprule\n & & \\multicolumn{4}{c}{Prediction change (balanced accuracy)} & \\multicolumn{2}{c}{Refit minus Riem.\\ imp.} & \\multicolumn{2}{c}{Cal.\\ fill + corr.\\ minus Riem.\\ imp.} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nData set & Lost channels & Spline & Cal.\\ fill + corr. & Riem.\\ imp. & Refit & Difference & $p_{\\mathrm{adj}}$ & Difference & $p_{\\mathrm{adj}}$ \\\\\n\\midrule\n'
for ds, (o, rc, dm, ks, dims, nch) in OLDW.items():
    Sx = sorted(rc, key=int); assert set(Sx) == set(o) or ds == 'EEGMMIDB'; rows_, P1, P2, P3 = [], [], [], []
    for kind in ('random', 'cluster'):
        for k in ks:
            g = lambda n, q='bacc': np.array([o[s][kind][k][n][q] for s in Sx]); r = lambda q='bacc': np.array([rc[s][kind][k][q] for s in Sx])
            p1, lo1, hi1 = wp(g('dropfit'), r()); p2, lo2, hi2 = wp(r(), g('spline')); p3, lo3, hi3 = wp(g('cal+cc'), r())
            pc = wp(r('chg'), g('cal+cc', 'chg')); pd_ = wp(g('dropfit', 'chg'), r('chg'))
            P1.append(p1); P2.append(p2); P3.append(p3); rows_.append((kind, k, g, r, boot(100 * (g('dropfit') - r())), boot(100 * (r() - g('spline'))), boot(100 * (g('cal+cc') - r())), (lo1, hi1, lo2, hi2, lo3, hi3), pc, pd_))
    H1, H2, H3 = holm(P1), holm(P2), holm(P3)
    for i, (kind, k, g, r, d1, d2, d3, cnt, pc, pd_) in enumerate(rows_):
        lab = f'{k[1:]}, ' + ('random' if kind == 'random' else 'neighbouring'); c = lambda n: f'{100*g(n,"chg").mean():.1f} ({100*g(n).mean():.1f})'
        F(f' {ds}, {lab} (n={len(Sx)}): spline {c("spline")}; cal+cc {c("cal+cc")}; rcj {100*r("chg").mean():.1f} ({100*r().mean():.1f}); refit {c("dropfit")}; mean exponent s {np.mean([rc[s][kind][k]["s"] for s in Sx]):.2f}')
        F(f'   R1 refit minus rcj {sg(d1[0])} [{sg(d1[1])}, {sg(d1[2])}], refit higher {cnt[1]}, lower {cnt[0]}, p {pfmt(P1[i])}, Holm {pfmt(H1[i])} | R2 rcj minus spline {sg(d2[0])} [{sg(d2[1])}, {sg(d2[2])}], rcj higher {cnt[3]}, lower {cnt[2]}, p {pfmt(P2[i])}, Holm {pfmt(H2[i])} | R3 cal+cc minus rcj {sg(d3[0])} [{sg(d3[1])}, {sg(d3[2])}], cal+cc higher {cnt[5]}, lower {cnt[4]}, p {pfmt(P3[i])}, Holm {pfmt(H3[i])} | change rcj vs cal+cc p {pfmt(pc[0])}; change refit vs rcj: lower {pd_[1]}, higher {pd_[2]}, p {pfmt(pd_[0])}')
        t += (ds if i == 0 else '') + f' & {lab} & {c("spline")} & {c("cal+cc")} & {100*r("chg").mean():.1f} ({100*r().mean():.1f}) & {c("dropfit")} & ${sg(d1[0])}$ [${sg(d1[1])}$, ${sg(d1[2])}$] & {pfmt(H1[i])} & ${sg(d3[0])}$ [${sg(d3[1])}$, ${sg(d3[2])}$] & {pfmt(H3[i])} \\\\\n'
    t += '\\midrule\n' if ds != 'BCI IV 2a' else ''
write('tab_rcj.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()
F('RIEMANNIAN IMPUTATION, sensitivity with the square root of the exponent (not pre-specified; results/v2_rcj/*_sqrt.json)')
SQ = {'EEGMMIDB': J('v2_rcj', 'eegmmidb_sqrt.json'), 'Cho 2017': J('v2_rcj', 'cho_sqrt.json'), 'BCI IV 2a': J('v2_rcj', 'bci2a_sqrt.json')}; dmax, nhi, ncond = 0.0, 0, 0
for ds, (o, rc, dm, ks, dims, nch) in OLDW.items():
    Sx = sorted(rc, key=int); assert sorted(SQ[ds], key=int) == Sx
    for kind in ('random', 'cluster'):
        for k in ks:
            m = lambda d, q: 100 * np.mean([d[s][kind][k][q] for s in Sx]); ref = 100 * np.mean([o[s][kind][k]['dropfit']['bacc'] for s in Sx])
            dc, da = m(SQ[ds], 'chg') - m(rc, 'chg'), m(SQ[ds], 'bacc') - m(rc, 'bacc'); dmax = max(dmax, abs(dc), abs(da)); nhi += ref > m(SQ[ds], 'bacc'); ncond += 1
            F(f' {ds}, {k[1:]}, {"random" if kind == "random" else "neighbouring"}: square root minus printed exponent, prediction change {dc:+.2f}, balanced accuracy {da:+.2f}; refit minus square-root variant {ref - m(SQ[ds], "bacc"):+.2f}')
F(f' largest absolute change of a mean: {dmax:.2f} points; refit more accurate in mean than the square-root variant in {nhi} of {ncond} conditions'); F()
F('DIMENSION-MATCHED ALL-CHANNEL REFERENCE (projection on the leading principal components of the mean calibration covariance; no channels lost)')
t = '\\begin{tabular}{lrrrrr}\n\\toprule\nData set & All channels & \\multicolumn{4}{c}{Number of components} \\\\\n\\midrule\n'
for ds, (o, rc, dm, ks, dims, nch) in OLDW.items():
    Sx = sorted(dm, key=int); af = np.array([dm[s]['acc_full'] for s in Sx]); ps = [wp([dm[s][f'd{k}'] for s in Sx], af)[0] for k in dims]; H = holm(ps); cells = []
    for i, k in enumerate(dims):
        v = np.array([dm[s][f'd{k}'] for s in Sx]); b = boot(100 * (v - af)); cells.append(f'{k}: {100*v.mean():.1f}')
        F(f' {ds} (n={len(Sx)}): d={k} accuracy {100*v.mean():.1f} vs all-channel {100*af.mean():.1f}; difference {sg(b[0])} [{sg(b[1])}, {sg(b[2])}], p {pfmt(ps[i])}, Holm {pfmt(H[i])}')
    for kk, k in zip(ks, dims[:2]):
        for kind in ('random', 'cluster'):
            dfv = np.array([o[s][kind][kk]['dropfit']['bacc'] for s in Sx]); v = np.array([dm[s][f'd{k}'] for s in Sx]); b = boot(100 * (dfv - v)); pv = wp(dfv, v)
            F(f'   refit ({kk[1:]} lost, {kind}; {k} channels) minus PCA reference d={k}: {sg(b[0])} [{sg(b[1])}, {sg(b[2])}], p {pfmt(pv[0])}')
    t += f'{ds} & {nch}: {100*af.mean():.1f} & ' + ' & '.join(cells + [''] * (4 - len(cells))) + ' \\\\\n'
write('tab_dim.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()
F('CSP + LDA ON BCI IV 2a (docs/SETTINGS_BCI2A_CSP.md; exploratory; whole-session loss, one-against-rest CSP, four classes)')
bc = J('v2_bci2a', 'csp.json'); Sc = sorted(bc, key=int); assert len(Sc) == 9; afc = np.array([bc[s]['acc_full'] for s in Sc])
F(f' all-channel balanced accuracy {100*afc.mean():.1f} (range {100*afc.min():.1f} to {100*afc.max():.1f})')
t = '\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Prediction change (balanced accuracy)} & \\multicolumn{2}{c}{Refit minus spline} & \\multicolumn{2}{c}{Refit minus cal.\\ fill + corr.} & Refit minus \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\nLost channels & Spline & Cal.\\ fill + corr. & Refit & Difference & $p_{\\mathrm{adj}}$ & Difference & $p_{\\mathrm{adj}}$ & all channels \\\\\n\\midrule\n'
rows_, P1, P2, P3 = [], [], [], []
for kind in ('random', 'cluster'):
    for k in ('k3', 'k6'):
        g = lambda n, q='bacc': np.array([bc[s][kind][k][n][q] for s in Sc])
        P1.append(wp(g('spline'), g('dropfit'))); P2.append(wp(g('cal+cc'), g('dropfit'))); P3.append(wp(afc, g('dropfit')))
        rows_.append((kind, k, g, boot(100 * (g('dropfit') - g('spline'))), boot(100 * (g('dropfit') - g('cal+cc'))), boot(100 * (g('dropfit') - afc))))
H1, H2, H3 = holm([x[0] for x in P1]), holm([x[0] for x in P2]), holm([x[0] for x in P3])
for i, (kind, k, g, d1, d2, d3) in enumerate(rows_):
    lab = f'{k[1:]}, ' + ('random' if kind == 'random' else 'neighbouring'); c = lambda n: f'{100*g(n,"chg").mean():.1f} ({100*g(n).mean():.1f})'
    F(f' {lab}: ' + '; '.join(f'{n} {c(n)}' for n in M5))
    F(f'   refit minus spline {d1[0]:+.1f} [{d1[1]:+.1f}, {d1[2]:+.1f}], refit higher for {P1[i][1]}, lower for {P1[i][2]}, p {pfmt(P1[i][0])}, Holm {pfmt(H1[i])} | refit minus cal+cc {d2[0]:+.1f} [{d2[1]:+.1f}, {d2[2]:+.1f}], higher for {P2[i][1]}, lower for {P2[i][2]}, p {pfmt(P2[i][0])}, Holm {pfmt(H2[i])} | refit minus all-channel {d3[0]:+.1f} [{d3[1]:+.1f}, {d3[2]:+.1f}], p {pfmt(P3[i][0])}, Holm {pfmt(H3[i])}; spline minus all-channel {100*(g("spline")-afc).mean():+.1f}; cal+cc minus all-channel {100*(g("cal+cc")-afc).mean():+.1f}')
    t += f'{lab} & {c("spline")} & {c("cal+cc")} & {c("dropfit")} & ${sg(d1[0])}$ [${sg(d1[1])}$, ${sg(d1[2])}$] & {pfmt(H1[i])} & ${sg(d2[0])}$ [${sg(d2[1])}$, ${sg(d2[2])}$] & {pfmt(H2[i])} & ${sg(d3[0])}$ [${sg(d3[1])}$, ${sg(d3[2])}$] \\\\\n'
write('tab_bci_csp.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()
F('FILL THEN REFIT (docs/SETTINGS_FILLFIT.md; exploratory; balanced accuracy, tangent-space decoder, whole-session loss)')
STRAT = []
FFD = {'EEGMMIDB': J('v2_fillfit', 'eegmmidb.json'), 'Cho 2017': J('v2_fillfit', 'cho.json'), 'BCI IV 2a': J('v2_fillfit', 'bci2a.json')}
t = '\\begin{tabular}{llrrrrrrr}\n\\toprule\n & & & \\multicolumn{3}{c}{Spline, then refit} & \\multicolumn{3}{c}{Calibration fill, then refit} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nData set & Lost channels & Drop and refit & Accuracy & Difference & $p_{\\mathrm{adj}}$ & Accuracy & Difference & $p_{\\mathrm{adj}}$ \\\\\n\\midrule\n'
t2 = '\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{Decoder kept} & \\multicolumn{3}{c}{Decoder refitted} & \\multicolumn{2}{c}{Drop and refit minus} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\nData set & All channels & Spline & Cal.\\ fill + corr. & Drop & Spline & Cal.\\ fill & spline (kept) & all channels \\\\\n\\midrule\n'
for ds, (o, rc, dm, ks, dims, nch) in OLDW.items():
    ff = FFD[ds]; Sx = sorted(ff, key=int); assert set(Sx) == set(o), ds; rows_ = []; P = {'spline+refit': [], 'cal+refit': []}
    for kind in ('random', 'cluster'):
        for k in ks:
            g = lambda n: np.array([np.mean([d_[n] for d_ in ff[s][kind][k]]) for s in Sx])
            assert np.allclose(g('dropfit'), [o[s][kind][k]['dropfit']['bacc'] for s in Sx], atol=1e-9)
            for n in P:
                P[n].append(wp(g(n), g('dropfit'))[0])
            rows_.append((kind, k, g('dropfit'), {n: (g(n), boot(100 * (g(n) - g('dropfit'))), wp(g('dropfit'), g(n))) for n in P}))
    H = {n: holm(P[n]) for n in P}
    for i, (kind, k, df, arm) in enumerate(rows_):
        lab = f'{k[1:]}, ' + ('random' if kind == 'random' else 'neighbouring'); cell = ''
        for n in ('spline+refit', 'cal+refit'):
            v, b, (pv, lo, hi) = arm[n]
            F(f' {ds}, {lab} (n={len(Sx)}): {n} {100*v.mean():.1f} vs dropfit {100*df.mean():.1f}; difference {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}], higher for {lo}, lower for {hi}, p {pfmt(P[n][i])}, Holm {pfmt(H[n][i])}')
            cell += f' & {100*v.mean():.1f} & ${b[0]:+.2f}$ [${b[1]:+.2f}$, ${b[2]:+.2f}$] & {pfmt(H[n][i])}'
        t += (ds if i == 0 else '') + f' & {lab} & {100*df.mean():.1f}{cell} \\\\\n'
    t += '\\midrule\n' if ds != 'BCI IV 2a' else ''
    T_ = lambda n: np.array([ff[s]['acc_full'] if n == 'full' else ff[s]['targeted'][n] for s in Sx])
    b1, b2 = boot(100 * (T_('dropfit') - T_('spline'))), boot(100 * (T_('dropfit') - T_('full'))); p1, p2 = wp(T_('spline'), T_('dropfit')), wp(T_('full'), T_('dropfit'))
    F(f' {ds}, ten sensorimotor channels lost (n={len(Sx)}): all-channel {100*T_("full").mean():.1f}; ' + '; '.join(f'{n} {100*T_(n).mean():.1f}' for n in ('spline', 'cal+cc', 'dropfit', 'spline+refit', 'cal+refit')))
    F(f'   dropfit minus spline {b1[0]:+.1f} [{b1[1]:+.1f}, {b1[2]:+.1f}], higher for {p1[1]}, lower for {p1[2]}, p {pfmt(p1[0])} | dropfit minus all-channel {b2[0]:+.1f} [{b2[1]:+.1f}, {b2[2]:+.1f}], higher for {p2[1]}, lower for {p2[2]}, p {pfmt(p2[0])}')
    for n in ('cal+cc', 'spline+cc'):
        bb = boot(100 * (T_('dropfit') - T_(n))); pq = wp(T_(n), T_('dropfit')); F(f'   targeted, dropfit minus {n} ({100*T_(n).mean():.1f}) {bb[0]:+.1f} [{bb[1]:+.1f}, {bb[2]:+.1f}], higher for {pq[1]}, lower for {pq[2]}, p {pfmt(pq[0])}; {n} minus all-channel {100*(T_(n)-T_("full")).mean():+.1f}')
    F(f'   spline minus all-channel {100*(T_("spline")-T_("full")).mean():+.1f}; largest absolute mean difference of a fill+refit arm from dropfit {100*max(abs((T_(n)-T_("dropfit")).mean()) for n in ("spline+refit", "cal+refit")):.2f}')
    t2 += f'{ds} & {100*T_("full").mean():.1f} & ' + ' & '.join(f'{100*T_(n).mean():.1f}' for n in ('spline', 'cal+cc', 'dropfit', 'spline+refit', 'cal+refit')) + f' & ${sg(b1[0])}$ [${sg(b1[1])}$, ${sg(b1[2])}$] & ${sg(b2[0])}$ [${sg(b2[1])}$, ${sg(b2[2])}$] \\\\\n'
    for n in ('spline+refit', 'cal+refit'):
        bb = boot(100 * (T_(n) - T_('dropfit'))); F(f'   targeted, {n} minus dropfit {bb[0]:+.2f} [{bb[1]:+.2f}, {bb[2]:+.2f}], p {pfmt(wp(T_(n), T_("dropfit"))[0])}')
    for kind in ('random', 'cluster'):
        lv = np.array([np.mean([d_['dropfit'] for d_ in ff[s][kind][ks[1]]]) for s in Sx]); bb = boot(100 * (T_('dropfit') - lv))
        F(f'   targeted dropfit minus dropfit with {ks[1][1:]} {kind} channels lost {bb[0]:+.1f} [{bb[1]:+.1f}, {bb[2]:+.1f}], p {pfmt(wp(T_("dropfit"), lv)[0])}')
    F(f'   largest number of the ten sensorimotor channels in any random or neighbouring draw: {max(d_["n_sm"] for s in Sx for kind in ("random", "cluster") for k in ks for d_ in ff[s][kind][k])}')
    for kind in ('random', 'cluster'):
        for k in ks:
            cen, oth = [], []
            for s in Sx:
                D = ff[s][kind][k]; c_ = [d_['dropfit'] - ff[s]['acc_full'] for d_ in D if d_['central']]; n_ = [d_['dropfit'] - ff[s]['acc_full'] for d_ in D if not d_['central']]
                if c_ and n_:
                    cen.append(np.mean(c_)); oth.append(np.mean(n_))
            cen, oth = np.array(cen), np.array(oth); b = boot(100 * (cen - oth)); pv = wp(cen, oth)
            STRAT.append(pv[0])
            F(f'   dropfit minus all-channel, {k[1:]} {kind}: draws that lose C3 or C4 {100*cen.mean():+.1f}, other draws {100*oth.mean():+.1f}; difference {b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}], p {pfmt(pv[0])} ({len(cen)} of {len(Sx)} participants have both kinds of draw)')
F(f' stratification by C3 or C4: {len(STRAT)} tests, smallest unadjusted p {pfmt(min(STRAT))}, smallest Holm-adjusted p over the {len(STRAT)} {pfmt(holm(STRAT).min())}')
write('tab_fillfit.tex', t + '\\bottomrule\n\\end{tabular}\n'); write('tab_target.tex', t2 + '\\bottomrule\n\\end{tabular}\n'); F()
# spline with the standard sphere fit of MNE-Python (docs/SETTINGS_SPLINE_SPHERE.md; sensitivity analysis)
SPH = {'EEGMMIDB': 'eegmmidb.json', 'Cho 2017': 'cho.json', 'BCI IV 2a': 'bci2a.json'}
if all(os.path.exists(R('v2_spline_sphere', f)) for f in SPH.values()):
    F('SPLINE WITH THE STANDARD SPHERE FIT (tangent-space decoder kept; balanced accuracy; differences in percentage points with 95% bootstrap interval)')
    t = '\\begin{tabular}{llrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{Spline, decoder kept} & & \\multicolumn{2}{c}{Refit minus sphere-fit spline} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}\nData set & Lost channels & Benchmark & Sphere fit & Sphere fit minus benchmark & Refit & Difference & $p_{\\mathrm{adj}}$ \\\\\n\\midrule\n'
    for ds, (o, rc, dm, ks, dims, nch) in OLDW.items():
        sp = J('v2_spline_sphere', SPH[ds]); ff = FFD[ds]; Sx = sorted(sp, key=int); assert set(Sx) == set(o), ds; rows_, ps, ps0 = [], [], []
        for kind in ('random', 'cluster'):
            for k in ks:
                g = lambda n: np.array([np.mean([d_[n] for d_ in sp[s][kind][k]]) for s in Sx])
                assert np.allclose(g('spline'), [o[s][kind][k]['spline']['bacc'] for s in Sx], atol=1e-9)
                df = np.array([o[s][kind][k]['dropfit']['bacc'] for s in Sx]); pv = wp(g('spline_std'), df); p0 = wp(g('spline'), df); ps.append(pv[0]); ps0.append(p0[0])
                rows_.append((f'{k[1:]}, ' + ('random' if kind == 'random' else 'neighbouring'), g('spline'), g('spline_std'), df, pv, max(d_['wdiff'] for s in Sx for d_ in sp[s][kind][k])))
        H, H0 = holm(ps), holm(ps0)
        for i, (lab, a, b, df, pv, wd) in enumerate(rows_):
            b1, b2 = boot(100 * (b - a)), boot(100 * (df - b)); pd = wp(a, b)
            F(f' {ds}, {lab} (n={len(Sx)}): benchmark spline {100*a.mean():.1f}, sphere-fit spline {100*b.mean():.1f}; sphere fit minus benchmark {b1[0]:+.2f} [{b1[1]:+.2f}, {b1[2]:+.2f}], sphere fit higher for {pd[1]}, lower for {pd[2]}, p {pfmt(pd[0])} | refit {100*df.mean():.1f}; refit minus sphere-fit spline {b2[0]:+.1f} [{b2[1]:+.1f}, {b2[2]:+.1f}], higher for {pv[1]}, lower for {pv[2]}, p {pfmt(pv[0])}, Holm {pfmt(H[i])} (benchmark spline: Holm over the same four {pfmt(H0[i])}) | largest absolute difference of the two interpolation matrices {wd:.3g}')
            t += (ds if i == 0 else '') + f' & {lab} & {100*a.mean():.1f} & {100*b.mean():.1f} & ${b1[0]:+.2f}$ [${b1[1]:+.2f}$, ${b1[2]:+.2f}$] & {100*df.mean():.1f} & ${sg(b2[0])}$ [${sg(b2[1])}$, ${sg(b2[2])}$] & {pfmt(H[i])} \\\\\n'
        a, b, df = np.array([sp[s]['targeted']['spline'] for s in Sx]), np.array([sp[s]['targeted']['spline_std'] for s in Sx]), np.array([ff[s]['targeted']['dropfit'] for s in Sx])
        assert np.allclose(a, [ff[s]['targeted']['spline'] for s in Sx], atol=1e-9)
        b1, b2 = boot(100 * (b - a)), boot(100 * (df - b)); pv = wp(b, df); pd = wp(a, b)
        F(f' {ds}, ten sensorimotor channels (n={len(Sx)}): benchmark spline {100*a.mean():.1f}, sphere-fit spline {100*b.mean():.1f}; sphere fit minus benchmark {b1[0]:+.2f} [{b1[1]:+.2f}, {b1[2]:+.2f}], sphere fit higher for {pd[1]}, lower for {pd[2]}, p {pfmt(pd[0])} | refit {100*df.mean():.1f}; refit minus sphere-fit spline {b2[0]:+.1f} [{b2[1]:+.1f}, {b2[2]:+.1f}], higher for {pv[1]}, lower for {pv[2]}, p {pfmt(pv[0])} (unadjusted) | largest absolute difference of the two interpolation matrices {max(sp[s]["targeted"]["wdiff"] for s in Sx):.3g}')
        t += f' & 10, sensorimotor & {100*a.mean():.1f} & {100*b.mean():.1f} & ${b1[0]:+.2f}$ [${b1[1]:+.2f}$, ${b1[2]:+.2f}$] & {100*df.mean():.1f} & ${sg(b2[0])}$ [${sg(b2[1])}$, ${sg(b2[2])}$] & {pfmt(pv[0])}$^{{\\ast}}$ \\\\\n' + ('\\midrule\n' if ds != 'BCI IV 2a' else '')
    write('tab_sphere.tex', t + '\\bottomrule\n\\end{tabular}\n'); F()

open(os.path.join(ROOT, 'paper', 'facts.txt'), 'w', encoding='utf-8').write('\n'.join(facts) + '\n')
# ---------------------------------------------------------------- figures
# PLOS ONE figure files: TIFF, 300 dpi, RGB without alpha, LZW, Arial 8 pt or larger, at most 2250 pixels wide.
# One colour and one marker per method in every figure. Individual participants are drawn in light grey where a
# figure shows them; nothing in a figure is a number that the tables or facts.txt do not also carry.
plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'axes.titlesize': 8, 'axes.labelsize': 8})
INK = '#222222'; PERS = '#b9bdc2'
COL = {'spline': '#7a7f87', 'cal+cc': '#1f6fb5', 'dropfit': '#d1570d', 'cal': '#1f6fb5'}; MRK = {'spline': 's', 'cal+cc': '^', 'dropfit': 'o', 'cal': '^'}
TIF = {'fig_scheme': 'Fig1', 'fig_bci': 'Fig2', 'fig_acc': 'Fig3'}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, name + '.png'), dpi=300, bbox_inches='tight')
    if name in TIF:
        import io
        from PIL import Image
        buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=300, bbox_inches='tight', pad_inches=0.03); buf.seek(0)
        im = Image.open(buf).convert('RGB'); assert 789 <= im.size[0] <= 2250 and im.size[1] <= 2625, im.size
        im.save(os.path.join(FIG, TIF[name] + '.tif'), compression='tiff_lzw', dpi=(300, 300))
    plt.close(fig)


def letter(ax, k, title):
    ax.set_title(title, loc='center', color=INK); ax.text(-0.02, 1.06, 'ABCD'[k], transform=ax.transAxes, fontsize=10, fontweight='bold', ha='right', va='bottom', color=INK)


# Fig 2: the two-session confirmatory test, every participant
BC = [('random', 'k3', '3 lost, random'), ('random', 'k6', '6 lost, random'), ('cluster', 'k3', '3 lost, neighbouring'), ('cluster', 'k6', '6 lost, neighbouring')]
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.7), sharey=True); xs = np.arange(4)
for k, (kind, kk, lab) in enumerate(BC):
    ax = axs[k]; Y = 100 * np.array([[bper[s]['acc_full']] + [bper[s][kind][kk][m]['bacc'] for m in ('spline', 'cal+cc', 'dropfit')] for s in S9])
    for y in Y:
        ax.plot(xs, y, color=PERS, lw=0.7, marker='o', ms=2, zorder=2)
    ax.plot(xs, Y.mean(0), color=INK, lw=1.4, marker='o', ms=4, zorder=4); ax.axhline(25, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(xs); ax.set_xticklabels(['All', 'Spline', 'Fill +\ncorr.', 'Refit']); ax.set_xlim(-0.35, 3.35); ax.set_ylim(15, 90); letter(ax, k, lab)
axs[0].set_ylabel('Balanced accuracy (%)'); axs[0].text(3.3, 26.5, 'chance', ha='right', va='bottom', color=INK)
fig.tight_layout(w_pad=0.6); save(fig, 'fig_bci')


# Fig 3: paired differences in balanced accuracy on the single-session data, every participant
def diff(r, S, kind, k, other):
    return 100 * np.array([r[s][kind][k]['dropfit']['bacc'] - r[s][kind][k][other]['bacc'] for s in S])


fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.2), sharey='row'); g = np.random.default_rng(1)
for i, (dname, data) in enumerate((('Tangent-space decoder', ts), ('CSP + LDA', csp))):
    for j, (ds, r) in enumerate(data.items()):
        ax = axs[i, j]; S = list(r)
        for q, other in enumerate(('spline', 'cal+cc')):
            for c, (kind, k) in enumerate(CONDS):
                d = diff(r, S, kind, k, other); x0 = c + (q - 0.5) * 0.36; m, lo, hi = boot(d)
                ax.plot(x0 + g.uniform(-0.11, 0.11, len(d)), d, ls='', marker='o', ms=1.8, mfc=PERS, mec='none', zorder=2)
                ax.errorbar([x0], [m], yerr=[[m - lo], [hi - m]], fmt=MRK[other], ms=4.5, color=COL[other], mec=INK, mew=0.5, ecolor=INK, elinewidth=0.9, capsize=2, zorder=5,
                            label={'spline': 'Refit minus spline', 'cal+cc': 'Refit minus calibration fill + correction'}[other] if c == 0 else None)
        ax.axhline(0, color=INK, lw=0.6, zorder=1); ax.set_xticks(np.arange(4)); ax.set_xticklabels([CLAB[c].replace(', ', '\n') for c in CONDS]); letter(ax, 2 * i + j, f'{dname}, {ds} (n = {len(S)})')
        if j == 0:
            ax.set_ylabel('Difference in balanced accuracy\n(percentage points)')
        if i == 1:
            ax.set_xlabel('Lost channels')
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=2, frameon=False, handletextpad=0.3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.955)); save(fig, 'fig_acc')


# Figs A and B of S1 Text: changed predictions, means with intervals
def intervals(name, rows, methods, labels, getter, w=0.24):
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.6), sharey=True)
    top = 0
    for i, (rname, data) in enumerate(rows):
        for j, (ds, r) in enumerate(data.items()):
            ax = axs[i, j]; S = list(r)
            for q, n in enumerate(methods):
                st = np.array([boot(getter(r, S, kind, k, n, i)) for kind, k in CONDS]); x = np.arange(4) + (q - (len(methods) - 1) / 2) * w
                ax.errorbar(x, st[:, 0], yerr=[st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]], fmt=MRK[n], ms=4.5, color=COL[n], mec=INK, mew=0.5, ecolor=INK, elinewidth=0.9, capsize=2, label=labels[n])
                top = max(top, st[:, 2].max())
            ax.set_xticks(np.arange(4)); ax.set_xticklabels([CLAB[c].replace(', ', '\n') for c in CONDS]); letter(ax, 2 * i + j, f'{rname}, {ds} (n = {len(S)})')
            if j == 0:
                ax.set_ylabel('Changed predictions (%)')
            if i == 1:
                ax.set_xlabel('Lost channels')
    axs[0, 0].set_ylim(0, 1.06 * top)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=3, frameon=False, handletextpad=0.3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, name)


intervals('fig_change', (('Tangent-space decoder', ts), ('CSP + LDA', csp)), ('spline', 'cal+cc', 'dropfit'), {'spline': 'Spline', 'cal+cc': 'Calibration fill + correction', 'dropfit': 'Drop and refit'},
          lambda r, S, kind, k, n, i: 100 * np.array([r[s][kind][k][n]['chg'] for s in S]))
intervals('fig_eegnet', (('EEGNet, standard training', dp), ('EEGNet, channel-dropout training', dp)), ('spline', 'cal'), {'spline': 'Spline', 'cal': 'Calibration fill'},
          lambda r, S, kind, k, n, i: 100 * np.array([r[s][kind][('plain', 'chdrop')[i]][k][n]['chg'] for s in S]), w=0.3)

# Fig 1: what each route needs from calibration
fig, ax = plt.subplots(figsize=(7.4, 3.9)); ax.set_xlim(-3, 107); ax.set_ylim(-4, 52); ax.axis('off')


def box(x, y, w, h, text, ec=INK, lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=0.8', fc='white', ec=ec, lw=lw)); ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8, color=INK)


def arrow(x0, y0, x1, y1, ls='-', col=INK, lw=0.7):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, shrinkA=0, shrinkB=0, linestyle=ls))


ax.text(1, 50.5, 'At calibration', fontsize=8, fontweight='bold', color=INK, va='center'); ax.text(6, 23.5, 'After channel loss', fontsize=8, fontweight='bold', color=INK, va='center')
box(0, 35, 21, 11, 'Calibration recording\n(all channels)'); box(27, 41, 38, 7, 'Decoder fitted on all channels'); box(27, 31, 38, 7, 'Calibration covariance')
arrow(21.4, 42, 26.6, 44.5); arrow(21.4, 39, 26.6, 34.5)
box(6, 8, 15, 11, 'Test trials with\nlost channels')
box(27, 17.5, 38, 7.5, '1. Fill: spline (electrode positions)\nor calibration fill (calibration covariance)'); box(27, 8, 38, 7.5, '2. Fill + covariance correction\n(calibration covariance)')
box(27, -2, 38, 7.5, '3. Drop the channels and refit\n(calibration trials)', ec=COL['dropfit'], lw=1.3)
for y in (21.25, 11.75, 1.75):
    arrow(21.4, 13.5, 26.6, y)
arrow(46, 30.6, 46, 25.4, ls=(0, (3, 2)))
ax.plot([65.4, 68.5, 68.5], [33, 33, 9.6], color=INK, lw=0.7, linestyle=(0, (3, 2))); arrow(68.5, 9.6, 65.4, 9.6, ls=(0, (3, 2)))  # the covariance also reaches route 2
ax.plot([65.4, 80], [44.5, 44.5], color=INK, lw=0.7); arrow(80, 44.5, 80, 23.4)  # the same decoder, kept
ax.plot([3.5, 3.5], [34.6, 1.75], color=COL['dropfit'], lw=1.0); arrow(3.5, 1.75, 26.6, 1.75, col=COL['dropfit'], lw=1.0)
ax.text(2.0, 12, 'calibration trials', rotation=90, fontsize=8, color=INK, ha='center', va='center')
box(72, 10, 16, 13, 'All-channel\ndecoder,\nunchanged'); box(72, -2, 16, 7.5, 'Refitted\ndecoder', ec=COL['dropfit'], lw=1.3)
arrow(65.4, 21.25, 71.6, 19); arrow(65.4, 11.75, 71.6, 14); arrow(65.4, 1.75, 71.6, 1.75)
box(93, 4, 12, 13, 'Predicted\nclass'); arrow(88.4, 16.5, 92.6, 12.5); arrow(88.4, 1.75, 92.6, 8)
save(fig, 'fig_scheme')

print('\n'.join(facts[:12])); print('...', len(facts), 'fact lines; tables:', sorted(os.listdir(TAB)), 'figures:', sorted(f for f in os.listdir(FIG) if f.endswith('.png')))
