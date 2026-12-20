"""Chapter 3. Missing data: diagnose, then decide.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in Chapter 3
and redraws Figures 3.1 to 3.4.
Data: Diabetes 130-US hospitals (UCI 296), household power (UCI 235, cached parse
written by ch06.py), SECOM (UCI 179)."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (needed before scikit-learn 1.10; harmless after)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

DIAB = os.path.join(ROOT, 'data', 'diabetic_data.csv')
HOUSE = os.path.join(ROOT, 'data', 'cache_household_C.pkl')
SECOM = os.path.join(ROOT, 'data', 'secom.data')
IMG = os.path.join(ROOT, 'images', '')
warnings.filterwarnings('ignore', category=UserWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

# ---------------------------------------------------------------- 3.1 count it, then map it
raw = pd.read_csv(DIAB, dtype=str, keep_default_na=False)
print('rows, columns', raw.shape, '| empty cells', int((raw == '').sum().sum()))
print("cells written '?':", int((raw == '?').sum().sum()))
print("A1Cresult as written:", raw.A1Cresult.value_counts().to_dict())
print("max_glu_serum as written:", raw.max_glu_serum.value_counts().to_dict())

naive = pd.read_csv(DIAB, na_values='?', low_memory=False)          # pandas defaults also turn 'None' into NaN
print('naive read: missing per column', naive.isna().sum()[naive.isna().sum() > 0].to_dict())
print('naive read: rows with no missing cell', int(naive.notna().all(axis=1).sum()))

d = pd.read_csv(DIAB, na_values='?', keep_default_na=False, low_memory=False)
miss = d.isna()
per_col = miss.sum()[miss.sum() > 0].sort_values(ascending=False)
print('missing per column (?)'); print(pd.DataFrame({'n': per_col, 'pct': (per_col / len(d) * 100).round(2)}))
print('A1C not measured', int((d.A1Cresult == 'None').sum()), round((d.A1Cresult == 'None').mean() * 100, 1),
      '| glucose not measured', int((d.max_glu_serum == 'None').sum()), round((d.max_glu_serum == 'None').mean() * 100, 1))
codes = {'admission_type_id': [5, 6, 8], 'discharge_disposition_id': [18, 25, 26],
         'admission_source_id': [9, 15, 17, 20, 21]}
for c, v in codes.items():
    m = d[c].isin(v)
    print(f'coded-missing {c} {v}: {int(m.sum())} ({m.mean()*100:.1f}%)')
print('gender Unknown/Invalid', int((d.gender == 'Unknown/Invalid').sum()))
row_n = miss.sum(axis=1)
print('cells missing per row', row_n.value_counts().sort_index().to_dict())
print('complete rows', int((row_n == 0).sum()), '| complete without weight',
      int((miss.drop(columns='weight').sum(axis=1) == 0).sum()))
QC = ['weight', 'medical_specialty', 'payer_code', 'race', 'diag_3', 'diag_2', 'diag_1']
pat = miss[QC].astype(int).astype(str).agg(''.join, axis=1).value_counts()
print('distinct patterns', len(pat)); print(pat.head(6))
print('top 4 patterns cover', int(pat.head(4).sum()), round(pat.head(4).sum() / len(d) * 100, 1), '%')

# ---------------------------------------------------------------- Figure 3.1
apply()
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.2, gridspec_kw={'width_ratios': [1.45, 1]})
lab = ['weight', 'medical_specialty', 'payer_code', 'race', 'diag_3', 'diag_2', 'diag_1', 'A1Cresult', 'max_glu_serum']
val = [miss[c].mean() * 100 for c in lab[:7]] + [(d.A1Cresult == 'None').mean() * 100, (d.max_glu_serum == 'None').mean() * 100]
order = np.argsort(val)
cols = [ORANGE if lab[i] in ('A1Cresult', 'max_glu_serum') else BLUE for i in order]
a1.barh([lab[i] for i in order], [val[i] for i in order], color=cols, height=0.65)
for k, i in enumerate(order):
    a1.text(val[i] + 1.5, k, f'{val[i]:.1f}%' if val[i] >= 1 else f'{val[i]:.2f}%', va='center',
            fontsize=8.5, color='#3a3a3a')
a1.set_xlim(0, 118); a1.set_xlabel('Share of 101,766 encounters (%)'); a1.grid(axis='y', visible=False)
a1.text(60, 0.9, "blue: written '?'\norange: written 'None'\n(test not done)", fontsize=8.5, color=GREY, va='center')
rc = row_n.value_counts().sort_index()
a2.bar(rc.index, rc.values / 1000, color=[ORANGE if i == 0 else BLUE for i in rc.index], width=0.7)
for i, v in rc.items():
    a2.text(i, v / 1000 + 1, f'{v:,}', ha='center', fontsize=8, color='#3a3a3a')
a2.set_xticks(range(6)); a2.set_xlabel("'?' cells in the row"); a2.set_ylabel('Encounters (thousands)'); a2.set_ylim(0, 62)
a2.grid(axis='x', visible=False)
finish(fig, (a1, a2), title='Only 1,043 of 101,766 encounters are complete',
       subtitle="Diabetes encounters · missing share per column (left) and '?' cells per row (right)",
       path=IMG + 'ch03_fig_01.png')

# ---------------------------------------------------------------- 3.3 compare rows with and without the gap
d['r30'] = (d.readmitted == '<30').astype(int)
d['er'] = (d.admission_source_id == 7).astype(int)
rows = []
for c in ['weight', 'medical_specialty', 'payer_code', 'race']:
    m = d[c].isna()
    p = stats.chi2_contingency(pd.crosstab(m, d.r30))[1]
    rows.append([c, int(m.sum()), d.r30[m].mean(), d.r30[~m].mean(), d.er[m].mean(), d.er[~m].mean(),
                 d.num_lab_procedures[m].mean(), d.num_lab_procedures[~m].mean(),
                 d.number_inpatient[m].mean(), d.number_inpatient[~m].mean(), p])
cmp_ = pd.DataFrame(rows, columns=['col', 'n_missing', 'r30_miss', 'r30_known', 'er_miss', 'er_known',
                                   'lab_miss', 'lab_known', 'inp_miss', 'inp_known', 'chi2_p'])
print(cmp_.round(4).to_string())
print('chi-square p, missing against <30:', {r.col: f'{r.chi2_p:.1e}' for r in cmp_.itertuples()})
dsort = d.sort_values('encounter_id').reset_index(drop=True)
first_paid = dsort.encounter_id[dsort.payer_code.notna()].min()
pre = dsort.encounter_id < first_paid
print('payer_code missing in all of the first', int(pre.sum()), 'encounters by encounter_id; after them',
      round(dsort.payer_code[~pre].isna().mean() * 100, 1), '%')
dsort['dec'] = pd.qcut(dsort.encounter_id, 10, labels=False)
by_dec = dsort.groupby('dec')[['payer_code', 'medical_specialty', 'weight', 'race']].apply(lambda g: g.isna().mean() * 100)
print('missing % by encounter_id decile'); print(by_dec.round(1))

# ---------------------------------------------------------------- 3.3 Little's MCAR test on five SECOM sensors
def em_mvn(Y, iters=1000, tol=1e-9):
    """Maximum-likelihood mean and covariance of a normal model with gaps (EM)."""
    n, p = Y.shape
    M = np.isnan(Y)
    mu, S = np.nanmean(Y, 0), np.diag(np.nanvar(Y, 0))
    for _ in range(iters):
        T1, T2 = np.zeros(p), np.zeros((p, p))
        for pat in np.unique(M, axis=0):
            rows, o, m = (M == pat).all(1), ~pat, pat
            Yo = Y[np.ix_(rows, o)]
            Yh = np.empty((rows.sum(), p)); Yh[:, o] = Yo
            C = np.zeros((p, p))
            if m.any():
                B = S[np.ix_(m, o)] @ np.linalg.inv(S[np.ix_(o, o)])
                Yh[:, m] = mu[m] + (Yo - mu[o]) @ B.T
                C[np.ix_(m, m)] = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
            T1 += Yh.sum(0); T2 += Yh.T @ Yh + rows.sum() * C
        mu2 = T1 / n; S2 = T2 / n - np.outer(mu2, mu2)
        done = max(np.abs(mu2 - mu).max(), np.abs(S2 - S).max()) < tol
        mu, S = mu2, S2
        if done:
            break
    return mu, S


def little_test(Y):
    """Little (1988): d2 = sum over patterns of n_j (ybar_j - mu)' S^-1 (ybar_j - mu)."""
    Y = np.asarray(Y, float)
    M = np.isnan(Y)
    mu, S = em_mvn(Y)
    d2, df = 0.0, 0
    for pat in np.unique(M, axis=0):
        o = ~pat
        if not o.any():
            continue
        rows = (M == pat).all(1)
        diff = Y[np.ix_(rows, o)].mean(0) - mu[o]
        d2 += rows.sum() * diff @ np.linalg.inv(S[np.ix_(o, o)]) @ diff
        df += o.sum()
    df -= Y.shape[1]
    return d2, df, stats.chi2.sf(d2, df)


Xs = pd.read_csv(SECOM, sep=' ', header=None)
Xs.columns = [f's{i}' for i in range(Xs.shape[1])]
labs = pd.read_csv(SECOM.replace('secom.data', 'secom_labels.data'), sep=' ', header=None, names=['y', 'ts'])
run_ts = pd.to_datetime(labs.ts, format='%d/%m/%Y %H:%M:%S')
lcols = ['s7', 's40', 's546', 's20', 's86']
print("Little test sensors", lcols, 'missing', Xs[lcols].isna().sum().to_dict(),
      '| runs with a gap', int(Xs[lcols].isna().any(axis=1).sum()))
d2, df_, p_ = little_test(Xs[lcols].values)
print(f"Little test, five sensors: d2 {d2:.1f} df {df_} p {p_:.2f}")
Tday = Xs[lcols].copy()
Tday['day'] = (run_ts - run_ts.min()).dt.total_seconds() / 86400
d2b, dfb, pb = little_test(Tday.values)
print(f"Little test, with run day: d2 {d2b:.1f} df {dfb} p {pb:.1e}")
print('s546 missing share by month', Xs.s546.isna().groupby(run_ts.dt.month).mean().round(3).to_dict())
try:
    from pyampute.exploration.mcar_statistical_tests import MCARTest
    print('pyampute check, p:', round(MCARTest(method='little').little_mcar_test(Xs[lcols]), 3),
          '| with day:', f"{MCARTest(method='little').little_mcar_test(Tday):.1e}")
except ImportError:
    print('pyampute not installed; skip the cross-check')
full5 = Xs[lcols].dropna().values
rng_l = np.random.default_rng(0)
rej = 0
for _ in range(200):
    Z = full5.copy()
    for j, k in enumerate([0.01, 0.02, 0.17]):
        Z[rng_l.random(len(Z)) < k, j] = np.nan
    rej += little_test(Z)[2] < 0.05
print('control: complete runs', len(full5), '| random-gap copies rejected at 5%:', rej, 'of 200')
# The same control over ten seeds, and on normal data with the complete runs' mean and covariance
def control(data, seed, copies=200):
    r_ = np.random.default_rng(seed)
    out = 0
    for _ in range(copies):
        Z = data.copy()
        for j, k in enumerate([0.01, 0.02, 0.17]):
            Z[r_.random(len(Z)) < k, j] = np.nan
        out += little_test(Z)[2] < 0.05
    return out


real10 = [int(control(full5, sd)) for sd in range(10)]
print('control, ten seeds: rejections per 200', real10, '| total', sum(real10), 'of 2000 =', f'{sum(real10)/2000:.1%}')
gauss = [int(control(np.random.default_rng(100 + sd).multivariate_normal(full5.mean(0), np.cov(full5.T), len(full5)), sd))
         for sd in range(8)]
print('control on normal data, eight seeds:', gauss, '| total', sum(gauss), 'of 1600 =', f'{sum(gauss)/1600:.1%}')

# ---------------------------------------------------------------- Figure 3.2
apply()
fig, ax = new_fig(h=4.2)
x = np.arange(1, 11)
for c, col, name in [('payer_code', ORANGE, 'payer_code'), ('medical_specialty', BLUE, 'medical_specialty'),
                     ('weight', GREY, 'weight'), ('race', GREEN, 'race')]:
    ax.plot(x, by_dec[c].values, color=col, marker='o', ms=4)
    ax.text(10.2, by_dec[c].values[-1], name, va='center', fontsize=9, color=col)
ax.set_xticks(x); ax.set_xlim(0.7, 12.6); ax.set_ylim(-3, 105)
ax.set_xlabel('Tenth of the file by encounter_id (1 = lowest IDs)'); ax.set_ylabel('Missing (%)')
finish(fig, ax, title='Where a value is missing depends on the record',
       subtitle='Diabetes encounters · missing share by tenth of encounter_id', path=IMG + 'ch03_fig_02.png')

# ---------------------------------------------------------------- 3.4 options: what each choice costs
w_mode = d.weight.value_counts()
print('weight known', int(d.weight.notna().sum()), '| mode', w_mode.index[0], int(w_mode.iloc[0]),
      '| after mode fill the mode holds', round((w_mode.iloc[0] + d.weight.isna().sum()) / len(d) * 100, 1), '%')
spec = d.medical_specialty.fillna('Unknown')
print('medical_specialty levels', d.medical_specialty.nunique(), '| largest levels after the fill:',
      spec.value_counts().head(2).to_dict())
cc = miss.drop(columns='weight').sum(axis=1) == 0
print('ER share: all rows', round(d.er.mean() * 100, 1), '% | complete without weight', round(d.er[cc].mean() * 100, 1), '%')

# ---------------------------------------------------------------- 3.7 does the answer change?
d['inp'] = d.number_inpatient.clip(upper=5)
d['a1c'] = (d.A1Cresult != 'None').astype(int)
known = d[QC].notna()
sets = {'All rows': pd.Series(True, index=d.index),
        'medical_specialty known': known.medical_specialty,
        'Every column but weight known': known.drop(columns='weight').all(axis=1),
        'weight known': known.weight,
        'Every column known': known.all(axis=1)}
for k, m in sets.items():
    s = d[m]
    f = smf.logit('r30 ~ inp + a1c + time_in_hospital', data=s).fit(disp=0)
    ci = np.exp(f.conf_int())
    print(f"{k:30s} n={len(s):7,d}  <30 rate {s.r30.mean()*100:5.2f}%  "
          f"OR prior stay {np.exp(f.params.inp):.2f} [{ci.loc['inp', 0]:.2f}, {ci.loc['inp', 1]:.2f}]  "
          f"OR A1C tested {np.exp(f.params.a1c):.2f} [{ci.loc['a1c', 0]:.2f}, {ci.loc['a1c', 1]:.2f}]")

# ---------------------------------------------------------------- 3.7 multiple imputation, Rubin's rules
d['mc'] = d.payer_code.eq('MC').astype(float).where(d.payer_code.notna())
d['age_n'] = d.age.str[1:].str.split('-').str[0].astype(int)
d['order'] = d.encounter_id.rank(pct=True)
print('Medicare flag: missing', int(d.mc.isna().sum()), f'({d.mc.isna().mean()*100:.1f}%)',
      '| MC share among known', round(d.mc.mean(), 4))
print('MC share by age band (known rows)', d.groupby('age_n').mc.mean().round(3).to_dict())
fm = 'r30 ~ inp + a1c + time_in_hospital + mc'
mcols = ['mc', 'r30', 'inp', 'a1c', 'time_in_hospital', 'age_n', 'order',
         'number_emergency', 'num_medications', 'number_diagnoses']
def logit_fit(s):
    r = smf.logit(fm, data=s).fit(disp=0)
    return r.params, r.bse ** 2
def or_ci(p, v, c):
    se = np.sqrt(v[c])
    return f'{np.exp(p[c]):.3f} ({np.exp(p[c] - 1.96*se):.3f} to {np.exp(p[c] + 1.96*se):.3f})'
res = {}
s_cc = d.dropna(subset=['mc'])
res['Complete case, payer known'] = (len(s_cc),) + logit_fit(s_cc)
# imputation model: a logistic regression of the flag on the outcome and eight other columns
known = d.payer_code.notna()
gm = 'mc ~ ' + ' + '.join(mcols[1:])
p_all = smf.logit(gm, data=d[known]).fit(disp=0).predict(d[~known])
one = d.mc.copy(); one[~known] = (p_all > 0.5).astype(float)
print(f'imputation model on known rows: mean predicted share for missing rows {p_all.mean():.3f}, '
      f'share above 0.5 {(p_all > 0.5).mean():.3f}')
res['One fill, most likely value'] = (len(d),) + logit_fit(d.assign(mc=one))
# multiple imputation: each copy refits the imputation model on a bootstrap sample of the known rows
# (so the copies differ in the model as well as in the draws), then draws every missing flag as 0 or 1
M = 40
def pooled(refit):
    rng = np.random.default_rng(0)
    Qs, Us = [], []
    for k in range(M):
        boot = d[known].sample(frac=1, replace=True, random_state=k) if refit else d[known]
        p = smf.logit(gm, data=boot).fit(disp=0).predict(d[~known])
        mc = d.mc.copy(); mc[~known] = (rng.random(len(p)) < p).astype(float)
        q, u = logit_fit(d.assign(mc=mc))
        Qs.append(q); Us.append(u)
    Qs, Us = pd.DataFrame(Qs), pd.DataFrame(Us)
    qbar, W, B = Qs.mean(), Us.mean(), Qs.var(ddof=1)
    return qbar, W, B, W + (1 + 1 / M) * B
qbar, W, B, T = pooled(True)
res[f'Multiple imputation, m = {M}'] = (len(d), qbar, T)
for k, (n_, p_, v_) in res.items():
    print(f'{k:30s} n={n_:7,d}  OR Medicare {or_ci(p_, v_, "mc")}  SE {np.sqrt(v_["mc"]):.4f}  '
          f'OR A1C {or_ci(p_, v_, "a1c")}  OR prior stay {or_ci(p_, v_, "inp")}')
lam = (1 + 1 / M) * B['mc'] / T['mc']
print(f"Rubin, Medicare: W {W['mc']:.6f}  B {B['mc']:.6f}  T {T['mc']:.6f}  between share {lam:.2f}  "
      f"degrees of freedom (m - 1) / share^2 = {(M - 1) / lam**2:.0f}")
# the same draws from a model fitted once: the copies share one model's errors
q0, W0, B0, T0 = pooled(False)
print(f"model fitted once, m = {M}: OR Medicare {or_ci(q0, T0, 'mc')}  SE {np.sqrt(T0['mc']):.4f}  "
      f"between share {(1 + 1 / M) * B0['mc'] / T0['mc']:.2f}")
# scikit-learn's IterativeImputer with sample_posterior=True and 10 seeds, draws rounded to 0 or 1:
# with one incomplete column its model is the same in every copy
Qs, Us = [], []
for k in range(10):
    drawn = IterativeImputer(sample_posterior=True, random_state=k).fit_transform(d[mcols])[:, 0]
    q, u = logit_fit(d.assign(mc=drawn.round().clip(0, 1)))
    Qs.append(q['mc']); Us.append(u['mc'])
Wk, Bk = np.mean(Us), np.var(Qs, ddof=1); Tk = Wk + 1.1 * Bk
print(f'IterativeImputer draws, rounded, m = 10: OR Medicare {np.exp(np.mean(Qs)):.3f}  SE {np.sqrt(Tk):.4f}  '
      f'between share {1.1 * Bk / Tk:.2f}')

# ---------------------------------------------------------------- 3.5 household: fill by gap length
if not os.path.exists(HOUSE):
    # build the cache once from the raw file (float32, timestamp index)
    raw = pd.read_csv(os.path.join(ROOT, 'data', 'household_power_consumption.txt'),
                      sep=';', na_values='?', low_memory=False)
    raw.index = pd.to_datetime(raw.pop('Date') + ' ' + raw.pop('Time'),
                               format='%d/%m/%Y %H:%M:%S')
    raw.index.name = 'ts'
    raw.astype('float32').to_pickle(HOUSE)
h = pd.read_pickle(HOUSE)
v = h.Global_active_power.astype('float64').values
n = len(v)
cm = np.concatenate([[0], np.cumsum(np.isnan(v))])
rng = np.random.default_rng(0)
res = []
for L in [1, 5, 15, 60, 240, 1440]:
    e = {'linear': [], 'carry': [], 'yesterday': [], 'en_lin': [], 'en_yd': []}
    while len(e['linear']) < 500:
        s = rng.integers(1441, n - L - 1)
        if cm[s + L + 1] - cm[s - 1] > 0 or cm[s - 1440 + L] - cm[s - 1440] > 0:
            continue                       # the gap, its two ends and the day before must all be recorded
        true = v[s:s + L]
        lin = v[s - 1] + (v[s + L] - v[s - 1]) * np.arange(1, L + 1) / (L + 1)
        yd = v[s - 1440:s - 1440 + L]
        e['linear'].append(np.abs(lin - true).mean())
        e['carry'].append(np.abs(v[s - 1] - true).mean())
        e['yesterday'].append(np.abs(yd - true).mean())
        e['en_lin'].append(abs(lin.sum() - true.sum()) / true.sum())
        e['en_yd'].append(abs(yd.sum() - true.sum()) / true.sum())
    res.append({'minutes': L, 'MAE linear': np.mean(e['linear']), 'MAE carry': np.mean(e['carry']),
                'MAE yesterday': np.mean(e['yesterday']), 'energy err linear (median)': np.median(e['en_lin']),
                'energy err yesterday (median)': np.median(e['en_yd'])})
gapfill = pd.DataFrame(res)
print('household masked gaps, 500 per length, kW per minute and median relative energy error')
print(gapfill.round(3).to_string(index=False))
print('mean power', round(np.nanmean(v), 3), 'kW | mean absolute change minute to minute', round(np.nanmean(np.abs(np.diff(v))), 3))
miss_h = np.isnan(v)
runid = np.cumsum(np.r_[True, miss_h[1:] != miss_h[:-1]])
gl = pd.Series(runid[miss_h]).value_counts()
print('missing minutes in gaps of 5 minutes or less', int(gl[gl <= 5].sum()), 'of', int(miss_h.sum()),
      round(gl[gl <= 5].sum() / miss_h.sum() * 100, 2), '% in', int((gl <= 5).sum()), 'gaps')

# ---------------------------------------------------------------- Figure 3.3
apply()
fig, ax = new_fig(h=4.2)
for c, col, name in [('MAE linear', BLUE, 'straight line between the ends'),
                     ('MAE carry', GREY, 'carry the last value forward'),
                     ('MAE yesterday', ORANGE, 'same minutes one day earlier')]:
    ax.plot(gapfill.minutes, gapfill[c], color=col, marker='o', ms=4, label=name)
ax.set_xscale('log'); ax.set_xticks(gapfill.minutes); ax.set_xticklabels(['1', '5', '15', '60', '240', '1,440'])
ax.set_xlabel('Length of the masked gap (minutes, log scale)'); ax.set_ylabel('Mean absolute error (kW)')
ax.set_ylim(0, 1.0); ax.legend(loc='lower right', fontsize=9)
finish(fig, ax, title='Interpolation is only good for a few minutes',
       subtitle='Household meter · 500 recorded stretches per length, hidden and refilled', path=IMG + 'ch03_fig_03.png')

# ---------------------------------------------------------------- 3.6 SECOM: score each fill on hidden values
X = pd.read_csv(SECOM, sep=' ', header=None)
keep = (X.isna().mean() <= 0.5) & (X.nunique() > 1)
U = X.loc[:, keep].values
M0 = np.isnan(U)
print('SECOM usable columns', U.shape[1], '| missing cells', int(M0.sum()), round(M0.mean() * 100, 2), '%',
      '| columns with no gap', int((M0.sum(0) == 0).sum()), '| runs with no gap', int((M0.sum(1) == 0).sum()),
      '| gaps per run median', int(np.median(M0.sum(1))), 'max', int(M0.sum(1).max()))

# gaps come in blocks: sensors share gap patterns, and a near-copy is missing in the same runs
Udf = X.loc[:, keep]
C = Udf.corr().abs().values.copy(); np.fill_diagonal(C, 0)
best = np.nan_to_num(C).argmax(1); cmax = np.nan_to_num(C).max(1)
colpat = pd.Series([M0[:, j].tobytes() for j in range(M0.shape[1])])
gapcols = M0.any(0)
print('sensors with gaps', int(gapcols.sum()), '| distinct gap patterns among them', colpat[gapcols].nunique(),
      '| sensors whose pattern is shared', int((colpat.map(colpat.value_counts()) > 1)[gapcols].sum()))
rr, cc_ = np.where(M0)
near = cmax[cc_] > 0.9
print('missing cells whose sensor has a partner with |r| > 0.9:', int(near.sum()),
      '| partner missing in the same run', round(float(M0[rr, best[cc_]][near].mean()) * 100, 1), '%')


def score(mask):
    Um = U.copy(); Um[mask] = np.nan
    mu = np.nanmean(Um, 0); sd = np.nanstd(Um, 0, ddof=1); sd[sd == 0] = 1
    Z = (Um - mu) / sd; T = (U - mu) / sd                   # scale with the visible values only
    out = {}
    for name, imp in [('median', SimpleImputer(strategy='median')), ('KNN, k = 5', KNNImputer(n_neighbors=5)),
                      ('iterative', IterativeImputer(max_iter=10, n_nearest_features=30, random_state=0))]:
        err = (imp.fit_transform(Z) - T)[mask]
        out[name] = round(float(np.sqrt(np.mean(err ** 2))), 3)
    return out


rng = np.random.default_rng(0)
obs = np.argwhere(~M0)
pick = obs[rng.choice(len(obs), int(0.05 * len(obs)), replace=False)]
A = np.zeros_like(M0); A[pick[:, 0], pick[:, 1]] = True
B = np.zeros_like(M0)
for r_, d_ in zip(rng.choice(len(U), 300, replace=False), rng.choice(len(U), 300, replace=True)):
    B[r_] = M0[d_] & ~M0[r_]                   # hide what another run was missing
sa, sb = score(A), score(B)
print('random cells hidden', int(A.sum()), 'RMSE in SD units', sa)
print('real gap patterns hidden', int(B.sum()), 'RMSE in SD units', sb)

# ---------------------------------------------------------------- Figure 3.4: decision tree
def draw_tree(questions, right_words, leaves, last_leaf, path, title, subtitle, hi=None):
    apply()
    fig, ax = new_fig(h=5.4)
    ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
    n_ = len(questions); qx, qw, qh, lx, lw = 1, 40, 13, 56, 43
    ys = [86 - i * 21 for i in range(n_)]

    def box(x, y, w, t, fc, tc, ec='none'):
        ax.add_patch(FancyBboxPatch((x, y - qh / 2), w, qh, boxstyle='round,pad=0.3,rounding_size=1.2',
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y, t, ha='center', va='center', color=tc, fontsize=9.3, linespacing=1.25)

    def arrow(a, b, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, color=GREY, lw=1.3, **kw))
    other = {'yes': 'no', 'no': 'yes'}
    for i, (q, word, leaf) in enumerate(zip(questions, right_words, leaves)):
        y = ys[i]
        box(qx, y, qw, q, 'white', '#1b1b1b', ec=BLUE)
        box(lx, y, lw, leaf, ORANGE if hi == i else BLUE, 'white')
        arrow((qx + qw + 0.8, y), (lx - 0.8, y))
        ax.text((qx + qw + lx) / 2, y + 1.6, word, ha='center', va='bottom', fontsize=9, color=GREY)
        if i < n_ - 1:
            arrow((qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys[i + 1] + qh / 2 + 0.8))
            ax.text(qx + qw / 2 + 1.2, (y + ys[i + 1]) / 2, other[word], fontsize=9, color=GREY, va='center')
    y = ys[-1] - 21
    arrow((qx + qw / 2, ys[-1] - qh / 2 - 0.8), (lx - 0.8, y), connectionstyle='angle,angleA=-90,angleB=180,rad=0')
    ax.text(qx + qw / 2 + 1.2, y + 4, other[right_words[-1]], fontsize=9, color=GREY)
    box(lx, y, lw, last_leaf, ORANGE if hi == n_ else BLUE, 'white')
    ax.set_ylim(y - 9, 96)
    finish(fig, ax, title=title, subtitle=subtitle, path=path)


draw_tree(['Does the blank mean\n"not done" or "not asked"?', 'Is the column mostly\nempty (over half)?',
           'A time series with\na gap of a few minutes?', 'Does missingness track other\ncolumns or the outcome?'],
          ['yes', 'yes', 'yes', 'no'],
          ['Keep it as its own category;\nnever fill it (3.1)',
           'Drop the column, or keep\nonly a missing flag (3.4)',
           'Interpolate; mark longer\ngaps, never fill them (3.5)',
           'Drop rows or fill simply;\nreport how many (3.4)'],
          'Flag it, keep the rows, score any fill,\nthen test if the answer moves (3.6, 3.7)',
          IMG + 'ch03_fig_04.png', 'Diagnose the gap before choosing the fill',
          'Missing values · whichever leaf, finish with the check of section 3.7', hi=4)

# ---------------------------------------------------------------- numbers quoted in 3.1 and 3.3
m = d.admission_type_id.isin([5, 6, 8])
print('3.1 admission_type 5/6/8:', int(m.sum()), round(m.mean() * 100, 1), '%')
r = d.race.isna()
print('3.3 race missing: mean prior inpatient stays', round(d.number_inpatient[r].mean(), 2), 'vs', round(d.number_inpatient[~r].mean(), 2))
