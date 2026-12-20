"""Chapter 10. From EDA to a decision, end to end (SECOM).
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in the chapter and redraws its figures.
(The stage map in Start here is drawn by ch00_front.py.)
Run:  python ch10.py   (data files in ../data/, figures to ../images/; run python get_data.py first)
Sensor names: column s59 is the 60th column of secom.data (pandas counts from 0).
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import StratifiedTable
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, LIGHT

X = pd.read_csv(DATA + 'secom.data', sep=' ', header=None)
X.columns = [f's{i}' for i in range(X.shape[1])]
lab = pd.read_csv(DATA + 'secom_labels.data', sep=' ', header=None, names=['y', 'ts'])
lab['ts'] = pd.to_datetime(lab['ts'], format='%d/%m/%Y %H:%M:%S')
y = (lab['y'] == 1).astype(int).values
month = lab['ts'].dt.to_period('M')

print('== Opening')
print('runs', X.shape[0], 'sensors', X.shape[1], 'fails', y.sum(), 'passes', (y == 0).sum(),
      'fail rate %', round(y.mean() * 100, 2))
print('first run', lab.ts.min(), 'last run', lab.ts.max(), 'in time order', lab.ts.is_monotonic_increasing)

print('== 10.2 Provenance and audit')
miss = X.isna().mean()
nun = X.nunique()
rowmiss = X.isna().sum(axis=1)
print('missing cells', X.isna().sum().sum(), 'share %', round(X.isna().values.mean() * 100, 2))
print('columns with any missing', (miss > 0).sum(), '| over 50%', (miss > 0.5).sum(),
      '| over 80%', (miss > 0.8).sum(), '| max %', round(miss.max() * 100, 1), '| 2% or more', (miss >= 0.02).sum())
print('per run missing: min', rowmiss.min(), 'median', rowmiss.median(), 'max', rowmiss.max(),
      'complete runs', (rowmiss == 0).sum())
print('per run missing, median by month', rowmiss.groupby(month.values).median().to_dict())
print('constant columns', (nun <= 1).sum(), 'overlap with >50% missing', ((nun <= 1) & (miss > 0.5)).sum())
U = X.loc[:, (miss <= 0.5) & (nun > 1)]
print('usable sensors', U.shape[1])
print('exact duplicate columns', U.T.duplicated().sum())
top_share = U.apply(lambda s: s.value_counts(normalize=True).iloc[0])
print('near-constant (one value in 95%+ of runs)', (top_share >= 0.95).sum())
from scipy.sparse.csgraph import connected_components
c = U.corr().abs().values.copy(); np.fill_diagonal(c, 0)
near = c > 0.99
ngroups, grp = connected_components(near)            # groups of columns linked by |r| > 0.99
gsize = np.bincount(grp)
print('pairs with |r| > 0.99', int(near.sum() // 2), '| columns with such a partner', int(near.any(axis=0).sum()),
      '| groups', int((gsize > 1).sum()), '| largest group', int(gsize.max()), '| left with one column per group', int(ngroups))

print('== 10.3 Time')
print('join check: rows in data', len(X), 'rows in labels', len(lab), 'equal', len(X) == len(lab),
      '| label values', lab.y.value_counts().to_dict(), '| runs repeating an earlier timestamp', lab.ts.duplicated().sum())
g = lab.assign(f=y).groupby(month).agg(runs=('f', 'size'), fails=('f', 'sum'))
g['rate %'] = (g.fails / g.runs * 100).round(1)
print(g)
chi = stats.chi2_contingency(pd.crosstab(month, y))
print('chi-square', round(chi[0], 1), 'dof', chi[2], 'p', f'{chi[1]:.1e}')
half = len(y) // 2
print('first half rate %', round(y[:half].mean() * 100, 1), 'second half %', round(y[half:].mean() * 100, 1))
wk = lab.ts.dt.to_period('W-SUN').dt.start_time
gw = pd.DataFrame({'wk': wk, 'y': y}).groupby('wk').y.agg(['size', 'sum'])
gw['rate %'] = (gw['sum'] / gw['size'] * 100).round(1)
print(gw)
gaps = lab.ts.diff().dt.total_seconds() / 3600
print('median gap h', round(gaps.median(), 2), 'longest gap h', round(gaps.max(), 1), 'ending', lab.ts[gaps.idxmax()])

print('== 10.4 Screen')
def screen(D, yy):
    rows = []
    for col in D:
        a = D.loc[yy == 1, col].dropna(); b = D.loc[yy == 0, col].dropna()
        r = stats.mannwhitneyu(a, b, alternative='two-sided')
        rows.append((col, r.pvalue, 2 * r.statistic / (len(a) * len(b)) - 1, len(a), len(b), a.median(), b.median()))
    R = pd.DataFrame(rows, columns=['sensor', 'p', 'rbc', 'n_fail', 'n_pass', 'med_fail', 'med_pass']).set_index('sensor')
    R['q_bh'] = multipletests(R.p, method='fdr_bh')[1]
    R['p_bonf'] = multipletests(R.p, method='bonferroni')[1]
    return R
R = screen(U, y)
print('tests', len(R), '| raw p < 0.05', (R.p < 0.05).sum(), '| expected by chance', round(0.05 * len(R), 1),
      '| BH q < 0.05', (R.q_bh < 0.05).sum(), '| BH q < 0.10', (R.q_bh < 0.10).sum(),
      '| Bonferroni < 0.05', (R.p_bonf < 0.05).sum())
print(R.sort_values('p').head(10).round(4))

print('== 10.5 Check the top signals')
P = U.groupby(month.values).rank(pct=True)          # rank each sensor within its month
W = screen(P, y)
A = set(R.index[R.q_bh < 0.05]); B = set(W.index[W.q_bh < 0.05])
print('within-month screen: BH q < 0.05', len(B), '| in both lists', sorted(A & B, key=lambda s: int(s[1:])))
print(pd.DataFrame({'rbc_all': R.rbc, 'rbc_within_month': W.rbc}).loc[R.sort_values('p').index[:10]].round(3))
for col in ['s59', 's103', 's247', 's519']:
    print(col, 'missing', X[col].isna().sum(), '| Spearman with run order',
          round(stats.spearmanr(np.arange(len(y)), X[col], nan_policy='omit')[0], 2))
print('s247 vs s519 Spearman', round(stats.spearmanr(X.s247, X.s519, nan_policy='omit')[0], 4))
print('s205 vs s477 Spearman', round(stats.spearmanr(X.s205, X.s477, nan_policy='omit')[0], 4), 'Pearson', round(X.s205.corr(X.s477), 4))
for col in ['s21', 's205', 's477']:
    tt = pd.DataFrame({'v': X[col], 'y': y, 'm': month}).dropna()
    print(' ', col, 'pooled', round(R.rbc[col], 2), 'within-month ranks', round(W.rbc[col], 2), 'by month',
          [round(2 * stats.mannwhitneyu(gg.v[gg.y == 1], gg.v[gg.y == 0]).statistic / ((gg.y == 1).sum() * (gg.y == 0).sum()) - 1, 2)
           for _, gg in tt.groupby('m')])
t = pd.DataFrame({'v': X.s59, 'y': y, 'm': month}).dropna()
for m_, gg in t.groupby('m'):
    a = gg.v[gg.y == 1]; b = gg.v[gg.y == 0]
    print('  s59', m_, 'fails', len(a), 'median fail', round(a.median(), 2), 'median pass', round(b.median(), 2),
          'rank-biserial', round(2 * stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)) - 1, 2))
thr = X.s59[y == 0].quantile(0.9)
print('s59: pass 90th percentile', round(thr, 2), '| share of fails above it', round((X.s59[y == 1] > thr).mean(), 3))
# missingness as a signal
rows = []
for col in X.columns[nun > 1]:
    mm = X[col].isna()
    if mm.sum() < 5 or (~mm).sum() < 5:
        continue
    rows.append((col, mm.sum(), y[mm].mean(), y[~mm].mean(), stats.fisher_exact(pd.crosstab(mm, y))[1]))
M = pd.DataFrame(rows, columns=['sensor', 'n_missing', 'fail_if_missing', 'fail_if_present', 'p']).set_index('sensor')
M['q_bh'] = multipletests(M.p, method='fdr_bh')[1]
print('missingness tests', len(M), '| BH q < 0.05', (M.q_bh < 0.05).sum())
print('block s72, s73, s345, s346: % missing', (miss[['s72', 's73', 's345', 's346']] * 100).round(2).to_dict(), '| all among the >50% columns', bool((miss[['s72', 's73', 's345', 's346']] > 0.5).all()))
print(M.sort_values('p').head(8).round(4))
for col in ['s72', 's247']:
    mm = X[col].isna()
    print(col, 'missing by month'); print(pd.crosstab(month, mm))
    cm = stats.chi2_contingency(pd.crosstab(month, mm))
    print('  share missing by month', (mm.groupby(month).mean() * 100).round(1).to_dict(),
          '| chi-square', round(cm[0], 1), 'dof', cm[2], 'p', f'{cm[1]:.1e}')
    tabs = [pd.crosstab(mm[month == m_], y[month == m_]).reindex(index=[False, True], columns=[0, 1], fill_value=0).values
            for m_ in month.unique()]
    if any((tt == 0).any() for tt in tabs):          # add 0.5 per cell only when a month has an empty cell
        tabs = [tt + 0.5 for tt in tabs]
    st = StratifiedTable(tabs)
    print('  pooled odds ratio within month', round(st.oddsratio_pooled, 2), '| CMH p', round(st.test_null_odds().pvalue, 3),
          '| crude odds ratio', round(stats.contingency.odds_ratio(pd.crosstab(mm, y).values).statistic, 2))

print('== 10.6 Feasibility probe (time-ordered split; everything fit on the training part only)')
n = len(y); cut = int(n * 0.7)
tr = np.arange(cut); te = np.arange(cut, n)
print('train', len(tr), 'runs', lab.ts[0], 'to', lab.ts[cut - 1], 'fails', y[tr].sum(), 'rate %', round(y[tr].mean() * 100, 2))
print('test ', len(te), 'runs', lab.ts[cut], 'to', lab.ts[n - 1], 'fails', y[te].sum(), 'rate %', round(y[te].mean() * 100, 2))
Xtr, Xte = X.iloc[tr], X.iloc[te]
cols = Xtr.columns[(Xtr.isna().mean() <= 0.5) & (Xtr.nunique() > 1)]
ptr = pd.Series([stats.mannwhitneyu(Xtr.loc[y[tr] == 1, c_].dropna(), Xtr.loc[y[tr] == 0, c_].dropna()).pvalue
                 for c_ in cols], index=cols).sort_values()
print('sensors usable in training part', len(cols), '| top 10 chosen on training part', list(ptr.index[:10]))
rng = np.random.default_rng(0)
rng_p = np.random.default_rng(1)
for k in [5, 10, 20, 40]:
    f = ptr.index[:k]
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(class_weight='balanced', max_iter=2000))
    model.fit(Xtr[f], y[tr])
    s = model.predict_proba(Xte[f])[:, 1]
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(te), len(te))
        if y[te][i].sum() == 0:
            continue
        boot.append(average_precision_score(y[te][i], s[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    perm = np.array([average_precision_score(rng_p.permutation(y[te]), s) for _ in range(5000)])   # random-ranking reference
    top10 = np.argsort(-s)[:int(round(0.1 * len(te)))]
    print(f'k={k:2d}  PR-AUC {average_precision_score(y[te], s):.3f}  95% bootstrap {lo:.3f} to {hi:.3f}  '
          f'ROC-AUC {roc_auc_score(y[te], s):.3f}  fails in top 10% of scores {y[te][top10].sum()} of {len(top10)}  '
          f'| shuffled test labels: mean {perm.mean():.3f}, 95th percentile {np.percentile(perm, 95):.3f}, '
          f'share at or above the probe {(perm >= average_precision_score(y[te], s)).mean():.3f}')
aps = []
for seed in range(20):
    a_, b_ = train_test_split(np.arange(n), test_size=0.3, stratify=y, random_state=seed)
    pp = pd.Series([stats.mannwhitneyu(U.iloc[a_].loc[y[a_] == 1, c_].dropna(), U.iloc[a_].loc[y[a_] == 0, c_].dropna()).pvalue
                    for c_ in U.columns], index=U.columns).sort_values()
    f = pp.index[:10]
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(class_weight='balanced', max_iter=2000))
    model.fit(U.iloc[a_][f], y[a_])
    aps.append(average_precision_score(y[b_], model.predict_proba(U.iloc[b_][f])[:, 1]))
print('shuffled split, k=10, 20 splits: mean PR-AUC', round(np.mean(aps), 3), 'range', round(min(aps), 3), 'to', round(max(aps), 3),
      '| base rate', round(y.mean(), 3))

print('== Figures')
apply()
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

# Figure 10.1
fig, ax = new_fig(1, 2, w=6.9, h=4.2)
ms = np.sort(miss.values)[::-1] * 100
ax[0].plot(np.arange(1, 151), ms[:150], color=BLUE)
ax[0].axhline(50, color=ORANGE, lw=1.5, ls='--'); ax[0].text(40, 54, '50% cut: 28 columns above', color=ORANGE, fontsize=9.5)
ax[0].text(62, 10, 'from column 61 on,\nunder 2% missing', color=GREY, fontsize=9.5)
ax[0].set_xlabel('Sensor columns, most missing first\n(first 150 of 590 shown)'); ax[0].set_ylabel('Missing (% of runs)')
ax[0].set_ylim(0, 100)
ax[1].scatter(lab.ts, rowmiss, s=6, color=BLUE, alpha=0.5, lw=0)
ax[1].set_xlabel('Run date (2008)'); ax[1].set_ylabel('Missing sensors per run')
ax[1].xaxis.set_major_locator(mdates.MonthLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
finish(fig, ax, title='Missing values come in blocks, by sensor and by date',
       subtitle='SECOM, 1,567 runs × 590 sensors: missing share per column (left), per run (right)',
       path=IMG + 'ch10_fig_01.png')

# Figure 10.2
d = pd.DataFrame({'wk': wk, 'y': y, 's59': X.s59})
gw2 = d.groupby('wk').agg(n=('y', 'size'), f=('y', 'sum')); gw2['rate'] = gw2.f / gw2.n * 100
fig, ax = new_fig(1, 2, w=6.9, h=4.2)
ax[0].bar(gw2.index + pd.Timedelta(days=3), gw2.rate, width=5.5, color=BLUE)
ax[0].axhline(y.mean() * 100, color=GREY, ls='--', lw=1.5)
ax[0].text(pd.Timestamp('2008-08-26'), 7.3, 'all runs 6.6%', color=GREY, fontsize=9)
ax[0].set_ylabel('Failed runs (% of week)'); ax[0].set_xlabel('Week (2008)')
med = d.groupby(['wk', 'y']).s59.median().unstack()
ax[1].plot(med.index + pd.Timedelta(days=3), med[0], color=BLUE, marker='o', ms=4, label='pass')
ax[1].plot(med.index + pd.Timedelta(days=3), med[1], color=ORANGE, marker='o', ms=4, label='fail')
ax[1].set_ylabel('Sensor 59, weekly median'); ax[1].set_xlabel('Week (2008)'); ax[1].legend()
for a in ax:
    a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
finish(fig, ax, title='The failure rate and the top sensor drift together',
       subtitle='SECOM: failure rate per week (left); sensor 59 median per week by class (right)',
       path=IMG + 'ch10_fig_02.png')

# Figure 10.3
top = pd.DataFrame({'r_all': R.rbc, 'r_wm': W.rbc}).loc[R.sort_values('p').index[:10]].iloc[::-1]
fig, ax = new_fig(w=6.9, h=4.6)
yy = np.arange(10)
ax.hlines(yy, top.r_wm, top.r_all, color=LIGHT, lw=2)
ax.scatter(top.r_all, yy, color=BLUE, s=40, zorder=3, label='all runs pooled')
ax.scatter(top.r_wm, yy, color=ORANGE, s=40, zorder=3, label='ranked within month')
ax.axvline(0, color=GREY, lw=1)
ax.set_yticks(yy); ax.set_yticklabels(['sensor ' + s[1:] for s in top.index])
ax.set_xlabel('Rank-biserial effect size (fail vs pass)'); ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.55))
finish(fig, ax, title='Every top signal shrinks once time is held fixed',
       subtitle='SECOM, the 10 sensors with the smallest Mann-Whitney p-values', path=IMG + 'ch10_fig_03.png')

print('figures written')

# ---------------------------------------------------------------- 10.3 when did the rate change? (ruptures, PELT)
try:
    import ruptures as rpt
    f_ = y.astype(float)
    pen = 2 * f_.var() * np.log(len(f_))
    k_ = rpt.Pelt(model='l2', min_size=50, jump=1).fit(f_).predict(pen=pen)
    k0 = k_[0]
    print('10.3 change points', k_, '| penalty', round(pen, 3), '| last run before', lab.ts[k0 - 1], '| first after', lab.ts[k0])
    print('     before: %d fails in %d runs (%.3f) | after: %d fails in %d runs (%.3f)' % (
        y[:k0].sum(), k0, y[:k0].mean(), y[k0:].sum(), len(y) - k0, y[k0:].mean()))
    def best_gain(v, m=50):
        c = np.cumsum(v); n = len(v); k = np.arange(m, n - m + 1); tot = c[-1]
        return (c[k - 1] ** 2 / k + (tot - c[k - 1]) ** 2 / (n - k) - tot ** 2 / n).max()
    rng_cp = np.random.default_rng(0)
    null = np.array([best_gain(rng_cp.permutation(f_)) for _ in range(2000)])
    print('     error drop of the best split: observed %.2f | shuffled 95th percentile %.2f | shuffles at or above observed %d of 2000' % (
        best_gain(f_), np.quantile(null, 0.95), (null >= best_gain(f_)).sum()))
except ImportError:
    print('ruptures not installed; skip the change-point check')

# ---------------------------------------------------------------- 10.7 the datasheet as a Croissant file
try:
    import hashlib, json, logging
    import mlcroissant as mlc
    logging.getLogger('absl').setLevel(logging.ERROR)
    lab_c = pd.read_csv(DATA + 'secom_labels.data', sep=' ', header=None, names=['label', 'ts'])
    lab_c['ts'] = pd.to_datetime(lab_c.ts, format='%d/%m/%Y %H:%M:%S').dt.strftime('%Y-%m-%dT%H:%M:%S')
    lab_c.to_csv(DATA + 'secom_runs.csv', index=False)
    raw_c = open(DATA + 'secom_runs.csv', 'rb').read()
    src = lambda c: mlc.Source(file_object='runs', extract=mlc.Extract(column=c))
    md = mlc.Metadata(
        name='SECOM runs, as analyzed',
        description='Pass or fail label and test time for 1,567 wafer runs; sensors in secom.data, same row order.',
        url='https://archive.ics.uci.edu/dataset/179/secom',
        license=['https://creativecommons.org/licenses/by/4.0/'],
        cite_as='McCann and Johnston, SECOM, UCI Machine Learning Repository dataset 179',
        version='1.0.0',
        data_collection="One line's in-house test, 19 July to 17 October 2008; sensor selection not documented",
        data_collection_missing_data='4.5% of sensor cells missing, in blocks that depend on the month (sections 10.2, 10.5)',
        data_preprocessing_protocol='144 columns dropped; near-copies grouped; median fill inside the probe only',
        data_use_cases='Screening sensors for engineering review; a feasibility probe',
        data_limitations='One quarter; failure rate drifts from 22.2% to 2.9% by month; 26 failures in the only test window. '
                         'Not for a production model, causal claims or other lines and periods',
        distribution=[mlc.FileObject(id='runs', name='runs', content_url='secom_runs.csv',
                                     encoding_formats=['text/csv'], sha256=hashlib.sha256(raw_c).hexdigest())],
        record_sets=[mlc.RecordSet(id='run', name='run', description='One wafer run', fields=[
            mlc.Field(id='run/label', name='label', description='-1 pass, 1 fail',
                      data_types=[mlc.DataType.INTEGER], source=src('label')),
            mlc.Field(id='run/ts', name='ts', description='Test time',
                      data_types=[mlc.DataType.DATE], source=src('ts'))])])
    print('10.7 Croissant validation errors', len(md.issues.errors), '| warnings', sorted(md.issues.warnings))
    card = md.to_json()
    json.dump(card, open(DATA + 'secom_card.json', 'w'), indent=1, default=str)
    print('10.7 card keys from the RAI vocabulary', sorted(k for k in card if k.startswith('rai:')))
    ds_c = mlc.Dataset(jsonld=DATA + 'secom_card.json')
    recs = list(ds_c.records('run'))
    print('10.7 records read back', len(recs), '| fails', sum(r['run/label'] == 1 for r in recs),
          '| first', recs[0]['run/ts'], '| last', recs[-1]['run/ts'])
except ImportError:
    print('mlcroissant not installed; skip the Croissant card')
