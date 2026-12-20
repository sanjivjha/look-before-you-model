"""Chapter 5. Relationships, and the traps in them.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in the chapter and redraws its figures.
Run:  python ch05.py   (data files in ../data/, figures to ../images/; run python get_data.py first)
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.feature_selection import mutual_info_regression

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT, INK

p = pd.read_csv(DATA + 'penguins.csv')
s = pd.read_csv(DATA + 'Steel_industry_data.csv')
d = p.dropna(subset=['bill_length_mm', 'bill_depth_mm'])
y = s['Usage_kWh']

print('== 5.2 Three correlations')
for meth in ['pearson', 'spearman', 'kendall']:
    print(meth, 'penguin bill length vs depth', round(d.bill_length_mm.corr(d.bill_depth_mm, method=meth), 3),
          '| steel kWh vs lagging kVarh', round(y.corr(s['Lagging_Current_Reactive.Power_kVarh'], method=meth), 3))
print('pearson p-value, penguins', stats.pearsonr(d.bill_length_mm, d.bill_depth_mm)[1])
print('steel kWh vs CO2', round(y.corr(s['CO2(tCO2)']), 3), 'spearman', round(y.corr(s['CO2(tCO2)'], method='spearman'), 3))
print('CO2 distinct values', s['CO2(tCO2)'].nunique(), 'share zero', round((s['CO2(tCO2)'] == 0).mean(), 3))
idle = y <= 5
co2 = s.groupby('CO2(tCO2)').Usage_kWh.agg(['min', 'max', 'count'])
print('kWh range per CO2 value'); print(co2)
print('CO2 = 0 blocks above 10.9 kWh:', int(((s['CO2(tCO2)'] == 0) & (y > 10.9)).sum()))
print('spearman within idle blocks', round(y[y <= 5].corr(s.loc[y <= 5, 'Lagging_Current_Reactive.Power_kVarh'], method='spearman'), 3))
print('steel blocks <= 5 kWh', round(idle.mean(), 3),
      'pearson among running blocks', round(y[~idle].corr(s.loc[~idle, 'Lagging_Current_Reactive.Power_kVarh']), 3))

print('== 5.3 Simpson')
print('all birds mean length', round(d.bill_length_mm.mean(), 1), 'mean depth', round(d.bill_depth_mm.mean(), 1))
print('pooled slope (mm depth per mm length)', round(np.polyfit(d.bill_length_mm, d.bill_depth_mm, 1)[0], 3))
for sp, gg in d.groupby('species'):
    print(sp, len(gg), 'r', round(gg.bill_length_mm.corr(gg.bill_depth_mm), 3),
          'slope', round(np.polyfit(gg.bill_length_mm, gg.bill_depth_mm, 1)[0], 3),
          'mean length', round(gg.bill_length_mm.mean(), 1), 'mean depth', round(gg.bill_depth_mm.mean(), 1))
m1 = smf.ols('bill_depth_mm ~ bill_length_mm', d).fit()
m2 = smf.ols('bill_depth_mm ~ bill_length_mm + C(species)', d).fit()
print('OLS pooled slope', round(m1.params['bill_length_mm'], 3), 'R2', round(m1.rsquared, 3))
print('OLS with species slope', round(m2.params['bill_length_mm'], 3), 'CI', m2.conf_int().loc['bill_length_mm'].round(3).values,
      'R2', round(m2.rsquared, 3))

print('== 5.4 Numeric vs categorical')
f = p.dropna(subset=['sex', 'flipper_length_mm'])
print(f.groupby(['species', 'sex']).flipper_length_mm.agg(['count', 'mean', 'std']).round(2))
def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp, sp
rng = np.random.default_rng(42)
for sp, gg in f.groupby('species'):
    a = gg[gg.sex == 'MALE'].flipper_length_mm.values; b = gg[gg.sex == 'FEMALE'].flipper_length_mm.values
    dd, sd = cohen_d(a, b)
    boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10000)]
    print(sp, 'diff', round(a.mean() - b.mean(), 2), 'pooled sd', round(sd, 2), 'd', round(dd, 2),
          '95% bootstrap CI', np.percentile(boots, [2.5, 97.5]).round(1))
a = f[f.sex == 'MALE'].flipper_length_mm.values; b = f[f.sex == 'FEMALE'].flipper_length_mm.values
dd, sd = cohen_d(a, b)
print('species mean flipper', f.groupby('species').flipper_length_mm.mean().round(1).to_dict())
print('all species pooled: diff', round(a.mean() - b.mean(), 2), 'sd', round(sd, 2), 'd', round(dd, 2))

print('== 5.5 Categorical vs categorical')
ct = pd.crosstab(p.species, p.island)
chi2, pv, dof, exp = stats.chi2_contingency(ct)
V = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(ct); print('expected', np.round(exp, 1).tolist())
print('chi2', round(chi2, 1), 'dof', dof, 'p', pv, 'Cramer V', round(V, 3))
print(pd.crosstab(p.island, p.species, normalize='index').round(3))
ct2 = pd.crosstab(p.species, p.sex); c2 = stats.chi2_contingency(ct2)
print(ct2); print('species x sex chi2', round(c2[0], 3), 'p', round(c2[1], 3), 'V', round(np.sqrt(c2[0] / ct2.values.sum()), 3))
ad = p[p.species == 'Adelie']
print('Adelie mass by island', ad.groupby('island').body_mass_g.mean().round(0).to_dict())

print('== 5.6 Nonlinear dependence')
hr = s.NSM // 3600
print('pearson kWh vs NSM', round(y.corr(s.NSM), 3), 'r2', round(y.corr(s.NSM) ** 2, 3), 'spearman', round(y.corr(s.NSM, method='spearman'), 3))
eta2 = s.groupby(hr).Usage_kWh.apply(lambda v: len(v) * (v.mean() - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print('eta squared (hour of day)', round(eta2, 3))
print('MI NSM (nats)', mutual_info_regression(s[['NSM']], y, random_state=0).round(3))
print('MI shuffled NSM', mutual_info_regression(rng.permutation(s.NSM.values).reshape(-1, 1), y, random_state=0).round(3))
cols = ['Lagging_Current_Reactive.Power_kVarh', 'CO2(tCO2)', 'Lagging_Current_Power_Factor']
print('MI others', dict(zip(cols, mutual_info_regression(s[cols], y, random_state=0).round(3))))
print('pearson kWh vs lagging power factor', round(y.corr(s['Lagging_Current_Power_Factor']), 3))
print('eta squared (15-minute slot)', round(s.groupby('NSM').Usage_kWh.transform('mean').var(ddof=0) / y.var(ddof=0), 3))
prof = s.groupby(hr).Usage_kWh.mean().round(1)
slot = s.groupby('NSM').Usage_kWh.mean()
night = slot[(slot.index >= 2 * 3600) & (slot.index < 8 * 3600)]
midday = slot[(slot.index >= 11 * 3600) & (slot.index <= 14 * 3600)]
print('night slots', round(night.min(), 1), 'to', round(night.max(), 1), 'kWh; midday low', round(midday.min(), 1), 'kWh at hour', midday.idxmin() / 3600)
print('hourly mean kWh', prof.to_dict())

print('== 5.4 Watch out: steel weekday vs weekend')
wd = s[s.WeekStatus == 'Weekday'].Usage_kWh; we = s[s.WeekStatus == 'Weekend'].Usage_kWh
print('weekday mean', round(wd.mean(), 2), 'weekend mean', round(we.mean(), 2), 'd', round(cohen_d(wd, we)[0], 2))

print('== 5.7 A correlation is not a decision')
run = y > 5; day = (hr >= 8) & (hr < 17); night = hr < 6
def eta(v, grp):
    return v.groupby(grp).transform('mean').var(ddof=0) / v.var(ddof=0)
print('share running: 00-06', round(run[night].mean(), 3), '| 08-17', round(run[day].mean(), 3))
print('mean kWh of running blocks: 00-06', round(y[run & night].mean(), 1), 'n', int((run & night).sum()),
      '| 08-17', round(y[run & day].mean(), 1), 'n', int((run & day).sum()))
print('eta2: hour', round(eta(y, hr), 3), '| running state', round(eta(y, run), 3),
      '| state and hour', round(eta(y, run.astype(str) + '_' + hr.astype(str)), 3),
      '| hour within running blocks', round(eta(y[run], hr[run]), 3))

# ---------------- Figures ----------------
apply()
cmap = {'Adelie': BLUE, 'Chinstrap': GREY, 'Gentoo': GREEN}

# Figure 5.1: Simpson's paradox
fig, ax = new_fig(h=4.8)
for sp, c in cmap.items():
    gg = d[d.species == sp]
    ax.scatter(gg.bill_length_mm, gg.bill_depth_mm, s=14, color=c, alpha=0.75, lw=0)
    b1, b0 = np.polyfit(gg.bill_length_mm, gg.bill_depth_mm, 1)
    xs = np.linspace(gg.bill_length_mm.min(), gg.bill_length_mm.max(), 10)
    ax.plot(xs, b0 + b1 * xs, color=c, lw=2.4)
    r = gg.bill_length_mm.corr(gg.bill_depth_mm)
b1, b0 = np.polyfit(d.bill_length_mm, d.bill_depth_mm, 1)
xs = np.linspace(d.bill_length_mm.min(), d.bill_length_mm.max(), 10)
ax.plot(xs, b0 + b1 * xs, color=ORANGE, lw=2.4, ls='--')
ax.text(33.5, 21.9, 'Adelie, r = +0.39', color=BLUE, fontsize=9.5, fontweight='bold')
ax.text(52.5, 21.0, 'Chinstrap, r = +0.65', color=GREY, fontsize=9.5, fontweight='bold')
ax.text(50.5, 13.1, 'Gentoo, r = +0.64', color=GREEN, fontsize=9.5, fontweight='bold')
ax.text(31.6, 14.2, 'dashed: all birds, r = −0.24', color=ORANGE, fontsize=9.5, fontweight='bold')
ax.set_xlim(31, 61); ax.set_ylim(12.5, 22.5)
ax.set_xlabel('Bill length (mm)'); ax.set_ylabel('Bill depth (mm)')
finish(fig, ax, title='Pooled, the trend runs downhill; by species, uphill',
       subtitle='Palmer penguins, 342 birds, least-squares line per species and for all', path=IMG + 'ch05_fig_01.png')

# Figure 5.2: flipper length by sex within species
fig, ax = new_fig(h=4.6)
pos = 0; ticks = []; labels = []
for sp in ['Adelie', 'Chinstrap', 'Gentoo']:
    for sx, c in [('FEMALE', GREY), ('MALE', BLUE)]:
        v = f[(f.species == sp) & (f.sex == sx)].flipper_length_mm.values
        jitter = rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(pos + jitter, v, s=10, color=c, alpha=0.55, lw=0)
        ax.plot([pos - 0.28, pos + 0.28], [v.mean()] * 2, color=INK, lw=2.4)
        ticks.append(pos); labels.append('F' if sx == 'FEMALE' else 'M')
        pos += 1
    pos += 0.6
for i, sp in enumerate(['Adelie', 'Chinstrap', 'Gentoo']):
    gg = f[f.species == sp]
    a = gg[gg.sex == 'MALE'].flipper_length_mm; b = gg[gg.sex == 'FEMALE'].flipper_length_mm
    x0 = i * 2.6 + 0.5
    ax.text(x0, 235, f'{sp}\n+{a.mean() - b.mean():.1f} mm, d = {cohen_d(a, b)[0]:.2f}', ha='center', fontsize=9.5, color=INK)
ax.set_xticks(ticks); ax.set_xticklabels(labels)
ax.set_ylim(170, 243); ax.set_ylabel('Flipper length (mm)'); ax.set_xlabel('Sex within species (F female, M male; bar = mean)')
ax.grid(axis='x', visible=False)
finish(fig, ax, title='Males have longer flippers in every species',
       subtitle='Palmer penguins, 333 birds with sex recorded', path=IMG + 'ch05_fig_02.png')

# Figure 5.3: steel kWh by time of day
fig, ax = new_fig(h=4.4)
hours = s.NSM / 3600
prof15 = s.groupby('NSM').Usage_kWh.mean()
ax.plot(prof15.index / 3600, prof15.values, color=BLUE, lw=2.4)
bb1, bb0 = np.polyfit(hours, y, 1)
xs = np.array([0, 24])
ax.plot(xs, bb0 + bb1 * xs, color=ORANGE, lw=2, ls='--')
ax.text(0.3, 24, f'dashed: straight-line fit\nr² = {y.corr(s.NSM) ** 2:.3f}', color=ORANGE, fontsize=9.5)
ax.text(13.5, 15, 'midday dip', color=INK, fontsize=9.5)
ax.text(9.0, 63, f'hour of day explains {eta2:.0%} of the variance', color=BLUE, fontsize=9.5)
ax.set_xticks(range(0, 25, 3)); ax.set_xlim(0, 24); ax.set_ylim(0, 70)
ax.set_xlabel('Time of day (hours from midnight)'); ax.set_ylabel('Mean energy per 15 minutes (kWh)')
finish(fig, ax, title='Time of day matters, but not in a straight line',
       subtitle='Steel plant 2018, mean kWh for each 15-minute slot of the day', path=IMG + 'ch05_fig_03.png')

# Figure 5.4: causal diagrams
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = new_fig(1, 2, w=6.9, h=4.0)
def box(a, x, y, w, h, t1, t2, fc, dashed=False):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=fc,
                               ec=INK if dashed else 'none', ls='--' if dashed else '-', lw=1.2))
    col = INK if fc == 'white' else 'white'
    a.text(x + w / 2, y + h * 0.64, t1, ha='center', va='center', color=col, fontsize=9.5, fontweight='bold')
    a.text(x + w / 2, y + h * 0.28, t2, ha='center', va='center', color=col, fontsize=8.3)
def arr(a, p, q, col=GREY, ls='-', lab=None, lx=0, ly=0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=13, color=col, lw=1.6, ls=ls))
    if lab:
        a.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, lab, color=col, fontsize=9, ha='center',
               va='center', fontweight='bold')
for a in ax:
    a.set_xlim(0, 100); a.set_ylim(0, 100); a.axis('off'); a.grid(False)
W, H = 40, 17
# left: observational
a = ax[0]
a.set_title('What the file shows', fontsize=11, loc='left')
box(a, 30, 72, W, H, 'Production plan', 'not in the file', 'white', dashed=True)
box(a, 2, 12, W, H, 'Hour of day', 'NSM', BLUE)
box(a, 58, 12, W, H, 'Energy per block', 'Usage_kWh', BLUE)
arr(a, (40, 71), (22, 30.5)); arr(a, (60, 71), (78, 30.5))
arr(a, (43, 20.5), (56.5, 20.5), ORANGE, '--', '?', 0, 5)
a.text(50, 52, 'confounder', ha='center', fontsize=9, color=GREY, style='italic')
# right: experiment
a = ax[1]
a.set_title('What an experiment does', fontsize=11, loc='left')
box(a, 2, 72, W, H, 'Random choice', 'of weeks or shifts', GREEN)
box(a, 58, 72, W, H, 'Production plan', 'still affects energy', 'white', dashed=True)
box(a, 2, 12, W, H, 'Hour of day', 'set by the test', BLUE)
box(a, 58, 12, W, H, 'Energy per job', 'kWh per tonne', BLUE)
arr(a, (22, 71), (22, 30.5)); arr(a, (78, 71), (78, 30.5))
arr(a, (43, 20.5), (56.5, 20.5), ORANGE, '-', 'effect', 0, 5)
finish(fig, ax, title='The night pattern is not yet an effect of the night',
       subtitle='Steel plant: what the data can show, and what a test would add', path=IMG + 'ch05_fig_04.png')
print('figures written')
