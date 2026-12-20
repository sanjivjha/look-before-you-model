"""Chapter 4. One variable at a time.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in the chapter and redraws its figures.
Run:  python ch04.py   (data files in ../data/, figures to ../images/; run python get_data.py first)
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
import pandas as pd
from scipy import stats

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT, INK

p = pd.read_csv(DATA + 'penguins.csv')
s = pd.read_csv(DATA + 'Steel_industry_data.csv')
h = pd.read_csv(DATA + 'household_power_consumption.txt', sep=';', na_values='?',
                low_memory=False, usecols=['Date', 'Time', 'Global_active_power'])
h.index = pd.to_datetime(h.Date + ' ' + h.Time, format='%d/%m/%Y %H:%M:%S')
g = h['Global_active_power'].dropna()
dia = pd.read_csv(DATA + 'diabetic_data.csv')
u = s['Usage_kWh']
m = p['body_mass_g'].dropna()

print('== Opening: penguin body mass')
print('rows', len(p), 'with mass', m.count(), 'mean', round(m.mean(), 1), 'median', m.median(), 'sd', round(m.std(), 1))
print(p.groupby('species')['body_mass_g'].agg(['count', 'mean', 'median', 'std']).round(1))
print('birds within 150 g of the mean', int(((m - m.mean()).abs() <= 150).sum()),
      '| within 150 g of 3,700 g', int(((m - 3700).abs() <= 150).sum()))

print('== 4.1 Center')
print('household kW: mean', round(g.mean(), 3), 'median', g.median(), '10% trimmed', round(stats.trim_mean(g, 0.1), 3),
      'share above mean', round((g > g.mean()).mean(), 3))
print('steel kWh: mean', round(u.mean(), 2), 'median', u.median(), 'share <= 5 kWh', round((u <= 5).mean(), 3))

print('== 4.2 Spread')
def spread(x):
    q1, q3 = x.quantile([.25, .75])
    mad = (x - x.median()).abs().median()
    return dict(mean=round(x.mean(), 1), median=x.median(), sd=round(x.std(), 1), iqr=q3 - q1,
                mad=mad, mad_scaled=round(1.4826 * mad, 1))
print('mass', spread(m))
m_bad = m.copy()
m_bad.iloc[m_bad.values.argmax()] = 63000     # 6,300 g typed with an extra zero (injected error)
print('mass with one typo', spread(m_bad))

print('== 4.3 Shape')
for rule in ['sturges', 'fd']:
    e = np.histogram_bin_edges(m, bins=rule)
    print(rule, len(e) - 1, 'bins of', round(e[1] - e[0], 1), 'g')
print('Freedman-Diaconis width 2 x IQR / n^(1/3) =', round(2 * (m.quantile(.75) - m.quantile(.25)) / len(m) ** (1 / 3), 1), 'g')
print('skew all', round(m.skew(), 2), 'by species', p.groupby('species')['body_mass_g'].skew().round(2).to_dict())
print('all masses multiple of 25 g:', (m % 25 == 0).mean(), ' of 50 g:', round((m % 50 == 0).mean(), 3))
print('birds above 4,750 g', p[p.body_mass_g > 4750].species.value_counts().to_dict())
print('household skew', round(g.skew(), 2), 'steel skew', round(u.skew(), 2))

print('== 4.4 Outliers')
q1, q3 = g.quantile([.25, .75]); iqr = q3 - q1
print('household Q1', q1, 'Q3', q3, 'IQR', round(iqr, 3), 'upper fence', round(q3 + 1.5 * iqr, 3),
      'flagged', (g > q3 + 1.5 * iqr).sum(), round(100 * (g > q3 + 1.5 * iqr).mean(), 1), '%')
mad = (g - g.median()).abs().median(); mz = 0.6745 * (g - g.median()) / mad
print('household MAD', mad, 'cut at 3.5 ->', round(g.median() + 3.5 * mad / 0.6745, 3), 'kW, flagged', (mz > 3.5).sum(),
      round(100 * (mz > 3.5).mean(), 1), '%')
print('household max', g.max(), 'top 5', g.nlargest(5).values, '99th pct', g.quantile(.99))
uq1, uq3 = u.quantile([.25, .75]); uiqr = uq3 - uq1
umad = (u - u.median()).abs().median(); umz = 0.6745 * (u - u.median()) / umad
print('steel Q1', uq1, 'Q3', uq3, 'upper fence', round(uq3 + 1.5 * uiqr, 2), 'flagged', (u > uq3 + 1.5 * uiqr).sum())
print('steel MAD', umad, 'MAD cut', round(u.median() + 3.5 * umad / 0.6745, 2), 'flagged', (umz > 3.5).sum(),
      round(100 * (umz > 3.5).mean(), 1), '%', 'max', u.max(), 'zeros', (u == 0).sum())

print('-- 4.4 triage: do the Tukey flags bunch in time?')
flag = g > q3 + 1.5 * iqr
print('flag share by calendar month %', (100 * flag.groupby(g.index.month).mean()).round(1).to_dict())
jo = flag[g.index.month <= 10]
print('Jan to Oct flag share % by year', (100 * jo.groupby(jo.index.year).mean()).round(2).to_dict())

print('== 4.5 Transforms')
lg = np.log10(g)
print('log skew', round(np.log(g).skew(), 2), 'geometric mean', round(np.exp(np.log(g).mean()), 3))
lq1, lq3 = np.log(g).quantile([.25, .75]); liqr = lq3 - lq1
print('fences on log scale (kW):', round(np.exp(lq1 - 1.5 * liqr), 3), round(np.exp(lq3 + 1.5 * liqr), 2),
      'flagged', ((np.log(g) < lq1 - 1.5 * liqr) | (np.log(g) > lq3 + 1.5 * liqr)).sum())
bc, lam = stats.boxcox(g.sample(200000, random_state=0))
print('Box-Cox lambda (200,000-row sample)', round(lam, 3), 'skew after', round(stats.skew(bc), 3))
idle = g[g < 0.6]; active = g[g >= 0.6]
print('minutes below 0.6 kW', round((g < 0.6).mean(), 3))

print('== 4.6 Categorical')
print(p.island.value_counts().to_dict(), p.sex.value_counts(dropna=False).to_dict())
print('missing sex by species', p[p.sex.isna()].species.value_counts().to_dict())
print('no measurements', p.body_mass_g.isna().sum())
print(pd.crosstab(p.species, p.island))
print('distinct islands after strip/lower', p.island.str.strip().str.lower().nunique())
e = s.groupby('Load_Type')['Usage_kWh'].agg(['count', 'sum'])
e['row_share'] = (e['count'] / e['count'].sum()).round(3); e['energy_share'] = (e['sum'] / e['sum'].sum()).round(3)
print(e, 'total kWh', round(e['sum'].sum(), 1))
print(s.Day_of_week.value_counts().to_dict())

print('== 4.7 Many levels: medical_specialty')
ms = dia['medical_specialty']
print('rows', len(ms), "coded '?'", (ms == '?').sum(), round(100 * (ms == '?').mean(), 1), '%')
vc = ms[ms != '?'].value_counts(); cov = vc.cumsum() / vc.sum()
print('known rows', vc.sum(), 'levels', len(vc))
print('coverage at k = 1, 5, 10, 14, 20, 34:', (100 * cov.iloc[[0, 4, 9, 13, 19, 33]]).round(1).tolist(),
      '| k for 90%', int((cov < 0.9).sum() + 1))
print('levels < 30 rows', (vc < 30).sum(), 'holding', vc[vc < 30].sum(), 'rows; single-row levels', (vc == 1).sum())
print('after strip/lower', ms[ms != '?'].str.strip().str.lower().nunique())
surg = sorted(x for x in vc.index if x.lower().startswith('surg'))
print(len(surg), 'labels begin with Surg:', surg, '| Surgeon', vc['Surgeon'], 'SurgicalSpecialty', vc['SurgicalSpecialty'])
fam = vc.groupby(vc.index.str.split('-').str[0]).sum().sort_values(ascending=False); fcov = fam.cumsum() / fam.sum()
print('families', len(fam), '| k for 90%', int((fcov < 0.9).sum() + 1), 'covering', round(100 * fcov.iloc[int((fcov < 0.9).sum())], 1), '%')
print('top 14 hold', vc.iloc[:14].sum(), '| Other:', len(vc) - 14, 'levels,', vc.iloc[14:].sum(), 'rows')

print('== 4.8 Column types: steel')
print('distinct values', s.nunique().to_dict())
print('numeric columns', s.select_dtypes('number').shape[1], 'text columns', s.select_dtypes(exclude='number').shape[1])
for c in ['Leading_Current_Power_Factor', 'Lagging_Current_Power_Factor']:
    print(c, 'share exactly 100', round((s[c] == 100).mean(), 3))
for c in ['Leading_Current_Reactive_Power_kVarh', 'Lagging_Current_Reactive.Power_kVarh']:
    print(c, 'share exactly 0', round((s[c] == 0).mean(), 3))
print('Usage_kWh share of the most common value', round(u.value_counts(normalize=True).iloc[0], 3))
top14 = set(vc.index[:14])
print('in Other (outside the top 14):', {k: int(vc[k]) for k in ['Surgery-Pediatric', 'Dermatology']}, [k in top14 for k in ['Surgery-Pediatric', 'Dermatology']])

print('== 4.9 Report card')
def card(x):
    x0 = x; x = x.dropna(); q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
    return pd.Series(dict(n=len(x0), missing_pct=100 * x0.isna().mean(), unique=x.nunique(), min=x.min(), max=x.max(),
                          mean=x.mean(), median=x.median(), sd=x.std(), iqr=iqr, skew=x.skew(),
                          outside_fences_pct=100 * ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean(),
                          top_value_pct=100 * x.value_counts(normalize=True).iloc[0]))
pd.set_option('display.width', 200)
print(pd.DataFrame({'mass_g': card(p.body_mass_g), 'steel_kWh': card(s.Usage_kWh),
                    'house_kW': card(h.Global_active_power)}).round(3))
print('scaled MAD: mass', round(1.4826 * (m - m.median()).abs().median(), 1), 'steel', round(1.4826 * umad, 2),
      'house', round(1.4826 * mad, 3))

# ---------------- Figures ----------------
apply()

# Figure 4.1: body mass, all birds vs by species
fig, ax = new_fig(1, 2, w=6.9, h=4.2, sharey=True)
bins = np.arange(2500, 6501, 250)
ax[0].hist(m, bins=bins, color=BLUE, edgecolor='white')
ax[0].axvline(m.mean(), color=ORANGE, lw=2, ls='--')
ax[0].text(m.mean() + 60, 44, f'mean\n{m.mean():,.0f} g', color=ORANGE, fontsize=9, va='top')
ax[0].set_title('All 342 birds', fontsize=11, loc='left')
ax[0].set_xlabel('Body mass (g)'); ax[0].set_ylabel('Birds per 250 g bin')
cols = {'Adelie': BLUE, 'Chinstrap': GREY, 'Gentoo': GREEN}
for sp, c in cols.items():
    v = p.loc[p.species == sp, 'body_mass_g'].dropna()
    ax[1].hist(v, bins=bins, histtype='step', lw=2.2, color=c)
for i, (sp, c) in enumerate(cols.items()):      # color key in the empty top right, clear of the outlines
    n_sp = int(p.loc[p.species == sp, 'body_mass_g'].notna().sum())
    ax[1].text(6450, 47 - 4.2 * i, f'{sp} ({n_sp})', color=c, fontsize=9.5, ha='right', va='center', fontweight='bold')
ax[1].set_title('Same birds, one outline per species', fontsize=11, loc='left')
ax[1].set_xlabel('Body mass (g)')
ax[1].set_ylim(0, 50)
for a in ax: a.set_xticks([3000, 4000, 5000, 6000]); a.set_xticklabels(['3,000', '4,000', '5,000', '6,000'])
finish(fig, ax, title='Body mass hides two groups of penguins',
       subtitle='Palmer penguins, body mass of 342 birds, 250 g bins', path=IMG + 'ch04_fig_01.png')

# Figure 4.2: steel kWh with fences
fig, ax = new_fig(h=4.4)
ax.hist(u, bins=np.arange(0, 160, 2), color=BLUE, edgecolor='white', lw=0.3)
ax.set_yscale('log')
mad_cut = u.median() + 3.5 * umad / 0.6745; iqr_cut = uq3 + 1.5 * uiqr
ax.axvline(mad_cut, color=ORANGE, lw=2, ls='--')
ax.axvline(iqr_cut, color=GREY, lw=2, ls='--')
ax.text(mad_cut + 2, 9000, f'MAD cut {mad_cut:.1f} kWh\nflags {int((umz > 3.5).sum()):,} rows (40%)', color=ORANGE, fontsize=9, va='top')
ax.text(iqr_cut - 2, 9000, f'IQR fence {iqr_cut:.1f} kWh\nflags {int((u > iqr_cut).sum())} rows', color=GREY, fontsize=9, va='top', ha='right')
ax.set_xlabel('Energy per 15-minute block (kWh)'); ax.set_ylabel('Blocks per 2 kWh bin (log scale)')
finish(fig, ax, title='A MAD rule fails when the data has two modes',
       subtitle='Steel plant, 35,040 blocks of 15 minutes in 2018', path=IMG + 'ch04_fig_02.png')

# Figure 4.3: outlier triage tree
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = new_fig(h=5.6)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off'); ax.grid(False)
def box(x, y, w, h, t1, t2, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=fc, ec='none'))
    ax.text(x + w / 2, y + h * 0.66, t1, ha='center', va='center', color='white', fontsize=10, fontweight='bold')
    ax.text(x + w / 2, y + h * 0.28, t2, ha='center', va='center', color='white', fontsize=8.8)
def arrow(a, b, lab=None, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=13, color=GREY, lw=1.5, shrinkA=0))
    if lab:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, lab, color=GREY, fontsize=9, ha='center', va='center',
                style='italic')
qx, qw, bh, lxp, lw_ = 2, 38, 13, 56, 42
ys = [86, 64, 42, 20]
box(qx, ys[0], qw, bh, 'Value flagged', 'by a fence or a modified z-score', GREY)
box(qx, ys[1], qw, bh, 'Flags 5% or more of rows?', 'question 1', BLUE)
box(qx, ys[2], qw, bh, 'Physically possible?', 'question 2', BLUE)
box(qx, ys[3], qw, bh, 'Flags bunch in one period,', 'batch or device? (question 3)', BLUE)
box(lxp, ys[1], lw_, bh, 'Shape, not outliers', 'split by state, or log (4.3, 4.5)', GREY)
box(lxp, ys[2], lw_, bh, 'Error', 'fix at source or set missing (4.4)', ORANGE)
box(lxp, ys[3], lw_, bh, 'Process change', 'split by period, ask owner (Ch 6)', ORANGE)
box(lxp, 0.5, lw_, bh, 'Rare true value', 'keep; cap or log if needed (4.5)', GREEN)
cx = qx + qw / 2
for i in range(3):
    arrow((cx, ys[i] - 0.8), (cx, ys[i + 1] + bh + 0.8), None if i == 0 else 'no', 3.5, 0)
for i, lab in zip([1, 2, 3], ['yes', 'no', 'yes']):
    arrow((qx + qw + 0.9, ys[i] + bh / 2), (lxp - 0.9, ys[i] + bh / 2), lab, 0, 2.6)
ax.plot([cx, cx], [ys[3] - 0.8, 0.5 + bh / 2], color=GREY, lw=1.5, solid_capstyle='butt')
arrow((cx, 0.5 + bh / 2), (lxp - 0.9, 0.5 + bh / 2), 'no', 0, 2.6)
finish(fig, ax, title='Three questions decide what a flagged value is',
       subtitle='Outlier triage: each leaf is an action and the section that covers it', path=IMG + 'ch04_fig_03.png')

# Figure 4.4: household power raw vs log
fig, ax = new_fig(1, 2, w=6.9, h=4.2)
ax[0].hist(g, bins=np.arange(0, 11.2, 0.1), color=BLUE, edgecolor='none')
ax[0].axvline(g.median(), color=GREY, lw=1.8, ls='--'); ax[0].axvline(g.mean(), color=ORANGE, lw=1.8, ls='--')
ax[0].text(g.mean() + 0.3, ax[0].get_ylim()[1] * 0.92, f'mean {g.mean():.2f}', color=ORANGE, fontsize=9)
ax[0].text(g.mean() + 0.3, ax[0].get_ylim()[1] * 0.82, f'median {g.median():.2f}', color=GREY, fontsize=9)
ax[0].set_title('Raw scale', fontsize=11, loc='left'); ax[0].set_xlabel('Active power (kW)'); ax[0].set_ylabel('Minutes per bin')
ax[0].yaxis.set_major_formatter(lambda v, _: f'{v/1000:.0f}k')
lb = np.linspace(np.log10(0.07), np.log10(11.2), 80)
ax[1].hist(g, bins=10 ** lb, color=BLUE, edgecolor='none'); ax[1].set_xscale('log')
ax[1].set_xticks([0.1, 0.3, 1, 3, 10]); ax[1].set_xticklabels(['0.1', '0.3', '1', '3', '10'])
ax[1].set_title('Log scale', fontsize=11, loc='left'); ax[1].set_xlabel('Active power (kW, log scale)')
ax[1].yaxis.set_major_formatter(lambda v, _: f'{v/1000:.0f}k')
cnt, _ = np.histogram(g, bins=10 ** lb)
ax[1].set_ylim(0, cnt.max() * 1.18)
ax[1].text(0.3, cnt[(10 ** lb[:-1] > 0.2) & (10 ** lb[:-1] < 0.5)].max() * 1.04, 'idle', color=INK, fontsize=10, ha='center')
ax[1].text(1.45, cnt.max() * 1.04, 'appliances on', color=INK, fontsize=10, ha='center')
finish(fig, ax, title="On a log scale the house's two states separate",
       subtitle='Household meter, 2,049,280 one-minute readings, 2006 to 2010', path=IMG + 'ch04_fig_04.png')
print('figures written')

print('4.6 calendar', pd.Timestamp('2018-01-01').day_name(), 5088 / 96, 4992 / 96)
