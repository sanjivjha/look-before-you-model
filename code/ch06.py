"""Chapter 6. Time and telemetry. Companion script for 'Exploratory Data Analysis: Look Before You Model'.

Recomputes every number in Chapter 6 and redraws Figures 6.1 to 6.4.
Data: UCI dataset 235, Individual household electric power consumption (CC BY 4.0).
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os, sys
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

DATA = os.path.join(ROOT, 'data', 'household_power_consumption.txt')
IMG = os.path.join(ROOT, 'images')

# ---------- load (float64, straight from the public file) ----------
df = pd.read_csv(DATA, sep=';', na_values=['?'], low_memory=False)
df['ts'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
df = df.drop(columns=['Date', 'Time']).set_index('ts').astype('float64')
p = df['Global_active_power']          # kW, one reading per minute
print('rows', len(df), 'from', df.index.min(), 'to', df.index.max())

# ---------- 6.1 resample ----------
d_cnt = p.resample('D').count()
d_kwh = p.resample('D').sum() / 60                 # kWh actually metered
d_kwh_mean = p.resample('D').mean() * 24           # kWh if the gaps looked like the rest of the day
comp = d_cnt == 1440
print('\n6.1 days', len(d_cnt), 'complete', comp.sum(), 'partial', ((d_cnt > 0) & (d_cnt < 1440)).sum(),
      'empty', (d_cnt == 0).sum())
print('hourly bins', len(p.resample('h').mean()), 'empty hours', (p.resample('h').count() == 0).sum())
print('complete days: mean kWh %.2f median %.2f min %.2f (%s) max %.2f (%s)' % (
    d_kwh[comp].mean(), d_kwh[comp].median(), d_kwh[comp].min(), d_kwh[comp].idxmin().date(),
    d_kwh[comp].max(), d_kwh[comp].idxmax().date()))
print('2010-01-14: minutes %d, sum/60 %.2f kWh, mean*24 %.2f kWh' % (
    d_cnt['2010-01-14'], d_kwh['2010-01-14'], d_kwh_mean['2010-01-14']))
print('wrong (sum of kW per day, complete days) mean %.1f' % p.resample('D').sum()[comp].mean())
print('total metered energy %.0f kWh' % (p.sum() / 60))

# ---------- 6.2 profiles ----------
h = p.resample('h').mean()
hh = h.to_frame('kw')
hh['hour'] = hh.index.hour
hh['weekend'] = hh.index.dayofweek >= 5
prof = hh.groupby(['weekend', 'hour']).kw.mean().unstack(0)
print('\n6.2 weekday peak hour %d (%.2f kW), weekend peak hour %d (%.2f kW)' % (
    prof[False].idxmax(), prof[False].max(), prof[True].idxmax(), prof[True].max()))
print('weekday 07:00 %.2f kW vs weekend 07:00 %.2f kW; night low weekday %.2f kW at %d:00' % (
    prof[False][7], prof[True][7], prof[False].min(), prof[False].idxmin()))
dc = d_kwh[comp]
print('weekday kWh/day %.2f, weekend %.2f' % (dc[dc.index.dayofweek < 5].mean(), dc[dc.index.dayofweek >= 5].mean()))
print(prof.loc[[3, 7, 14, 19, 21]].round(2))
wd21 = h[(h.index.dayofweek < 5) & (h.index.hour == 21)].dropna()
print('weekday 21:00 hours: %d, from %.2f to %.2f kW' % (len(wd21), wd21.min(), wd21.max()))

# ---------- 6.3 seasonality and trend ----------
m = p.resample('MS').mean() * 24
mt = m.to_frame('kwh'); mt['y'] = mt.index.year; mt['m'] = mt.index.month
print('\n6.3 mean daily kWh by month and year')
print(mt.pivot(index='m', columns='y', values='kwh').round(1))
dd = (p.resample('D').mean() * 24)['2006-12-17':'2010-11-25']
print('missing days in daily series', dd.isna().sum())
ddi = dd.interpolate()
stl = STL(ddi, period=7, robust=True).fit()
var = ddi.var()
print('variance shares: trend %.2f seasonal %.2f residual %.2f' % (
    stl.trend.var() / var, stl.seasonal.var() / var, stl.resid.var() / var))
wk = stl.seasonal.groupby(stl.seasonal.index.dayofweek).mean()
print('weekly component Mon..Sun', wk.round(2).tolist())
print('trend low %.1f on %s' % (stl.trend.min(), stl.trend.idxmin().date()))

# ---------- 6.4 autocorrelation ----------
hs = h['2006-12-17':'2010-11-25']
a = acf(hs.interpolate(), nlags=400, fft=True)
print('\n6.4 ACF hourly lag1 %.3f lag24 %.3f lag168 %.3f; lag12 %.3f' % (a[1], a[24], a[168], a[12]))
rng = np.random.default_rng(0)
test = rng.random(len(hs)) < 0.2
s = hs.values
prev = np.r_[np.nan, s[:-1]]; nxt = np.r_[s[1:], np.nan]
both = test & ~np.r_[False, test[:-1]] & ~np.r_[test[1:], False]
ok = both & ~np.isnan((prev + nxt) / 2) & ~np.isnan(s)
print('random split: %.0f%% of test hours have both neighbors in train; neighbor-average MAE %.3f kW' % (
    100 * both.sum() / test.sum(), np.abs(s[ok] - ((prev + nxt) / 2)[ok]).mean()))
hold = hs['2009-11-26':]
for lag in [1, 24, 168]:
    pred = hs.shift(lag)['2009-11-26':]
    mk = hold.notna() & pred.notna()
    print('time-ordered holdout, lag %d MAE %.3f kW' % (lag, np.abs(hold[mk] - pred[mk]).mean()))
print('predict training mean: MAE %.3f kW' % np.abs(hold - hs[:'2009-11-25'].mean()).mean())

# ---------- 6.5 gaps, flatlines, spikes ----------
na = p.isna()
runs = na.groupby((na != na.shift()).cumsum()).agg(['first', 'size'])
gaps = runs[runs['first']]['size']
print('\n6.5 gaps %d, missing minutes %d, longest %d min, gaps >= 1 day %d holding %.1f%% of missing minutes, gaps of 1 min %d' % (
    len(gaps), gaps.sum(), gaps.max(), (gaps >= 1440).sum(), 100 * gaps[gaps >= 1440].sum() / gaps.sum(), (gaps == 1).sum()))
v = p.values
g = np.cumsum(np.r_[True, v[1:] != v[:-1]])
size = pd.Series(g).map(pd.Series(g).value_counts()).values
stuck = np.where((size >= 300) & ~np.isnan(v))[0]
print('longest flat run in Global_active_power: %d min from %s to %s at %.3f kW' % (
    len(stuck), df.index[stuck[0]], df.index[stuck[-1]], v[stuck[0]]))
print('distinct values per column in that run', df.iloc[stuck].nunique().to_dict())
print('voltage in that run', df.iloc[stuck].Voltage.round(2).value_counts().to_dict(), '| next longest run', int(np.sort(pd.Series(g[~np.isnan(v)]).value_counts().values)[-2]), 'min')
gid = (na != na.shift()).cumsum()
print('longest gap starts', na.index[(gid == gaps.idxmax()).values][0])
# rolling modified z-score: for each minute, the median and the MAD of the 61 minutes centered on it
# (both from the same window, as in the chapter's formula); windows with under 31 readings or MAD = 0 give no score
from numpy.lib.stride_tricks import sliding_window_view
import warnings
v64 = np.round(p.values.astype('float64'), 3)
win = sliding_window_view(np.r_[np.full(30, np.nan), v64, np.full(30, np.nan)], 61)
med = np.full(len(v64), np.nan); mad = np.full(len(v64), np.nan)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')          # all-NaN windows inside the long gaps
    for i in range(0, len(v64), 200000):
        w = win[i:i + 200000]
        enough = (~np.isnan(w)).sum(axis=1) >= 31
        m_ = np.nanmedian(w, axis=1)
        md = np.nanmedian(np.abs(w - m_[:, None]), axis=1)
        med[i:i + 200000] = np.where(enough, m_, np.nan); mad[i:i + 200000] = np.where(enough, md, np.nan)
have = ~np.isnan(v64)
z = 0.6745 * (v64 - med) / np.where(mad == 0, np.nan, mad)
flag = np.abs(z) > 3.5
print('rolling MAD flags: %d minutes (%.1f%%), %.0f%% upward; median flagged %.2f kW vs %.2f kW unflagged; windows with MAD = 0: %.2f%%' % (
    flag.sum(), 100 * flag.sum() / have.sum(), 100 * (v64[flag] > med[flag]).mean(),
    np.median(v64[flag]), np.median(v64[~flag & have]), 100 * (mad == 0).mean()))
print('max reading %.3f kW at %s' % (p.max(), p.idxmax()))

# ---------- 6.6 change and drift ----------
d3 = df['Sub_metering_3'].resample('D').mean() * 24 * 60 / 1000
other = (p * 1000 / 60 - df['Sub_metering_1'] - df['Sub_metering_2'] - df['Sub_metering_3']).resample('D').mean() * 24 * 60 / 1000
dall = p.resample('D').mean() * 24
print('\n6.6 Jan 1 to Nov 25, mean kWh per day: total / sub-meter 3 / not sub-metered')
for y in [2007, 2008, 2009, 2010]:
    sl = slice(f'{y}-01-01', f'{y}-11-25')
    print(y, round(dall[sl].mean(), 2), round(d3[sl].mean(), 2), round(other[sl].mean(), 2))
aug = dall['2008-08']
print('August 2008 days under 8 kWh:', (aug < 8).sum(), '| 12 to 30 August: %.1f to %.1f kWh a day, mean %.2f kW' % (
    aug['2008-08-12':'2008-08-30'].min(), aug['2008-08-12':'2008-08-30'].max(), p['2008-08-12':'2008-08-30'].mean()),
      '| lowest hour of the average day %.2f kW' % h.groupby(h.index.hour).mean().min())
s12 = (df['Sub_metering_1'] + df['Sub_metering_2']).resample('D').mean() * 24 * 60 / 1000
print('sub-meters 1 + 2, kWh/day:', [round(float(s12[f'{y}-01-01':f'{y}-11-25'].mean()), 2) for y in [2007, 2008, 2009, 2010]])
stl_nr = STL(ddi, period=7).fit()
print('STL without robust=True: trend %.2f seasonal %.2f residual %.2f' % (stl_nr.trend.var() / var, stl_nr.seasonal.var() / var, stl_nr.resid.var() / var))

# ---------- 6.7 training years against the latest year ----------
from scipy.stats import ks_2samp


def psi(ref, new, bins=10):
    """Population stability index with bins at the deciles of the reference."""
    ref = np.asarray(ref.dropna()); new = np.asarray(new.dropna())
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    n = np.histogram(new, edges)[0] / len(new)
    r, n = np.clip(r, 1e-6, None), np.clip(n, 1e-6, None)
    return float(np.sum((n - r) * np.log(n / r))), r, n, edges


TRAIN, LATEST = slice('2006-12-17', '2009-11-25'), slice('2009-11-26', '2010-11-25')
YEARS = [slice('2006-12-17', '2007-11-25'), slice('2007-11-26', '2008-11-25'),
         slice('2008-11-26', '2009-11-25'), slice('2009-11-26', '2010-11-25')]
s3_day = df['Sub_metering_3'].resample('D').sum() / 1000          # kWh metered on sub-meter 3
drift_vars = {'hourly power (kW)': h, 'daily energy, complete days (kWh)': d_kwh.where(comp),
              'sub-meter 3 daily, complete days (kWh)': s3_day.where(comp)}
print('\n6.7 training (17 Dec 2006 to 25 Nov 2009) vs latest year (26 Nov 2009 to 25 Nov 2010)')
drift_out = {}
for name, ser in drift_vars.items():
    a_, b_ = ser[TRAIN].dropna(), ser[LATEST].dropna()
    v_, r_, n_, e_ = psi(a_, b_)
    ks = ks_2samp(a_, b_)
    adj = [psi(ser[YEARS[i]], ser[YEARS[i + 1]])[0] for i in range(3)]
    vs_latest = [psi(ser[YEARS[i]], ser[YEARS[3]])[0] for i in range(3)]
    drift_out[name] = (v_, r_, n_, e_)
    print('%s: n %d vs %d, mean %.2f vs %.2f, median %.3f vs %.3f, PSI %.3f, KS D %.3f (p %.1e)' % (
        name, len(a_), len(b_), a_.mean(), b_.mean(), a_.median(), b_.median(), v_, ks.statistic, ks.pvalue))
    print('   PSI year to next year: %s; each year vs latest: %s' % (
        [round(x, 3) for x in adj], [round(x, 3) for x in vs_latest]))
v_h, r_h, n_h, e_h = drift_out['hourly power (kW)']
print('hourly PSI with other bin counts (bins at training quantiles): 5 bins %.3f, 20 bins %.3f' % (
    psi(h[TRAIN], h[LATEST], 5)[0], psi(h[TRAIN], h[LATEST], 20)[0]))
print('hourly deciles of training (kW):', np.round(e_h[1:-1], 3).tolist())
print('latest-year share per training decile:', np.round(n_h, 3).tolist())
p10 = [float(h[sl].quantile(0.1)) for sl in YEARS]
low_share = [float((h[sl].dropna() < e_h[1]).mean()) for sl in YEARS]
print('10th percentile of hourly power by year:', [round(x, 3) for x in p10])
print('share of hours below the training 10th percentile (%.3f kW) by year:' % e_h[1], [round(x, 3) for x in low_share])

# ---------- 6.8 clock time: daylight saving ----------
changes = {'2007-03-25': 'spring', '2007-10-28': 'autumn', '2008-03-30': 'spring', '2008-10-26': 'autumn',
           '2009-03-29': 'spring', '2009-10-25': 'autumn', '2010-03-28': 'spring', '2010-10-31': 'autumn'}
print('\n6.8 rows on each clock-change day', {k: int((df.index.normalize() == k).sum()) for k in changes})
def wd_prof(a, b):
    s = p[a:b]; s = s[s.index.dayofweek < 5]
    pr = s.groupby(s.index.hour * 60 + s.index.minute).mean()
    return pr.rolling(15, center=True, min_periods=1).mean().values
lags = list(range(-120, 121))
for k, kind in changes.items():
    t0 = pd.Timestamp(k)
    bf = wd_prof(t0 - pd.Timedelta(days=14), t0 - pd.Timedelta(minutes=1))
    af = wd_prof(t0 + pd.Timedelta(days=1), t0 + pd.Timedelta(days=15) - pd.Timedelta(minutes=1))
    cc = [np.corrcoef(np.roll(bf, L), af)[0, 1] for L in lags]
    print('  %s %s: weekday profile after vs before best matches at a shift of %+d min (r %.3f)' % (
        k, kind, lags[int(np.argmax(cc))], max(cc)))
same60 = (df == df.shift(-60)).all(axis=1)
hit = same60[same60.index.hour == 2]
cp = hit.groupby(hit.index.date).sum()
print('  minutes at 02:xx equal in all 7 columns to 03:xx:', cp[cp > 1].to_dict(), '| total', int(cp[cp > 1].sum()))
blk = same60.groupby([same60.index.date, same60.index.hour]).sum()
print('  hour blocks with 50+ minutes equal to the next hour, outside the 6 Oct 2008 flat run:',
      {f'{a} {b}h': int(n) for (a, b), n in blk[blk >= 50].items() if str(a) != '2008-10-06'})

# ---------- figures ----------
sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
apply()

# Figure 6.1: date by hour heatmap
grid = h.to_frame('kw')
grid['date'] = grid.index.normalize(); grid['hour'] = grid.index.hour
mat = grid.pivot(index='hour', columns='date', values='kw')
fig, ax = new_fig(h=4.4)
x0 = mdates.date2num(mat.columns[0]); x1 = mdates.date2num(mat.columns[-1]) + 1
cmap = plt.get_cmap('Blues').copy(); cmap.set_bad(ORANGE)
im = ax.imshow(np.ma.masked_invalid(mat.values), aspect='auto', origin='lower', cmap=cmap,
               vmin=0, vmax=3, extent=[x0, x1, 0, 24], interpolation='nearest')
ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_yticks([0, 6, 12, 18, 24]); ax.set_ylabel('Hour of day'); ax.grid(False)
cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label('Mean power (kW)'); cb.outline.set_visible(False)
ax.annotate('August 2008:\nhouse nearly idle', xy=(mdates.date2num(pd.Timestamp('2008-08-15')), 20),
            xytext=(mdates.date2num(pd.Timestamp('2008-12-20')), 21.2), fontsize=9.5, color='#1b1b1b',
            arrowprops=dict(arrowstyle='-', color='#1b1b1b', lw=0.8), va='center',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
ax.text(0.99, -0.13, 'Orange: no data', transform=ax.transAxes, ha='right', fontsize=9.5, color=ORANGE)
finish(fig, ax, title='Evenings and winters carry the load',
       subtitle='Household power, hourly mean, Dec 2006 to Nov 2010 (one column per day)',
       path=f'{IMG}/ch06_fig_01.png')

# Figure 6.2: STL components
fig, axes = new_fig(3, 1, h=5.4, sharex=True)
axes[0].plot(ddi.index, ddi.values, color=LIGHT, lw=0.8, label='Daily energy')
axes[0].plot(stl.trend.index, stl.trend.values, color=BLUE, lw=1.8, label='Trend')
axes[0].set_ylabel('kWh/day'); axes[0].legend(loc='upper right', ncol=2, fontsize=9)
axes[1].plot(stl.seasonal.index, stl.seasonal.values, color=GREEN, lw=0.5)
axes[1].set_ylabel('Weekly\n(kWh)')
axes[2].plot(stl.resid.index, stl.resid.values, color=GREY, lw=0.5)
axes[2].set_ylabel('Residual\n(kWh)')
for a_, txt in zip(axes, ['Trend %.0f%% of variance' % (100 * stl.trend.var() / var),
                         'Weekly %.0f%%' % (100 * stl.seasonal.var() / var),
                         'Residual %.0f%%' % (100 * stl.resid.var() / var)]):
    a_.text(0.01, 0.95, txt, transform=a_.transAxes, va='top', fontsize=9.5, color='#1b1b1b',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
axes[2].xaxis.set_major_locator(mdates.YearLocator()); axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
finish(fig, axes[0], title='The yearly swing is bigger than the week',
       subtitle='Household daily energy, STL with a 7-day period, Dec 2006 to Nov 2010',
       path=f'{IMG}/ch06_fig_02.png')

# Figure 6.3: ACF bars
fig, ax = new_fig(h=4.3)
lags = np.arange(1, 337)
cols = [ORANGE if k in (24, 168, 336) else BLUE for k in lags]
ax.bar(lags, a[1:337], width=1.0, color=cols)
for k in (1, 24, 168):
    ax.annotate('lag %d h: %.2f' % (k, a[k]), xy=(k, a[k]), xytext=(k + 8, a[k] + 0.08), fontsize=9.5,
                arrowprops=dict(arrowstyle='-', color='#1b1b1b', lw=0.6))
ax.set_xticks([0, 24, 48, 72, 96, 120, 144, 168, 192, 216, 240, 264, 288, 312, 336])
ax.set_xticklabels(['0', '', '2 d', '', '4 d', '', '6 d', '7 d', '', '', '10 d', '', '12 d', '', '14 d'])
ax.set_xlim(0, 340); ax.set_ylim(min(0, a[1:337].min() - 0.03), 0.85); ax.axhline(0, color='#8a8a8a', lw=0.8)
ax.set_xlabel('Lag (one bar per hour)'); ax.set_ylabel('Autocorrelation')
finish(fig, ax, title='Each hour remembers the last hour, day and week',
       subtitle='Household hourly mean power, autocorrelation for lags up to 14 days',
       path=f'{IMG}/ch06_fig_03.png')

# Figure 6.4: training deciles against the latest year
fig, axes = new_fig(1, 2, h=4.3, gridspec_kw={'width_ratios': [1.5, 1]})
ax = axes[0]
cols = [ORANGE if i == 0 else BLUE for i in range(10)]
ax.bar(np.arange(1, 11), 100 * n_h, color=cols, width=0.7)
ax.axhline(10, color=GREY, lw=1.2, ls='--')
ax.text(10.45, 15.6, 'dashed line: training,\n10% of hours per decile', ha='right', va='top', fontsize=9, color=GREY)
ax.set_xticks(np.arange(1, 11))
ax.set_xlabel('Training decile of hourly power\n(1 = quietest hours, under %.2f kW)' % e_h[1])
ax.set_ylabel('Latest year, % of hours'); ax.set_ylim(0, 16)
ax.text(1, 100 * n_h[0] + 0.4, '%.1f%%' % (100 * n_h[0]), ha='center', fontsize=9, color=ORANGE)
ax.set_title('PSI %.2f' % v_h, fontsize=10.5, loc='left', color='#1b1b1b')
ax = axes[1]
ax.bar(np.arange(4), p10, color=[BLUE, BLUE, BLUE, ORANGE], width=0.6)
for i, v in enumerate(p10):
    ax.text(i, v + 0.006, '%.2f' % v, ha='center', fontsize=9)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(['Yr 1', 'Yr 2', 'Yr 3', 'Latest'])
ax.set_ylabel('Hourly power (kW)'); ax.set_ylim(0, 0.36)
ax.set_title('10th percentile, by year', fontsize=10.5, loc='left', color='#1b1b1b')
finish(fig, axes[0], title='The quiet hours faded while the daily total held',
       subtitle='Household hourly power, Dec 2006 to Nov 2009 against the year to Nov 2010',
       path=f'{IMG}/ch06_fig_04.png')
print('\nfigures written')
