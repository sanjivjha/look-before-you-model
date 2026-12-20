"""Chapter 2. Provenance and the audit.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in Chapter 2
and redraws Figures 2.1 to 2.3. Data: UCI dataset 235, household_power_consumption.txt;
OpenFlights airports, routes and airlines (of_*.dat) for the join check in section 2.8."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
import pandas as pd
# Memory sizes in 2.4 and 2.10 assume Python-backed strings (the pandas 3 default without pyarrow).
pd.set_option('mode.string_storage', 'python')
import pandera.pandas as pa

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PATH = os.path.join(ROOT, 'data', 'household_power_consumption.txt')
IMG = os.path.join(ROOT, 'images', '')
MEAS = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity',
        'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']

# ---------------------------------------------------------------- 2.4 types, raw read
raw = pd.read_csv(PATH, sep=';', low_memory=False)
print('raw shape', raw.shape)
print('raw dtypes'); print(raw.dtypes.astype(str).to_string())
print(f'raw memory {raw.memory_usage(deep=True).sum()/1e6:,.0f} MB')
print("'?' per column:", {c: int((raw[c].astype(str) == '?').sum()) for c in MEAS})
print('NaN per column:', raw[MEAS].isna().sum().to_dict())
gap_coerce = pd.to_numeric(raw['Global_active_power'], errors='coerce')
print('to_numeric(errors=coerce) on Global_active_power: new NaN =', int(gap_coerce.isna().sum()))
del raw

df = pd.read_csv(PATH, sep=';', na_values='?', low_memory=False)
print('typed dtypes'); print(df.dtypes.astype(str).to_string())
print(f'typed memory {df.memory_usage(deep=True).sum()/1e6:,.0f} MB')

# ---------------------------------------------------------------- 2.3 grain and keys
df['ts'] = pd.to_datetime(df.Date + ' ' + df.Time, format='%d/%m/%Y %H:%M:%S')
df = df.drop(columns=['Date', 'Time'])
print(f'typed memory with one timestamp column {df.memory_usage(deep=True).sum()/1e6:,.0f} MB')
print('first', df.ts.min(), 'last', df.ts.max())
print('timestamps unique?', df.ts.is_unique, '| sorted?', df.ts.is_monotonic_increasing)
expected = int((df.ts.max() - df.ts.min()) / pd.Timedelta(minutes=1)) + 1
print('expected minutes', expected, '| rows', len(df), '| difference', expected - len(df))
print('steps between rows:', df.ts.diff().value_counts().to_dict())
print('calendar days', df.ts.dt.normalize().nunique())

# ---------------------------------------------------------------- 2.5 missing values
miss = df.Global_active_power.isna()
print('missing rows', int(miss.sum()), f'share {miss.mean():.4%}')
print('rows with some but not all measures missing', int((df[MEAS].isna().any(axis=1) & ~df[MEAS].isna().all(axis=1)).sum()))
run_id = (miss != miss.shift()).cumsum()
runs = df[miss].groupby(run_id[miss]).agg(start=('ts', 'first'), end=('ts', 'last'), minutes=('ts', 'size'))
runs = runs.sort_values('minutes', ascending=False).reset_index(drop=True)
print('number of gaps', len(runs), '| one-minute gaps', int((runs.minutes == 1).sum()),
      '| gaps of 1 hour or more', int((runs.minutes >= 60).sum()), '| gaps of 1 day or more', int((runs.minutes >= 1440).sum()))
print(f'share of missing minutes in the 5 longest gaps {runs.minutes.head(5).sum()/miss.sum():.3f}')
print(f'share in gaps of a day or more {runs.minutes[runs.minutes >= 1440].sum()/miss.sum():.3f}')
print(runs.head(8).to_string())
for lo, hi in [(1, 1), (2, 59), (60, 1439), (1440, 10**9)]:
    sel = runs.minutes[(runs.minutes >= lo) & (runs.minutes <= hi)]
    print(f'gaps of {lo} to {hi} minutes: {len(sel)} gaps, {sel.sum()} minutes')
print('expected gaps if minutes dropped independently', round(len(df) * miss.mean() * (1 - miss.mean())))
print('missing share by year', df.groupby(df.ts.dt.year).Global_active_power.apply(lambda s: round(s.isna().mean(), 4)).to_dict())
hourly = df.groupby(df.ts.dt.hour).Global_active_power.apply(lambda s: s.isna().mean())
print(f'missing share by hour of day: min {hourly.min():.4f}, max {hourly.max():.4f}')
per_day = df.groupby(df.ts.dt.date).Global_active_power.apply(lambda s: s.isna().sum())
print('days with any gap', int((per_day > 0).sum()), '| days fully missing', int((per_day == 1440).sum()))

# ---------------------------------------------------------------- 2.6 physical checks
d = df.dropna().copy()
print('complete rows', len(d))
P, Q, V, I = d.Global_active_power, d.Global_reactive_power, d.Voltage, d.Global_intensity
d['other_Wh'] = P * 1000 / 60 - d.Sub_metering_1 - d.Sub_metering_2 - d.Sub_metering_3
o = d.other_Wh
print('unmetered Wh per minute:', o.describe().round(3).to_dict())
print('negative minutes', int((o < 0).sum()), f'share {(o < 0).mean():.4%}', '| below -1.5 Wh', int((o < -1.5).sum()), '| min', round(o.min(), 2))
neg_month = d.loc[o < 0, 'ts'].dt.to_period('M').value_counts()
print('month with most negatives', neg_month.idxmax(), int(neg_month.max()))
aug08 = d.ts.dt.to_period('M') == '2008-08'
print(f'Aug 2008 mean power {P[aug08].mean():.3f} kW vs all months {P.mean():.3f} kW')
print(f'median P in negative minutes {P[o < 0].median():.3f} kW')
total_Wh = (P * 1000 / 60).sum()
print('energy shares: kitchen', round(d.Sub_metering_1.sum() / total_Wh, 3), 'laundry', round(d.Sub_metering_2.sum() / total_Wh, 3),
      'water heater + AC', round(d.Sub_metering_3.sum() / total_Wh, 3), 'unmetered', round(o.sum() / total_Wh, 3))

S_vi = V * I / 1000
S_pq = np.sqrt(P ** 2 + Q ** 2)
ratio = S_vi / S_pq
print(f'corr(V*I, sqrt(P2+Q2)) {np.corrcoef(S_vi, S_pq)[0, 1]:.4f}; median ratio {ratio.median():.3f}; within 5%: {((ratio - 1).abs() < 0.05).mean():.3f}')
for lo, hi in [(0, 0.5), (1, 12)]:
    s = (P >= lo) & (P < hi)
    print(f'P in [{lo},{hi}) kW: n={s.sum():,}, within 5% {((ratio[s] - 1).abs() < 0.05).mean():.3f}, '
          f'5th-95th pct {ratio[s].quantile(0.05):.3f}-{ratio[s].quantile(0.95):.3f}')
over = P * 1000 > V * I * 1.05
print(f'P above V*I by >5%: {over.sum():,} minutes ({over.mean():.4f}); with P >= 1 kW: {int(over[P >= 1].sum())}')
print('one 0.2 A step at 241 V =', round(0.2 * 241, 1), 'W')
print('intensity values step:', np.sort(I.unique())[:4])

# ---------------------------------------------------------------- 2.6 outside standard: 230 V +/- 10% (IEC 60038, EN 50160)
s_idx = df.set_index('ts')
v10 = s_idx.Voltage.resample('10min').mean().dropna()
inb = v10.between(207, 253)
wk = inb.groupby(pd.Grouper(freq='W')).agg(['mean', 'size'])
wk = wk[wk['size'] >= 0.9 * 1008]                              # weeks with at least 90% of their 10-minute values
print(f'10-minute voltage means: {len(v10):,}; min {v10.min():.2f}, median {v10.median():.2f}, max {v10.max():.2f} V; '
      f'outside 207-253 V: {int((~inb).sum())}')
print(f'weeks with >= 90% of values: {len(wk)}; weeks under 95% in band: {int((wk["mean"] < 0.95).sum())}; '
      f'lowest weekly share {wk["mean"].min():.4f}')
print(f'median minute voltage {V.median():.2f} V = {(V.median() / 230 - 1) * 100:.1f}% above 230 V; '
      f'minutes above 240 V {(V > 240).mean():.3f}')

# ---------------------------------------------------------------- 2.2 privacy screen
P_all = s_idx.Global_active_power
cnt = P_all.resample('D').count()
day_kwh = (P_all.resample('D').sum() / 60)[cnt == 1440]
print(f'complete days {len(day_kwh)}, median day {day_kwh.median():.2f} kWh')
low = day_kwh.nsmallest(19)
print('19 lowest complete days: from', low.index.min().date(), 'to', low.index.max().date(),
      f'| range {low.min():.2f} to {low.max():.2f} kWh | consecutive?',
      (low.sort_index().index.to_series().diff().dropna() == pd.Timedelta('1D')).all(),
      f'| 20th lowest {day_kwh.nsmallest(20).iloc[-1]:.2f}')
kit = (d.Sub_metering_1 > 0).groupby(d.ts.dt.hour).mean()
print(f'kitchen sub-meter in use: {kit.min():.3f} at {kit.idxmin()}:00, {kit.max():.3f} at {kit.idxmax()}:00')
print('timeliness: last reading', df.ts.max().date(), '| UCI donation 2012-08-29')

# ---------------------------------------------------------------- 2.7 duplicates and ranges
print('duplicate timestamps', int(df.ts.duplicated().sum()))
print('rows whose 7 measures repeat an earlier row', int(d.duplicated(subset=MEAS).sum()))
same = (df[MEAS] == df[MEAS].shift(1)).all(axis=1)           # all 7 measures equal to the minute just before
print('rows identical to the minute before', int(same.sum()))
run_len = same.groupby((~same).cumsum()).sum()
k = run_len.idxmax()
print('longest run of identical rows:', int(run_len.max()) + 1, 'minutes, from', df.ts[(~same).cumsum() == k].min())
blk = df.ts[(~same).cumsum() == k]
print('  copies in that run', int(run_len.max()), '| all seven still from', blk.min(), 'to', blk.max())
Pa = df.Global_active_power
pr = Pa.groupby(Pa.ne(Pa.shift()).cumsum())
pl = pr.size(); pk = pl.idxmax(); pts = df.ts[Pa.ne(Pa.shift()).cumsum() == pk]
print('  active power alone: run of', int(pl.max()), 'minutes,', pts.min(), 'to', pts.max(), '(section 6.5 counts this)')
print(f'reactive power exactly 0: {(Q == 0).sum():,} minutes ({(Q == 0).mean():.3f}); median P there {P[Q == 0].median():.3f} kW vs {P[Q > 0].median():.3f} kW')
limits = {'Global_active_power': (0, 12), 'Global_reactive_power': (0, 2), 'Voltage': (207, 253),
          'Global_intensity': (0, 60), 'Sub_metering_1': (0, 100), 'Sub_metering_2': (0, 100), 'Sub_metering_3': (0, 40)}
rows = []
for c, (lo, hi) in limits.items():
    rows.append((c, d[c].min(), d[c].median(), d[c].max(), f'{lo} to {hi}', int(((d[c] < lo) | (d[c] > hi)).sum())))
print(pd.DataFrame(rows, columns=['column', 'min', 'median', 'max', 'plausible', 'outside']).to_string(index=False))
print('voltage 0.1/99.9 pct', V.quantile([0.001, 0.999]).round(2).to_dict(), '| above 253 V', int((V > 253).sum()))
print('fractional sub-metering values', {c: int((d[c] % 1 != 0).sum()) for c in MEAS[4:]})

# ---------------------------------------------------------------- 2.9 pandera schema
schema = pa.DataFrameSchema({
    'ts': pa.Column('datetime64[ns]', unique=True),
    'Global_active_power': pa.Column(float, pa.Check.in_range(0, 12), nullable=True),
    'Voltage': pa.Column(float, pa.Check.in_range(207, 253), nullable=True),
    'Global_intensity': pa.Column(float, pa.Check.in_range(0, 60), nullable=True),
    'Sub_metering_3': pa.Column(float, pa.Check.in_range(0, 40), nullable=True),
})
try:
    schema.validate(df, lazy=True)
    print('schema passed')
except pa.errors.SchemaErrors as e:
    print('schema failures:'); print(e.failure_cases.groupby(['column', 'check']).size().to_string())

# ---------------------------------------------------------------- 2.1 provenance and 2.8 keys across tables: OpenFlights
OF = os.path.join(ROOT, 'data', '')
ca = ['ID', 'Name', 'City', 'Country', 'IATA', 'ICAO', 'Latitude', 'Longitude', 'Altitude', 'Timezone', 'DST', 'Tz',
      'Type', 'Source']
cr = ['Airline', 'AirlineID', 'Src', 'SrcID', 'Dst', 'DstID', 'Codeshare', 'Stops', 'Equipment']
cl = ['AirlineID', 'Name', 'Alias', 'IATA', 'ICAO', 'Callsign', 'Country', 'Active']
air = pd.read_csv(OF + 'of_airports.dat', header=None, names=ca, na_values='\\N', keep_default_na=False)
rts = pd.read_csv(OF + 'of_routes.dat', header=None, names=cr, na_values='\\N', keep_default_na=False)
lin = pd.read_csv(OF + 'of_airlines.dat', header=None, names=cl, na_values='\\N', keep_default_na=False)
print('OpenFlights shapes: airports', air.shape, 'routes', rts.shape, 'airlines', lin.shape)
print('airport ID unique', air.ID.is_unique, '| airport IATA missing', int(air.IATA.isna().sum()),
      '| duplicated IATA codes', int(air.IATA.dropna().duplicated().sum()))
print('route SrcID missing (\\N)', int(rts.SrcID.isna().sum()), '| DstID missing', int(rts.DstID.isna().sum()))
src_bad = ~rts.SrcID.isin(air.ID); dst_bad = ~rts.DstID.isin(air.ID)
print('SrcID unmatched', int(src_bad.sum()), '(of which ID present but not in airports', int((src_bad & rts.SrcID.notna()).sum()), ')',
      '| DstID unmatched', int(dst_bad.sum()), '| either end unmatched', int((src_bad | dst_bad).sum()))
j1 = rts.merge(air[['ID', 'Country']], left_on='SrcID', right_on='ID', how='inner', validate='many_to_one')
j2 = j1.merge(air[['ID', 'Country']], left_on='DstID', right_on='ID', how='inner', suffixes=('_src', '_dst'))
print('rows: routes', len(rts), '| inner join on source ID', len(j1), '| both ends', len(j2),
      f'| lost {len(rts) - len(j2)} = {(len(rts) - len(j2)) / len(rts):.4f}')
code_map = air.set_index('ID').IATA
x = rts.dropna(subset=['SrcID']).assign(code_by_id=lambda t: t.SrcID.map(code_map))
print('routes whose source code disagrees with the code of their source ID',
      int((x.code_by_id.notna() & (x.code_by_id != x.Src)).sum()))
coded = lin[lin.IATA.notna() & (lin.IATA != '') & (lin.IATA != '-')]
print('airlines', len(lin), '| ID unique', lin.AirlineID.is_unique, '| IATA code \\N', int(lin.IATA.isna().sum()),
      '| IATA code empty string', int((lin.IATA == '').sum()),
      '| with a code', len(coded), '| distinct codes', coded.IATA.nunique(),
      '| codes shared by 2 or more airlines', int((coded.IATA.value_counts() > 1).sum()))
by_code = rts.merge(coded[['IATA', 'Name']], left_on='Airline', right_on='IATA', how='left')
by_id = rts.merge(lin[['AirlineID', 'Name']], on='AirlineID', how='left', validate='many_to_one')
print(f'routes joined to airlines: on airline code {len(by_code):,} rows (+{len(by_code) - len(rts):,}, '
      f'{(len(by_code) - len(rts)) / len(rts):.3f}); on AirlineID {len(by_id):,} rows; route AirlineID missing',
      int(rts.AirlineID.isna().sum()))
try:
    rts.merge(coded[['IATA', 'Name']], left_on='Airline', right_on='IATA', validate='many_to_one')
except pd.errors.MergeError as e:
    print('validate=many_to_one on the code raises MergeError')

# ---------------------------------------------------------------- Figure 2.3: quality triage tree (2.9)
def draw_tree(questions, right_words, leaves, last_leaf, path, title, subtitle, hi=None):
    """A cascade of yes/no questions: each question sends one answer right to a leaf, the other down."""
    apply()
    fig, ax = new_fig(h=5.4)
    ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
    n = len(questions); qx, qw, qh, lx, lw = 1, 40, 13, 56, 43
    ys = [86 - i * 21 for i in range(n)]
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
        if i < n - 1:
            arrow((qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys[i + 1] + qh / 2 + 0.8))
            ax.text(qx + qw / 2 + 1.2, (y + ys[i + 1]) / 2, other[word], fontsize=9, color=GREY, va='center')
    y = ys[-1] - 21
    arrow((qx + qw / 2, ys[-1] - qh / 2 - 0.8), (lx - 0.8, y),
          connectionstyle='angle,angleA=-90,angleB=180,rad=0')
    ax.text(qx + qw / 2 + 1.2, y + 4, other[right_words[-1]], fontsize=9, color=GREY)
    box(lx, y, lw, last_leaf, ORANGE if hi == n else BLUE, 'white')
    ax.set_ylim(y - 9, 96)
    finish(fig, ax, title=title, subtitle=subtitle, path=path)

draw_tree(['Key or grain broken?\n(duplicates, unmatched keys)', 'Type or parsing error?',
           'Values missing?', 'Explained by resolution,\na standard or a known rule?'],
          ['yes', 'yes', 'yes', 'yes'],
          ['Stop: fix keys before\nany total or join (2.3, 2.8)',
           'Fix the read, then rerun\nthe whole audit (2.4)',
           'Map count and pattern;\ndecide in Chapter 3 (2.5)',
           'Accept with a written\ntolerance (2.6, 2.7)'],
          'Flag and keep the rows;\nask the data owner (2.7, 2.9)', IMG + 'ch02_fig_03.png',
          'Triage a failed check in a fixed order',
          'Quality triage for any audit finding · orange: stop before anything else', hi=0)

# ---------------------------------------------------------------- Figure 2.1: every gap, by start date and length
apply()
fig, ax = new_fig(h=4.2)
small = runs.iloc[6:]
big = runs.head(6)
ax.scatter(small.start, small.minutes, s=22, color=BLUE, zorder=3, label='other gaps')
ax.scatter(big.start, big.minutes, s=46, color=ORANGE, zorder=3, label='gaps over a day')
ax.set_yscale('log'); ax.set_ylim(0.6, 30000)
ax.set_yticks([1, 10, 60, 1440, 7200]); ax.set_yticklabels(['1 min', '10 min', '1 h', '1 day', '5 days'])
ax.set_ylabel('Gap length (log scale)')
offs = {0: (-38, 6), 1: (8, 6), 2: (8, 6), 3: (8, 6), 4: (8, 6), 5: (8, -12)}
for k, r in big.iterrows():
    ax.annotate(f'{r.minutes/1440:.1f} d', (r.start, r.minutes), textcoords='offset points', xytext=offs[k],
                fontsize=9, color='#1b1b1b')
ax.set_xlim(pd.Timestamp('2006-12-01'), pd.Timestamp('2010-12-31'))
ax.legend(loc='upper center', bbox_to_anchor=(0.42, 1.0), fontsize=9)
finish(fig, ax, title='71 gaps: most last a minute, six last days',
       subtitle='Household meter, Dec 2006 to Nov 2010 · each dot is one run of missing minutes',
       path=IMG + 'ch02_fig_01.png')

# ---------------------------------------------------------------- Figure 2.2: two physical checks
apply()
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.2)
bins = np.arange(-3, 40.5, 0.5)
a1.hist(o[o >= 0], bins=bins, histtype='stepfilled', color=BLUE)
a1.hist(o[o < 0], bins=bins, histtype='stepfilled', color=ORANGE)
a1.set_yscale('log'); a1.set_xlim(-4, 40)
a1.set_xlabel('Unmetered energy (Wh per minute)'); a1.set_ylabel('Minutes (log scale)')
a1.text(0.97, 0.95, f'{(o < 0).sum():,} minutes\nbelow zero (orange)', transform=a1.transAxes, ha='right', va='top', fontsize=9)
edges = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 11.2])
grp = pd.cut(P, edges)
q = ratio.groupby(grp, observed=True).quantile([0.05, 0.5, 0.95]).unstack()
mids = (edges[:-1] + edges[1:]) / 2
a2.fill_between(mids, q[0.05], q[0.95], color=BLUE, alpha=0.18, linewidth=0)
a2.plot(mids, q[0.5], color=BLUE, marker='o', ms=4)
a2.axhline(1, color=GREY, lw=1, ls='--')
a2.set_xscale('log'); a2.set_xticks([0.2, 0.5, 1, 2, 5]); a2.set_xticklabels(['0.2', '0.5', '1', '2', '5'])
a2.set_xlabel('Active power (kW, log scale)'); a2.set_ylabel('V × I  ÷  √(P² + Q²)')
a2.set_ylim(0.5, 1.4)
print('ratio quantiles by power bin'); print(q.round(3).to_string())
a2.text(0.97, 0.95, 'median and\n5th to 95th percentile', transform=a2.transAxes, ha='right', va='top', fontsize=9)
finish(fig, a1, title='Both physics checks pass, with small-load exceptions',
       subtitle='Household meter · unmetered Wh per minute (left), V × I check (right)',
       path=IMG + 'ch02_fig_02.png')
print('figures written')

# ---------------------------------------------------------------- 2.8 tidy reshaping (melt and pivot)
sub = ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
g_ = d.set_index('ts')[sub].resample('D')
wide = (g_.sum() / 1000)[g_.size() == 1440].reset_index()
long = wide.melt(id_vars='ts', var_name='meter', value_name='kWh')
print('tidy: wide', wide.shape, '| long', long.shape)
print('tidy: mean kWh a day per meter', long.groupby('meter').kWh.mean().round(2).to_dict())
back = long.pivot(index='ts', columns='meter', values='kWh')
print('tidy: pivot back', back.shape, '| identical to wide:',
      bool(np.allclose(back[sub].values, wide.set_index('ts')[sub].values)))

# ---------------------------------------------------------------- 2.10 a table too big to load, and an automated profile
full = pd.read_csv(PATH, sep=';', na_values='?', low_memory=False)
print(f'2.10 full read: {len(full):,} rows, {full.memory_usage(deep=True).sum()/1e6:.1f} MB')
lean = pd.read_csv(PATH, sep=';', na_values='?', usecols=['Date', 'Global_active_power'],
                   dtype={'Date': 'category', 'Global_active_power': 'float32'})
print(f'2.10 two columns, category and float32: {lean.memory_usage(deep=True).sum()/1e6:.1f} MB')
tot = cnt = gaps = 0
for ch in pd.read_csv(PATH, sep=';', na_values='?', usecols=['Global_active_power'], chunksize=200_000):
    v = ch.Global_active_power
    tot += v.sum(); cnt += int(v.notna().sum()); gaps += int(v.isna().sum())
print(f'2.10 exact by chunks: mean {tot/cnt:.4f} kW, missing {gaps:,}')
head = pd.read_csv(PATH, sep=';', na_values='?', nrows=100_000)
print(f'2.10 first 100,000 rows: mean {head.Global_active_power.mean():.4f} kW,',
      head.Date.iloc[0], 'to', head.Date.iloc[-1])
rng_s = np.random.default_rng(0)
keep = rng_s.random(len(full)) < 0.05
samp = pd.read_csv(PATH, sep=';', na_values='?', skiprows=lambda i: i > 0 and not keep[i - 1])
gv = samp.Global_active_power
print(f'2.10 random 5% of rows: {len(samp):,} rows, mean {gv.mean():.4f} kW,',
      f'standard error {gv.std()/np.sqrt(gv.notna().sum()):.4f}')
days = full.Date.unique()
pick = set(np.random.default_rng(0).choice(days, size=round(0.05 * len(days)), replace=False))
dsamp = full[full.Date.isin(pick)]
print(f'2.10 random 5% of days: {len(pick)} days, {len(dsamp):,} rows, mean {dsamp.Global_active_power.mean():.4f} kW')
dmean = full.groupby('Date').Global_active_power.mean()
print(f'2.10 days in file {len(dmean)}, sd of daily means {dmean.std():.3f}, standard error of a {len(pick)}-day sample {dmean.std()/np.sqrt(len(pick)):.3f}')

try:
    import skrub
    DIAB = os.path.join(ROOT, 'data', 'diabetic_data.csv')
    dd = pd.read_csv(DIAB, low_memory=False)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rep = skrub.TableReport(dd)
        summ = rep._summary
    prof = {c['name']: c for c in summ['columns']}
    for name in ['weight', 'payer_code', 'medical_specialty', 'race', 'A1Cresult', 'max_glu_serum']:
        c = prof[name]
        print(f"2.10 skrub profile {name}: null share {c['null_proportion']:.3f},",
              "cells written '?':", int((dd[name] == '?').sum()))
    print('2.10 skrub constant columns', summ['n_constant_columns'],
          [c['name'] for c in summ['columns'] if c['value_is_constant']])
    print('2.10 patient_nbr distinct', prof['patient_nbr']['n_unique'], 'of', len(dd), 'rows;',
          'admission_source_id read as', prof['admission_source_id']['dtype'])
    print('2.10 skrub version', skrub.__version__)
except ImportError:
    print('skrub not installed; skip the profile')

# ---------------------------------------------------------------- 2.10 SQL on the file (duckdb)
try:
    import duckdb
    for ns in ["'?'", "['?', '']"]:
        src = f"read_csv('{PATH}', delim=';', nullstr={ns})"
        t = duckdb.sql(f'DESCRIBE SELECT * FROM {src}').df().set_index('column_name').column_type
        print('duckdb types with nullstr', ns, '| Date', t['Date'], '| Global_active_power', t['Global_active_power'],
              '| Sub_metering_3', t['Sub_metering_3'])
    src = f"read_csv('{PATH}', delim=';', nullstr=['?', ''])"
    print(duckdb.sql(f'''SELECT year(Date) AS y, count(*) AS n, round(avg(Global_active_power), 4) AS kw,
        round(avg((Global_active_power IS NULL)::INT), 4) AS miss FROM {src} GROUP BY ALL ORDER BY y''').df().to_string(index=False))
    print('duckdb exact mean', round(duckdb.sql(f'SELECT avg(Global_active_power) FROM {src}').fetchall()[0][0], 4))
except ImportError:
    print('duckdb not installed; skip the SQL check')

# ---------------------------------------------------------------- 2.5: gaps expected if minutes dropped independently
pm = miss.mean()
print('2.5 expected gaps if each minute dropped independently', round(len(df) * pm * (1 - pm)))
r0 = df.iloc[0]
e0 = r0.Global_active_power * 1000 / 60
print('Worked example 2.6: first row Wh', round(e0, 2), 'unmetered', round(e0 - r0.Sub_metering_1 - r0.Sub_metering_2 - r0.Sub_metering_3, 2),
      'V*I', round(r0.Voltage * r0.Global_intensity, 1), 'sqrt(P2+Q2) W', round(np.hypot(r0.Global_active_power, r0.Global_reactive_power) * 1000, 1))
