"""Chapter 1. Start with the question.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in Chapter 1
and redraws Figures 1.1 to 1.4. Data: UCI dataset 851, Steel_industry_data.csv."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

DATA = os.path.join(ROOT, 'data', 'Steel_industry_data.csv')
IMG = os.path.join(ROOT, 'images', '')

# ---------------------------------------------------------------- load (1.6)
df = pd.read_csv(DATA)
print('shape', df.shape)
print('columns', list(df.columns))
print('missing cells', int(df.isna().sum().sum()), '| duplicate rows', int(df.duplicated().sum()))

# Each row closes a 15-minute block. The midnight row of each day is written
# with that day's date, but it closes the block 23:45 to 24:00. Add one day.
naive = pd.to_datetime(df['date'], format='%d/%m/%Y %H:%M')
print('naive timestamps sorted?', naive.is_monotonic_increasing, '| midnight rows', (df.NSM == 0).sum(),
      '| earliest naive block start', (naive - pd.Timedelta(minutes=15)).min())
df['end'] = naive + pd.to_timedelta((df.NSM == 0).astype(int), unit='D')
df['start'] = df['end'] - pd.Timedelta(minutes=15)
print('fixed timestamps sorted?', df.end.is_monotonic_increasing, '| unique?', df.end.is_unique)
print('first block starts', df.start.min(), '| last block ends', df.end.max())
print('expected rows 365 x 96 =', 365 * 96)
print('Day_of_week matches start date in all rows?', (df.start.dt.day_name() == df.Day_of_week).all())
df['hour'] = df.start.dt.hour

# ---------------------------------------------------------------- headline numbers
tot = df.Usage_kWh.sum()
print(f'total energy {tot:,.0f} kWh = {tot/1000:,.1f} MWh')
print(f'mean per block {df.Usage_kWh.mean():.2f} kWh, median {df.Usage_kWh.median():.2f} kWh')
print(f'average power {df.Usage_kWh.mean()*4:.1f} kW')
pk = df.loc[df.Usage_kWh.idxmax()]
print(f'peak block {pk.Usage_kWh} kWh, {pk.start} to {pk.end}, {pk.Day_of_week}, labeled {pk.Load_Type}; = {pk.Usage_kWh*4:.1f} kW')
print('top 10 blocks:'); print(df.nlargest(10, 'Usage_kWh')[['start', 'Usage_kWh', 'Load_Type']].to_string())

lt = df.groupby('Load_Type').Usage_kWh.agg(['count', 'sum', 'mean', 'max'])
lt['share'] = lt['sum'] / tot
print(lt.round(3))
ws = df.groupby('WeekStatus').Usage_kWh.agg(['count', 'sum', 'mean'])
ws['share'] = ws['sum'] / tot
print(ws.round(3))
daily = df.groupby(df.start.dt.date).Usage_kWh.sum()
dow = pd.to_datetime(daily.index).dayofweek
print(f'daily energy: weekday mean {daily[dow < 5].mean():,.0f}, Saturday {daily[dow == 5].mean():,.0f}, Sunday {daily[dow == 6].mean():,.0f} kWh')
print(f'highest day {daily.idxmax()} {daily.max():,.0f} kWh; lowest day {daily.idxmin()} {daily.min():,.0f} kWh')
monthly = df.groupby(df.start.dt.month).Usage_kWh.sum()
print('monthly kWh', monthly.round(0).astype(int).to_dict())

wd = df.start.dt.dayofweek < 5
prof = df[wd].groupby('hour').Usage_kWh.mean()
print('weekday hourly mean kWh/block', prof.round(1).to_dict())
print(f"weekday 08:00-17:00 share of year's energy {df.loc[wd & df.hour.between(8, 16), 'Usage_kWh'].sum()/tot:.3f}")
night = df.hour < 8
print(f'00:00-08:00 mean {df.loc[night, "Usage_kWh"].mean():.2f} kWh/block, share {df.loc[night, "Usage_kWh"].sum()/tot:.3f}')
floor_all = df.loc[night, 'Usage_kWh'].mean() * len(df)       # upper bound: the night floor under every block
print(f'night floor x all {len(df):,} blocks = {floor_all:,.0f} kWh, {floor_all/tot:.3f} of the total')
print(f'blocks under 5 kWh: {(df.Usage_kWh < 5).mean():.3f} of blocks, {df.loc[df.Usage_kWh < 5, "Usage_kWh"].sum()/tot:.3f} of energy')
print(f'Sunday share of energy {df.loc[df.Day_of_week == "Sunday", "Usage_kWh"].sum()/tot:.3f}')

# ---------------------------------------------------------------- Load_Type is a clock label (1.7)
print(pd.crosstab(df.hour, df.Load_Type))
print('Light_Load blocks above 50 kWh', (df[df.Load_Type == 'Light_Load'].Usage_kWh > 50).sum(), 'of', (df.Load_Type == 'Light_Load').sum())
print('Maximum_Load blocks below 10 kWh', (df[df.Load_Type == 'Maximum_Load'].Usage_kWh < 10).sum(), 'of', (df.Load_Type == 'Maximum_Load').sum())
print('Medium_Load blocks at 12:00 to 13:00, weekdays, mean kWh',
      round(df[wd & (df.hour == 12) & (df.Load_Type == 'Medium_Load')].Usage_kWh.mean(), 1))

# ---------------------------------------------------------------- Figure 1.1: question-type tree (1.2)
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

draw_tree(['Report summaries only,\nwith no interpretation?', 'Claim the pattern holds\nbeyond this data?',
           'Predict a value for\neach row or unit?', 'Would changing one thing\nchange another?'],
          ['yes', 'no', 'yes', 'yes'],
          ['Descriptive: summarize and\nrank the data (1.6, 1.7)',
           'Exploratory: find patterns,\nclaim nothing beyond them (1.7)',
           'Predictive: check leakage\nand fitness first (Chapter 9)',
           'Causal or mechanistic: EDA finds\ncandidates, a test settles (Chapter 5)'],
          'Inferential: test on data that\ndid not suggest it (1.1)', IMG + 'ch01_fig_01.png',
          'Name the question type before the analysis',
          'Six question types, simplified from Leek and Peng (2015) · orange: the steel ask', hi=0)

# ---------------------------------------------------------------- Figure 1.2: the stage map (1.5)
apply()
fig, ax = new_fig(h=4.6)
ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis('off'); ax.grid(False)
stages = [('0  Question', 'Chapter 1', 'Which question type,\nwhich decision?'),
          ('1  Provenance', 'Chapter 2', 'Where from, who is in it,\nmay it be used?'),
          ('2  Quality', 'Chapters 2, 3', 'Valid, complete, unique,\nconsistent, plausible?'),
          ('3  Shape', 'Chapters 4 to 8', 'What does each variable,\npair and group look like?'),
          ('4  Fitness', 'Chapter 9', 'Representative, leak-free,\nstable enough?'),
          ('5  Decide', 'Chapter 10', 'Go, fix, collect more\nor stop?')]
w, h = 29, 19; xs = [1, 35.5, 70]; ytop, ybot = 37, 8
pos = [(xs[0], ytop), (xs[1], ytop), (xs[2], ytop), (xs[2], ybot), (xs[1], ybot), (xs[0], ybot)]
for k, ((t, c, g), (x, y)) in enumerate(zip(stages, pos)):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5',
                                fc=ORANGE if k == 5 else BLUE, ec='none'))
    ax.text(x + w / 2, y + h * 0.80, t, ha='center', va='center', color='white', fontsize=10.5, fontweight='bold')
    ax.text(x + w / 2, y + h * 0.57, c, ha='center', va='center', color='white', fontsize=9)
    ax.text(x + w / 2, y + h * 0.24, g, ha='center', va='center', color='white', fontsize=8.3,
            style='italic', linespacing=1.2)
def arrow(a, b, col=GREY):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14, color=col, lw=1.6))
for i in range(2):
    arrow((xs[i] + w + 0.9, ytop + h / 2), (xs[i + 1] - 0.9, ytop + h / 2))
    arrow((xs[2 - i] - 0.9, ybot + h / 2), (xs[1 - i] + w + 0.9, ybot + h / 2))
arrow((xs[2] + w / 2, ytop - 1.0), (xs[2] + w / 2, ybot + h + 1.0))
arrow((xs[0] + w / 2, ybot + h + 1.0), (xs[0] + w / 2, ytop - 1.0), col=GREEN)
ax.text(xs[0] + w / 2 + 1.5, (ytop + ybot + h) / 2, 'new question', ha='left', va='center', fontsize=9.5, color=GREEN)
ax.text(xs[1] + w / 2 + 2, (ytop + ybot + h) / 2, 'inside each stage: expect, check, revise',
        ha='center', va='center', fontsize=9, color='#7a7a7a', style='italic')
ax.text(50, 2.5, 'Chapter 11 checks an AI assistant\'s EDA against the same six gates', ha='center',
        va='center', fontsize=9, color='#7a7a7a')
finish(fig, ax, title='Six stages, each ending in a gate',
       subtitle='The stage map of this book · the italic line in each box is its gate question', path=IMG + 'ch01_fig_02.png')

# ---------------------------------------------------------------- Figure 1.3: weekday by hour heatmap (1.6)
pv = df.pivot_table(index=df.start.dt.dayofweek, columns='hour', values='Usage_kWh', aggfunc='mean')
apply()
fig, ax = new_fig(h=4.2)
ax.grid(False)
im = ax.imshow(pv.values, aspect='auto', cmap='Blues', vmin=0, vmax=75)
ax.set_yticks(range(7)); ax.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels([f'{x:02d}' for x in range(0, 24, 2)])
ax.set_xlabel('Hour of day (start of 15-minute block)')
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
cb.set_label('Mean kWh per 15 min'); cb.outline.set_visible(False)
finish(fig, ax, title='Weekday shifts use the energy; nights and Sundays idle',
       subtitle='Steel plant, 2018 · mean kWh per 15-minute block by weekday and hour', path=IMG + 'ch01_fig_03.png')
print('heatmap cells (Mon..Sun x selected hours)'); print(pv.round(1)[[8, 9, 12, 13, 17, 20, 21]])

# ---------------------------------------------------------------- Figure 1.4: Load_Type against measured energy (1.7)
apply()
fig, axes = new_fig(3, 1, h=4.8, sharex=True)
bins = np.arange(0, 162, 4)
order = [('Light_Load', GREY), ('Medium_Load', BLUE), ('Maximum_Load', ORANGE)]
for a, (name, col) in zip(axes, order):
    v = df.loc[df.Load_Type == name, 'Usage_kWh']
    a.hist(v, bins=bins, histtype='stepfilled', color=col, alpha=0.9)
    a.set_yscale('log'); a.set_ylim(0.8, 3e4); a.set_yticks([1, 10, 100, 1000, 10000])
    a.set_yticklabels(['1', '10', '100', '1k', '10k'])
    a.text(0.99, 0.82, f'{name.replace("_", " ")}: {len(v):,} blocks, max {v.max():.0f} kWh',
           transform=a.transAxes, ha='right', va='top', fontsize=9.5, color='#1b1b1b')
axes[1].set_ylabel('Blocks (log scale)')
axes[-1].set_xlabel('Energy in one 15-minute block (kWh)')
finish(fig, axes[0], title='The Load_Type label overlaps across the whole range',
       subtitle='Steel plant, 2018 · blocks per kWh bin, one panel per label', path=IMG + 'ch01_fig_04.png')
print('figures written')

# ---------------------------------------------------------------- extra numbers used in the text
s = df.Usage_kWh.sort_values(ascending=False).cumsum() / tot
n50 = int((s < 0.5).sum()) + 1
print(f'blocks that carry half the energy: {n50:,} ({n50/len(df):.3f} of blocks)')
print('weekday 08:00 blocks by label', df[wd & (df.hour == 8)].Load_Type.value_counts().to_dict(),
      '| mean kWh', round(df[wd & (df.hour == 8)].Usage_kWh.mean(), 1))
print('weekday 12:00 mean kWh per block', round(df[wd & (df.hour == 12)].Usage_kWh.mean(), 1))

# ---------------------------------------------------------------- Load_Type as a timetable (1.7)
df['day'] = df.start.dt.date
all_light = df[df.hour.between(9, 22)].groupby('day').Load_Type.apply(lambda s: (s == 'Light_Load').all())
light_days = pd.to_datetime(pd.Series(all_light[all_light].index))
print('days labeled Light_Load all day:', len(light_days), light_days.dt.day_name().value_counts().to_dict())
rest = df[~df.day.isin(all_light[all_light].index)].copy()
rest['winter'] = rest.start.dt.month.isin([11, 12, 1, 2])     # November to February
rest['clock'] = rest.start.dt.strftime('%H:%M')
print('other days', rest.day.nunique(), 'rows', len(rest))
print('label exceptions once season (Nov-Feb or Mar-Oct) and clock time are known:',
      int((rest.groupby(['winter', 'clock']).Load_Type.nunique() > 1).sum()))
print('with clock time alone:', int((rest.groupby('clock').Load_Type.nunique() > 1).sum()), 'clock times vary')
print(rest.groupby(['winter', 'hour']).Load_Type.agg(lambda s: '/'.join(sorted(s.unique()))).unstack(0).to_string())
print('all-Light days by month', light_days.dt.month.value_counts().sort_index().to_dict())
top = df.Usage_kWh.sort_values(ascending=False).index[:n50]
print(f'weekday share of the half-energy blocks {wd[top].mean():.3f}')

# ---------------------------------------------------------------- reproducibility (1.8)
import hashlib, platform, matplotlib, scipy
print('sha256 of the data file', hashlib.sha256(open(DATA, 'rb').read()).hexdigest()[:16])
print('versions: python', platform.python_version(), '| pandas', pd.__version__, '| numpy', np.__version__,
      '| matplotlib', matplotlib.__version__, '| scipy', scipy.__version__)
