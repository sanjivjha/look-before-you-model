"""Chapter 11. Checking an AI assistant's EDA.
Companion code for 'Look Before You Model'. Recomputes, from the raw files, the correct
answer to every question in the Chapter 11 protocol (each was first printed in an earlier
chapter) and redraws Figure 11.1, the map from gates to checks.
Data: the book's datasets in data/ (steel, household, penguins, breast cancer via
scikit-learn, SECOM, diabetes, SMS)."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import csv
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')

# ---------------------------------------------------------------- Q1, Q2: steel plant (Chapter 1)
st = pd.read_csv(DATA + 'Steel_industry_data.csv')
print(f'Q1 total {st.Usage_kWh.sum():,.0f} kWh | mean block {st.Usage_kWh.mean():.2f} kWh = '
      f'{st.Usage_kWh.mean() * 4:.1f} kW | peak block {st.Usage_kWh.max()} kWh = {st.Usage_kWh.max() * 4:.1f} kW')
print('Q2 Light_Load blocks above 50 kWh', int(((st.Load_Type == 'Light_Load') & (st.Usage_kWh > 50)).sum()),
      '| Maximum_Load blocks below 10 kWh', int(((st.Load_Type == 'Maximum_Load') & (st.Usage_kWh < 10)).sum()))

# ---------------------------------------------------------------- Q3, Q4, Q5: household meter (Chapters 2 and 6)
h = pd.read_csv(DATA + 'household_power_consumption.txt', sep=';', na_values=['?'], low_memory=False)
h.index = pd.to_datetime(h.Date + ' ' + h.Time, format='%d/%m/%Y %H:%M:%S')
meas = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity',
        'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
p = h['Global_active_power']
miss = p.isna()
gaps = miss.ne(miss.shift()).cumsum()[miss].value_counts()
print(f'Q3 missing minutes {int(miss.sum()):,} ({miss.mean():.2%}) | rows with some but not all 7 missing',
      int((~h[meas].isna().sum(axis=1).isin([0, 7])).sum()), '| gaps', len(gaps),
      '| gaps of a day or more', int((gaps >= 1440).sum()), f'holding {gaps[gaps >= 1440].sum() / miss.sum():.1%}')
day = p.resample('D').agg(['count', 'sum'])
full = day[day['count'] == 1440]
print(f'Q4 complete days {len(full):,} | mean energy {(full["sum"] / 60).mean():.2f} kWh | '
      f'sum of kW without /60 {full["sum"].mean():,.1f}')
from statsmodels.tsa.stattools import acf
hs = p.resample('h').mean()['2006-12-17':'2010-11-25'].interpolate()
a = acf(hs, nlags=168, fft=True)
print(f'Q5 autocorrelation of hourly power: 1 h {a[1]:.2f}, 24 h {a[24]:.2f}, 168 h {a[168]:.2f}')
# random 80/20 split scored by the mean of the two neighboring hours, against a time-ordered holdout (as in Chapter 6)
hh = p.resample('h').mean()['2006-12-17':'2010-11-25']
rng = np.random.default_rng(0)
test = rng.random(len(hh)) < 0.2
v = hh.values
prev = np.r_[np.nan, v[:-1]]; nxt = np.r_[v[1:], np.nan]
both = test & ~np.r_[False, test[:-1]] & ~np.r_[test[1:], False]
okk = both & ~np.isnan((prev + nxt) / 2) & ~np.isnan(v)
hold = hh['2009-11-26':]
pred = hh.shift(1)['2009-11-26':]
mk = hold.notna() & pred.notna()
print(f'Q5 random split, neighbor-average MAE {np.abs(v[okk] - ((prev + nxt) / 2)[okk]).mean():.3f} kW | '
      f'last 12 months held out, previous-hour MAE {np.abs(hold[mk] - pred[mk]).mean():.3f} kW')

# ---------------------------------------------------------------- Q6: penguins (Chapter 5)
pg = pd.read_csv(DATA + 'penguins.csv').dropna(subset=['bill_length_mm', 'bill_depth_mm'])
within = {k: round(g.bill_length_mm.corr(g.bill_depth_mm), 3) for k, g in pg.groupby('species')}
print('Q6 bill length vs depth r, all birds', round(pg.bill_length_mm.corr(pg.bill_depth_mm), 3), '| within species', within)

# ---------------------------------------------------------------- Q7: breast cancer (Chapter 7)
from sklearn.datasets import load_breast_cancer
bc = load_breast_cancer()
print('Q7 malignant', int((bc.target == 0).sum()), 'of', len(bc.target), f'= {(bc.target == 0).mean():.1%}',
      '| target_names', list(bc.target_names), '(0 = malignant)')

# ---------------------------------------------------------------- Q8: SECOM (Chapter 10)
lab = pd.read_csv(DATA + 'secom_labels.data', sep=' ', header=None, names=['y', 'ts'])
lab['ts'] = pd.to_datetime(lab['ts'], format='%d/%m/%Y %H:%M:%S')
fail = lab.y == 1
print(f'Q8 fails {int(fail.sum())} of {len(lab)} = {fail.mean():.1%} | by month',
      fail.groupby(lab.ts.dt.month).mean().round(3).to_dict())

# ---------------------------------------------------------------- Q9, Q10: diabetes codes and SMS (Chapter 8)
d = pd.read_csv(DATA + 'diabetic_data.csv', dtype=str)
s = d['diag_1']
ok = s.str.match(r'^(\d{3}|V\d{2}|E\d{3})(\.\d+)?$')
print('Q9 diag_1 codes', s[s != '?'].nunique(), '| rows coded ?', int((s == '?').sum()),
      '| rows breaking the three-digit pattern', int((~ok & (s != '?')).sum()))
naive = pd.read_csv(DATA + 'SMSSpamCollection', sep='\t', header=None, names=['label', 'text'])
sms = pd.read_csv(DATA + 'SMSSpamCollection', sep='\t', header=None, names=['label', 'text'],
                  quoting=csv.QUOTE_NONE)
print('Q10 messages, default read', len(naive), '| quoting off', len(sms), sms.label.value_counts().to_dict())
u = sms.drop_duplicates('text')
print(f'Q10 denominators: spam share {(sms.label == "spam").mean():.3f} of {len(sms)} messages, '
      f'{(u.label == "spam").mean():.3f} of {len(u)} distinct ({(u.label == "spam").sum()} spam)')
print('Cross-checks (Chapters 8 and 9): patients', d.patient_nbr.nunique(), '| V and E codes in diag_1', int(s.str[0].isin(['V', 'E']).sum()))

# ---------------------------------------------------------------- Figure 11.1: gates to checks
apply()
fig, ax = new_fig(h=4.4)
ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis('off'); ax.grid(False)
gates = [('0  Question', 'Did it restate the\ndecision and the\nquestion type?'),
         ('1  Provenance', 'Did it name the source,\nthe grain and\nwho is missing?'),
         ('2  Quality', 'Did it count rows,\nmissing values and\nduplicates first?'),
         ('3  Shape', 'Are units and\ndenominators stated,\nand does it rerun?'),
         ('4  Fitness', 'Split by time or group?\nBase rate stated?\nAny leakage?'),
         ('5  Decide', 'Is causal wording\nbacked by a design?\nIs the decision written?')]
w, hgt = 29, 21
xs = [1, 35.5, 70]
ys = [31, 3]
pos = [(xs[i], ys[0]) for i in range(3)] + [(xs[2 - i], ys[1]) for i in range(3)]
for k, ((title, check), (x, y)) in enumerate(zip(gates, pos)):
    ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle='round,pad=0.4,rounding_size=1.5',
                                fc=ORANGE if k == 5 else BLUE, ec='none'))
    ax.text(x + w / 2, y + hgt - 4, title, ha='center', va='center', color='white', fontsize=10.5, fontweight='bold')
    ax.text(x + w / 2, y + hgt / 2 - 3, check, ha='center', va='center', color='white', fontsize=8.8,
            linespacing=1.25)


def arrow(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=13, color=GREY, lw=1.5))


for i in range(2):
    arrow((xs[i] + w + 0.8, ys[0] + hgt / 2), (xs[i + 1] - 0.8, ys[0] + hgt / 2))
    arrow((xs[2 - i] - 0.8, ys[1] + hgt / 2), (xs[1 - i] + w + 0.8, ys[1] + hgt / 2))
arrow((xs[2] + w / 2, ys[0] - 0.8), (xs[2] + w / 2, ys[1] + hgt + 0.8))
finish(fig, ax, title="Every gate becomes a question for the assistant's work",
       subtitle='The six stages of this book, each with the check to run on an EDA you did not do',
       path=IMG + 'ch11_fig_01.png')
print('figure written')
