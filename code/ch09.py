"""Chapter 9. Fit for use.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in Chapter 9
and redraws Figures 9.1 to 9.4.
Data: Diabetes 130-US hospitals for years 1999 to 2008 (UCI 296), diabetic_data.csv
and IDS_mapping.csv."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import warnings
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

DIAB = os.path.join(ROOT, 'data', 'diabetic_data.csv')
IDS = os.path.join(ROOT, 'data', 'IDS_mapping.csv')
IMG = os.path.join(ROOT, 'images', '')
warnings.filterwarnings('ignore')

d = pd.read_csv(DIAB, na_values='?', keep_default_na=False, low_memory=False)
d['r30'] = (d.readmitted == '<30').astype(int)
print('encounters', len(d), '| patients', d.patient_nbr.nunique(), '| labels', d.readmitted.value_counts().to_dict(),
      '| <30 share', round(d.r30.mean() * 100, 2), '%')
print('time_in_hospital range', d.time_in_hospital.min(), 'to', d.time_in_hospital.max(), 'days')

# ---------------------------------------------------------------- 9.1 who is in the data
def cover(col):
    g = d.assign(**{col: d[col].fillna('?')}).groupby(col).agg(n=('r30', 'size'), patients=('patient_nbr', 'nunique'),
                                                              k=('r30', 'sum'))
    p, n, z = g.k / g.n, g.n, 1.96
    g['wilson_halfwidth_pts'] = 100 * z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    g['share_pct'] = 100 * g.n / len(d)
    return g


cov = {c: cover(c) for c in ['age', 'race', 'gender']}
for c, g in cov.items():
    print(c); print(g.round(2).to_string())
# the Stop decision of section 9.1: how many encounters a 1-point margin needs, and how few events thin groups hold
z = 1.96
def wilson_hw(k, n):
    p_ = k / n
    return 100 * z * np.sqrt(p_ * (1 - p_) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
n_need = 100
while wilson_hw(d.r30.mean() * n_need, n_need) > 1.0:
    n_need += 1
print('encounters needed for a Wilson margin of 1 point at the overall rate', round(d.r30.mean() * 100, 2), '%:', n_need)
for c in ['age', 'race', 'gender']:
    g = cov[c]
    print('margin over 1 point,', c, ':', {k_: (int(r.n), int(r.k), round(r.wilson_halfwidth_pts, 2)) for k_, r in g[g.wilson_halfwidth_pts > 1].iterrows()})
u20 = d.age.isin(['[0-10)', '[10-20)'])
print('under 20: encounters', int(u20.sum()), '| <30 events', int(d.r30[u20].sum()), '| patients', d.patient_nbr[u20].nunique(),
      '| rate', round(d.r30[u20].mean() * 100, 2), '% | margin ±', round(wilson_hw(d.r30[u20].sum(), u20.sum()), 2),
      '| events in a 20% test part about', round(0.2 * d.r30[u20].sum(), 1))
for c, lv in [('race', 'Asian'), ('race', 'Other'), ('race', 'Hispanic'), ('race', '?'), ('gender', 'Unknown/Invalid')]:
    print('  expected <30 events in a 20% test part,', lv, round(0.2 * cov[c].loc[lv, 'k'], 1))
print('ages 50 to 90 share', round(d.age.isin(['[50-60)', '[60-70)', '[70-80)', '[80-90)']).mean() * 100, 1), '%')

# ---------------------------------------------------------------- Figure 9.1
apply()
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.4, gridspec_kw={'width_ratios': [1.25, 1]})
ga = cov['age']
lab_a = [s.replace('[', '').replace(')', '') for s in ga.index]
cols = [ORANGE if n_ < 1000 else BLUE for n_ in ga.n]
a1.barh(lab_a, ga.n / 1000, color=cols, height=0.65)
for k, (n_, hw) in enumerate(zip(ga.n, ga.wilson_halfwidth_pts)):
    a1.text(n_ / 1000 + 0.5, k, f'{n_:,}  ±{hw:.1f}', va='center', fontsize=8,
            color=ORANGE if n_ < 1000 else '#3a3a3a')
a1.invert_yaxis(); a1.set_xlim(0, 38); a1.set_xlabel('Encounters (thousands)'); a1.grid(axis='y', visible=False)
a1.set_title('Age band (years)', fontsize=10, loc='left', color=GREY)
gr = cov['race'].sort_values('n', ascending=False)
cols = [ORANGE if n_ < 1000 else (GREY if i == '?' else BLUE) for i, n_ in zip(gr.index, gr.n)]
a2.barh(list(gr.index), gr.n / 1000, color=cols, height=0.65)
for k, (n_, hw) in enumerate(zip(gr.n, gr.wilson_halfwidth_pts)):
    a2.text(n_ / 1000 + 0.8, k, f'{n_:,}  ±{hw:.1f}', va='center', fontsize=8,
            color=ORANGE if n_ < 1000 else '#3a3a3a')
a2.invert_yaxis(); a2.set_xlim(0, 108); a2.set_xlabel('Encounters (thousands)'); a2.grid(axis='y', visible=False)
a2.set_title("Race as recorded ('?' = missing)", fontsize=10, loc='left', color=GREY)
finish(fig, (a1, a2), title='Some groups are too thin to measure',
       subtitle='Diabetes encounters · count and ±95% margin (points) · orange: under 1,000',
       path=IMG + 'ch09_fig_01.png')

# 9.1 weights: encounter rate against a per-patient rate, and Kish's effective sample size
w_ = 1 / d.groupby('patient_nbr').patient_nbr.transform('size')
print('9.1 weights: <30 rate per encounter', round(d.r30.mean() * 100, 2), '% | per patient (weight 1/encounters)',
      round(np.average(d.r30, weights=w_) * 100, 2), '% | Kish effective n', round(w_.sum() ** 2 / (w_ ** 2).sum()))

# ---------------------------------------------------------------- 9.2 rows that cannot carry the label
ids = open(IDS).read()
print('IDS_mapping lines for 11, 13, 14, 19, 20, 21:')
disch = ids.split('discharge_disposition_id,description')[1].split('admission_source_id')[0]
for line in disch.splitlines():
    if line.split(',')[0] in ('11', '13', '14', '19', '20', '21'):
        print('  ', line)
EXPIRED, HOSPICE = [11, 19, 20, 21], [13, 14]
for name, codes in [('expired', EXPIRED), ('hospice', HOSPICE)]:
    m = d.discharge_disposition_id.isin(codes)
    print(name, int(m.sum()), d.readmitted[m].value_counts().to_dict(), d.discharge_disposition_id[m].value_counts().to_dict())
pop = d[~d.discharge_disposition_id.isin(EXPIRED + HOSPICE)].reset_index(drop=True)
print('after removing both', len(pop), '| <30 share', round(pop.r30.mean() * 100, 2), '%')

# ---------------------------------------------------------------- 9.3 repeat patients
vc = d.patient_nbr.value_counts()
print('encounters per patient', vc.value_counts().sort_index().head(6).to_dict(), '| max', vc.max())
multi = d.patient_nbr.map(vc) > 1
print('patients with 2+ encounters', int((vc > 1).sum()), '| their encounters', int(multi.sum()),
      round(multi.mean() * 100, 1), '%')
print('<30 share: one-encounter patients', round(d.r30[~multi].mean() * 100, 2), '| repeat patients',
      round(d.r30[multi].mean() * 100, 2))
rng = np.random.default_rng(0)
test = rng.random(len(d)) < 0.2
seen = d.patient_nbr[test].isin(set(d.patient_nbr[~test]))
print('random 80/20 split: test encounters', int(test.sum()), '| patient also in training', int(seen.sum()),
      round(seen.mean() * 100, 1), '%')

y = pop.r30.values
NUM = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient',
       'number_emergency', 'number_inpatient', 'number_diagnoses']
CAT = ['race', 'gender', 'age', 'admission_type_id', 'discharge_disposition_id', 'admission_source_id', 'payer_code',
       'medical_specialty', 'A1Cresult', 'max_glu_serum', 'insulin', 'change', 'diabetesMed']
X = pop[NUM].copy()
for c in CAT:
    X[c] = pop[c].astype(str).astype('category').cat.codes
X['n_enc'] = pop.patient_nbr.map(pop.patient_nbr.value_counts())   # counts later encounters too
# the honest version: encounters of the same patient before this one, by encounter_id
X['n_prior'] = pop.sort_values('encounter_id').groupby('patient_nbr').cumcount().reindex(pop.index)
probe = []
for seed in range(5):
    for split, sp in [('random', ShuffleSplit(1, test_size=0.2, random_state=seed)),
                      ('by patient', GroupShuffleSplit(1, test_size=0.2, random_state=seed))]:
        tr, te = next(sp.split(X, y, groups=pop.patient_nbr))
        for feats in (['base'] if split == 'random' else ['base', 'base + n_enc', 'base + n_prior']):
            cols_ = NUM + CAT + ([feats.split('+ ')[1]] if feats != 'base' else [])
            mask = [c in CAT for c in cols_]
            m = HistGradientBoostingClassifier(categorical_features=mask, random_state=0, max_iter=200)
            p = m.fit(X.iloc[tr][cols_], y[tr]).predict_proba(X.iloc[te][cols_])[:, 1]
            probe.append((split, feats, roc_auc_score(y[te], p), average_precision_score(y[te], p), y[te].mean()))
probe = pd.DataFrame(probe, columns=['split', 'features', 'auc', 'pr_auc', 'base_rate'])
summ = probe.groupby(['split', 'features']).agg(['mean', 'std']).round(3)
print('probe, 5 seeds'); print(summ.to_string())

# ---------------------------------------------------------------- Figure 9.2
apply()
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.2)
a1.bar(['random', 'by patient'], [seen.mean() * 100, 0], color=[ORANGE, BLUE], width=0.55)
a1.text(0, seen.mean() * 100 + 1.5, f'{seen.mean()*100:.1f}%', ha='center', fontsize=9)
a1.text(1, 1.5, '0%', ha='center', fontsize=9)
a1.set_ylim(0, 55); a1.set_ylabel('Test encounters whose patient\nis also in training (%)'); a1.grid(axis='x', visible=False)
a1.set_title('80/20 split', fontsize=10, loc='left', color=GREY)
mm = probe.groupby(['split', 'features']).auc.mean()
labels = ['random split', 'by patient', 'by patient\n+ n_enc']
vals = [mm[('random', 'base')], mm[('by patient', 'base')], mm[('by patient', 'base + n_enc')]]
a2.bar(labels, vals, color=[GREY, BLUE, ORANGE], width=0.6)
for k, v_ in enumerate(vals):
    a2.text(k, v_ + 0.006, f'{v_:.3f}', ha='center', fontsize=9)
a2.set_ylim(0.5, 0.82); a2.set_ylabel('ROC AUC, mean of 5 splits'); a2.grid(axis='x', visible=False)
a2.tick_params(axis='x', labelsize=9)
a2.set_title('Probe model, <30-day label', fontsize=10, loc='left', color=GREY)
finish(fig, (a1, a2), title='The split leaks patients; one feature leaks the future',
       subtitle='Left: all encounters · right: expired and hospice removed; n_enc counts the whole file',
       path=IMG + 'ch09_fig_02.png')

# ---------------------------------------------------------------- 9.4 the label
s = d.sort_values(['patient_nbr', 'encounter_id']).copy()
g = s.groupby('patient_nbr')
age_lo = s.age.str.extract(r'\[(\d+)')[0].astype(int)
step = age_lo.groupby(s.patient_nbr).diff().dropna()
print('consecutive encounter pairs', len(step), '| age band never falls in', round((step >= 0).mean() * 100, 2),
      '% | falls in', int((step < 0).sum()))
print('pairs where the age band changes', int((step != 0).sum()), '| rises', int((step > 0).sum()), '| falls', int((step < 0).sum()))
s['has_later'] = g.cumcount(ascending=False) > 0
e = s[s.has_later]
print('encounters with a later encounter of the same patient', len(e), e.readmitted.value_counts().to_dict(),
      '| labeled NO', round((e.readmitted == 'NO').mean() * 100, 1), '%')
last = s[~s.has_later & s.patient_nbr.map(vc).gt(1)]
print('last encounter of repeat patients', len(last), last.readmitted.value_counts().to_dict())
single = s[s.patient_nbr.map(vc).eq(1)]
print('one-encounter patients', len(single), single.readmitted.value_counts().to_dict())
nolater = s[~s.has_later]
print('labeled <30 or >30 with no later encounter in the file', int((nolater.readmitted != 'NO').sum()),
      'of', int((s.readmitted != 'NO').sum()), 'readmitted labels')
print('expired encounters followed by a later encounter of the same patient',
      int((s.discharge_disposition_id.isin(EXPIRED) & s.has_later).sum()))
death_id = d[d.discharge_disposition_id.isin(EXPIRED)].groupby('patient_nbr').encounter_id.min()
after = d.encounter_id > d.patient_nbr.map(death_id)
print('encounters after a recorded death', int(after.sum()), 'of', d.patient_nbr[after].nunique(), 'patients',
      '| population after removing them too', int((~d.discharge_disposition_id.isin(EXPIRED + HOSPICE) & ~after).sum()))

# ---------------------------------------------------------------- 9.5 drift along encounter_id
o = d.sort_values('encounter_id').reset_index(drop=True)
late = np.arange(len(o)) >= int(0.8 * len(o))
print('early part', int((~late).sum()), 'late part', int(late.sum()), '| first late encounter_id', o.encounter_id[late].min())


def psi(a, b):
    a = np.clip(a / a.sum(), 1e-6, None); b = np.clip(b / b.sum(), 1e-6, None)
    return float(((b - a) * np.log(b / a)).sum())


rows = []
for c in ['age', 'race', 'gender', 'admission_type_id', 'discharge_disposition_id', 'admission_source_id',
          'payer_code', 'medical_specialty', 'A1Cresult', 'insulin']:
    x = o[c].fillna('?').astype(str)
    lv = sorted(x.unique())
    rows.append((c, psi(x[~late].value_counts().reindex(lv, fill_value=0).values.astype(float),
                        x[late].value_counts().reindex(lv, fill_value=0).values.astype(float))))
for c in ['num_lab_procedures', 'num_medications', 'time_in_hospital', 'number_inpatient', 'number_diagnoses']:
    edges = np.unique(np.quantile(o[c][~late], np.linspace(0, 1, 11)))
    a = np.histogram(o[c][~late], edges)[0]
    b = np.histogram(o[c][late].clip(edges[0], edges[-1]), edges)[0]
    rows.append((c, psi(a.astype(float), b.astype(float))))
drift = pd.DataFrame(rows, columns=['column', 'psi']).sort_values('psi', ascending=False).reset_index(drop=True)
print(drift.round(3).to_string())
for nm, v_ in [('<30 label', o.r30), ('payer_code missing', o.payer_code.isna()),
               ('medical_specialty missing', o.medical_specialty.isna()), ('from emergency room', o.admission_source_id.eq(7)),
               ('admission_type 5 Not Available', o.admission_type_id.eq(5)),
               ('discharge 18 NULL', o.discharge_disposition_id.eq(18)),
               ('admission_source 17 NULL', o.admission_source_id.eq(17)), ('A1C tested', o.A1Cresult.ne('None'))]:
    print(f'{nm:32s} early {v_[~late].mean()*100:5.1f}%  late {v_[late].mean()*100:5.1f}%')
print('number_diagnoses 9 or more: early', round((o.number_diagnoses[~late] >= 9).mean() * 100, 1), '% | late',
      round((o.number_diagnoses[late] >= 9).mean() * 100, 1), '%')
# sensitivity of the categorical PSI to the floor used for levels absent from one part
for c in ['payer_code', 'medical_specialty', 'discharge_disposition_id', 'admission_source_id']:
    x = o[c].fillna('?').astype(str)
    a_, b_ = x[~late].value_counts(normalize=True).align(x[late].value_counts(normalize=True), fill_value=0)
    print('PSI floor check', c, [round(float(((b_.clip(lower=e) - a_.clip(lower=e)) * np.log(b_.clip(lower=e) / a_.clip(lower=e))).sum()), 3)
                                 for e in (1e-6, 1e-3)])
print('number_diagnoses max: early', o.number_diagnoses[~late].max(), '| late', o.number_diagnoses[late].max(),
      '| rows above 9', int((o.number_diagnoses > 9).sum()), '| first such row at',
      round(np.where(o.number_diagnoses > 9)[0].min() / len(o) * 100, 1), '% of the file')


# 9.5 adversarial validation: a classifier that tells early encounters from late ones
from sklearn.model_selection import KFold, cross_val_score
raw9 = pd.read_csv(DIAB, na_values='?', keep_default_na=False, low_memory=False).sort_values('encounter_id')
late9 = np.arange(len(raw9)) >= int(0.8 * len(raw9))
Xa = raw9.drop(columns=['encounter_id', 'patient_nbr', 'readmitted'])
Xa = Xa.apply(lambda c: c.astype('category').cat.codes if c.dtype.kind == 'O' else c)
gb = HistGradientBoostingClassifier(random_state=0)
cv5 = KFold(5, shuffle=True, random_state=0)
auc_ = lambda cols: cross_val_score(gb, Xa[cols], late9, cv=cv5, scoring='roc_auc').mean()
rec = ['payer_code', 'medical_specialty', 'discharge_disposition_id', 'admission_type_id',
       'admission_source_id', 'number_diagnoses']
print('9.5 adversarial AUC, all 47 columns', round(auc_(list(Xa.columns)), 3),
      '| without the six recording columns', round(auc_([c for c in Xa.columns if c not in rec]), 3))
for c in ['payer_code', 'medical_specialty', 'diag_2', 'number_diagnoses', 'num_lab_procedures', 'age', 'time_in_hospital']:
    print('    one column,', c, round(auc_([c]), 3))
d2s = raw9.diag_2.astype(str)
for code in ['585', '584', '428', '403']:
    print(f'    diag_2 = {code}: early {(d2s[~late9] == code).mean() * 100:.1f}%  late {(d2s[late9] == code).mean() * 100:.1f}%')

# ---------------------------------------------------------------- Figure 9.3
apply()
fig, ax = new_fig(h=4.6)
dd = drift.iloc[::-1]
cols = [ORANGE if v_ > 0.1 else BLUE for v_ in dd.psi]
ax.barh(dd.column, dd.psi, color=cols, height=0.65)
for k, v_ in enumerate(dd.psi):
    ax.text(v_ + 0.01, k, f'{v_:.3f}', va='center', fontsize=8)
ax.set_xlim(0, 0.85); ax.set_xlabel('Population stability index, first 80% against last 20%')
ax.grid(axis='y', visible=False); ax.tick_params(axis='y', labelsize=9)
finish(fig, ax, title='Six columns shift; the label barely moves',
       subtitle='Diabetes encounters ordered by encounter_id · orange: index above 0.1',
       path=IMG + 'ch09_fig_03.png')

# ---------------------------------------------------------------- Figure 9.4: go / no-go tree
def draw_tree(questions, right_words, leaves, last_leaf, path, title, subtitle, hi=()):
    apply()
    fig, ax = new_fig(h=6.2)
    ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
    n_ = len(questions); qx, qw, qh, lx, lw = 1, 40, 12, 56, 43
    ys = [88 - i * 18 for i in range(n_)]

    def box(x, y, w, t, fc, tc, ec='none'):
        ax.add_patch(FancyBboxPatch((x, y - qh / 2), w, qh, boxstyle='round,pad=0.3,rounding_size=1.2',
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y, t, ha='center', va='center', color=tc, fontsize=9, linespacing=1.25)

    def arrow(a, b, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, color=GREY, lw=1.3, **kw))
    other = {'yes': 'no', 'no': 'yes'}
    for i, (q, word, leaf) in enumerate(zip(questions, right_words, leaves)):
        y = ys[i]
        box(qx, y, qw, q, 'white', '#1b1b1b', ec=BLUE)
        box(lx, y, lw, leaf, ORANGE if i in hi else BLUE, 'white')
        arrow((qx + qw + 0.8, y), (lx - 0.8, y))
        ax.text((qx + qw + lx) / 2, y + 1.6, word, ha='center', va='bottom', fontsize=9, color=GREY)
        if i < n_ - 1:
            arrow((qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys[i + 1] + qh / 2 + 0.8))
            ax.text(qx + qw / 2 + 1.2, (y + ys[i + 1]) / 2, other[word], fontsize=9, color=GREY, va='center')
    y = ys[-1] - 18
    arrow((qx + qw / 2, ys[-1] - qh / 2 - 0.8), (lx - 0.8, y), connectionstyle='angle,angleA=-90,angleB=180,rad=0')
    ax.text(qx + qw / 2 + 1.2, y + 4, other[right_words[-1]], fontsize=9, color=GREY)
    box(lx, y, lw, last_leaf, GREEN, 'white')
    ax.set_ylim(y - 8, 96)
    finish(fig, ax, title=title, subtitle=subtitle, path=path)


draw_tree(['Rows where the label\ncannot happen?', 'The same unit (patient,\nmachine) in many rows?',
           'Label definition written\nand checked against rows?', 'Columns or codes shift\nalong time order?',
           'Groups the decision covers\ntoo thin to measure?'],
          ['yes', 'yes', 'no', 'yes', 'yes'],
          ['Fix: remove them and restate\nthe population (9.2)',
           'Fix: split by unit; drop features\nthat count future rows (9.3)',
           'Stop: define and check the\nlabel before modeling (9.4)',
           'Fix: train early, test late;\nmap changed codes (9.5)',
           'Stop for those groups: no estimate\nor claim until more data (9.1)'],
          'Go for the covered groups, with\na grouped, time-ordered split (9.6)',
          IMG + 'ch09_fig_04.png', 'Fit for use: five questions before any model',
          'A go / no-go tree · after each fix, return to the next question', hi=(2, 4))

# ---------------------------------------------------------------- gate trail, gates 0 to 4 (numbers from Chapters 3 and 8, recomputed)
raw = pd.read_csv(DIAB, dtype=str, keep_default_na=False)
q = raw.eq('?')
print('trail, quality: rows with no "?"', int((~q.any(axis=1)).sum()), '| missing share weight, medical_specialty, payer_code',
      [round(q[c].mean() * 100, 1) for c in ['weight', 'medical_specialty', 'payer_code']])
oo = raw.assign(eid=raw.encounter_id.astype(int)).sort_values('eid')
print('trail, quality: payer_code "?" in the first', int(oo.payer_code.ne('?').values.argmax()), 'encounters by ID')
dg = raw.diag_1[raw.diag_1 != '?']
vc1 = dg.value_counts()
short = dg.str.match(r'^\d{1,2}(\.|$)')
print('trail, shape: diag_1 codes', len(vc1), '| top 50 cover', round(vc1.head(50).sum() / vc1.sum() * 100, 1), '% | short codes',
      int(short.sum()), '| codes after padding', dg.str.replace(r'^(\d{1,2})(?=\.|$)', lambda m: m.group(1).zfill(3), regex=True).nunique())
