"""Chapter 8. Beyond numbers: categories, text and places.
Companion code for 'Exploratory Data Analysis: Look Before You Model'. Recomputes every number in Chapter 8
and redraws Figures 8.1 to 8.4.
Data: UCI dataset 296 (diabetic_data.csv), UCI dataset 228 (SMSSpamCollection),
OpenFlights airports.dat and routes.dat (saved as of_airports.dat, of_routes.dat)."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import csv
import re
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
R_EARTH = 6371.0088   # mean Earth radius, km


def haversine(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))


# ======================================================== 8.1 diag_1: cardinality
d = pd.read_csv(DATA + 'diabetic_data.csv', dtype=str)
print('diabetes rows, cols', d.shape)
s = d['diag_1']
print('diag_1 distinct values incl ?', s.nunique(), '| coded ? (missing)', int((s == '?').sum()))
vc = s[s != '?'].value_counts()
n = int(vc.sum())
print('distinct codes', len(vc), '| encounters with a code', n)
print('top 10 codes'); print(vc.head(10).to_string())
for k in [10, 20, 50, 100, 200]:
    print(f'top {k} codes cover {vc.head(k).sum() / n:.4f}')
k90 = int((vc.cumsum() / n < 0.90).sum()) + 1
print('codes needed for 90% coverage', k90)
print('codes seen once', int((vc == 1).sum()), '| codes under 10 rows', int((vc < 10).sum()),
      'holding', int(vc[vc < 10].sum()), f'rows ({vc[vc < 10].sum() / n:.4f})')

# readmission within 30 days by code size (funnel)
early = d['readmitted'] == '<30'
print('overall <30 rate', round(early.mean(), 4), '| readmitted counts', d.readmitted.value_counts().to_dict())
g = pd.DataFrame({'c': s, 'r': early})[s != '?'].groupby('c').r.agg(['size', 'mean'])
for lo, hi in [(1, 9), (10, 99), (100, 999), (1000, 10 ** 7)]:
    x = g[(g['size'] >= lo) & (g['size'] <= hi)]
    print(f'codes with {lo}-{hi} rows: {len(x)} codes, {int(x["size"].sum())} rows, '
          f'<30 rate min {x["mean"].min():.3f} max {x["mean"].max():.3f}, '
          f'at 0%: {int((x["mean"] == 0).sum())}, at 100%: {int((x["mean"] == 1).sum())}')
print('top three codes <30 rate', g.sort_values('size', ascending=False).head(3)['mean'].round(3).to_dict())

# ======================================================== 8.2 format validity: lost zeros, V and E codes
pat = r'^(\d{3}(\.\d{1,2})?|V\d{2}(\.\d{1,2})?|E\d{3}(\.\d)?)$'
bad = s[(s != '?') & ~s.str.match(pat)]
print('codes that break the ICD-9 pattern', len(bad), 'rows in', bad.nunique(), 'levels')
print('their lengths', bad.str.len().value_counts().to_dict())
print('most common short codes', bad.value_counts().head(5).to_dict())
print('raw codes that start with 0', int(s.str.match(r'^0').sum()))
fixed = s.where(~s.str.match(r'^\d{1,2}(\.\d+)?$'), s.str.split('.').str[0].str.zfill(3) +
                s.str.extract(r'(\.\d+)$')[0].fillna(''))
print('after zero padding: distinct codes', fixed[fixed != '?'].nunique(),
      '| still breaking the pattern', int(((fixed != '?') & ~fixed.str.match(pat)).sum()))
for c in ['diag_1', 'diag_2', 'diag_3']:
    v = d[c]
    print(c, 'distinct', v.nunique(), '| ?', int((v == '?').sum()), '| V rows', int(v.str.startswith('V').sum()),
          '| E rows', int(v.str.startswith('E').sum()))
vv = s[s.str.startswith('V')]
print('diag_1 V codes', vv.nunique(), 'levels', len(vv), 'rows; top', vv.value_counts().head(3).to_dict())
print('diag_1 E codes', s[s.str.startswith('E')].value_counts().to_dict())
ve = {c: int(d[c].str[0].isin(['V', 'E']).sum()) for c in ['diag_1', 'diag_2', 'diag_3']}
print('V or E rows lost by a numeric conversion: diag_1', ve['diag_1'], '| diag_2 + diag_3', ve['diag_2'] + ve['diag_3'])
print('distinct patients', d.patient_nbr.nunique())
print("float('V57') fails:", end=' ')
try:
    float('V57')
except ValueError as e:
    print('ValueError')


# ======================================================== 8.3 grouping by code family (Strack et al. 2014)
def strack_group(code):
    if code == '?':
        return 'Missing'
    if code[0] in 'VE':
        return 'Other'
    x = float(code)
    if 250 <= x < 251:
        return 'Diabetes'
    if 390 <= x <= 459 or int(x) == 785:
        return 'Circulatory'
    if 460 <= x <= 519 or int(x) == 786:
        return 'Respiratory'
    if 520 <= x <= 579 or int(x) == 787:
        return 'Digestive'
    if 800 <= x <= 999:
        return 'Injury'
    if 710 <= x <= 739:
        return 'Musculoskeletal'
    if 580 <= x <= 629 or int(x) == 788:
        return 'Genitourinary'
    if 140 <= x <= 239:
        return 'Neoplasms'
    return 'Other'


grp = fixed.map(strack_group)
gs = grp[grp != 'Missing'].value_counts(normalize=True)
print('Strack groups, share of encounters with a code:'); print(gs.round(4).to_string())
gr = pd.DataFrame({'g': grp, 'r': early})[grp != 'Missing'].groupby('g').r.agg(['size', 'mean']).round(4)
print(gr.sort_values('size', ascending=False).to_string())
# the paper's denominator: first encounter per patient, expired and hospice discharges removed
fe = (d.assign(eid=d.encounter_id.astype(int), g=grp)
      [~d.discharge_disposition_id.isin(['11', '13', '14', '19', '20', '21'])]
      .sort_values('eid').drop_duplicates('patient_nbr'))
print('first encounter per patient:', len(fe), 'rows | circulatory share', round((fe.g == 'Circulatory').mean(), 4))
fam3 = fixed[fixed != '?'].str.split('.').str[0]
print('three-character families', fam3.nunique(), '| top', fam3.value_counts().head(3).to_dict())
print('250.xx codes', s[s.str.startswith('250')].nunique(), 'levels,', int(s.str.startswith('250').sum()), 'rows')

# the string-comparison trap: '38' >= '320' and '38' <= '389' as strings
raw_num = s[(s != '?') & ~s.str[0].isin(['V', 'E'])]
as_str = raw_num.str.split('.').str[0]
in_nervous_str = (as_str >= '320') & (as_str <= '389')
in_nervous_num = as_str.astype(int).between(320, 389)
wrong = in_nervous_str & ~in_nervous_num
print('string comparison puts', int(wrong.sum()), 'rows into 320-389 that are not there;',
      wrong[wrong].index.map(lambda i: s[i]).value_counts().head(3).to_dict())
inj_str = (as_str >= '800') & (as_str <= '999')
inj_num = as_str.astype(int).between(800, 999)
print('string comparison adds', int((inj_str & ~inj_num).sum()), 'rows to injury 800-999;',
      'misses', int((~inj_str & inj_num).sum()))
chap_str_wrong = 0
bins = [0, 140, 240, 280, 290, 320, 390, 460, 520, 580, 630, 680, 710, 740, 760, 780, 800, 1000]
lab = list(range(len(bins) - 1))
num_ch = pd.cut(as_str.astype(int), bins, right=False, labels=lab)
str_edges = [f'{b:03d}' for b in bins[:-1]]
str_ch = as_str.map(lambda t: max(i for i, e in enumerate(str_edges) if t >= e))
print('rows placed in the wrong ICD-9 chapter by string comparison', int((num_ch.astype(int) != str_ch).sum()))

# ======================================================== 8.4 and 8.5 text: count before you read, then duplicates
path = DATA + 'SMSSpamCollection'
with open(path, encoding='utf-8') as f:
    lines = [ln for ln in f.read().split('\n') if ln]
print('SMS lines in file', len(lines), '| tabs per line', Counter(ln.count('\t') for ln in lines))
naive = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'])
sms = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'], quoting=csv.QUOTE_NONE)
print('default read', naive.shape, naive.label.value_counts().to_dict())
print('QUOTE_NONE read', sms.shape, sms.label.value_counts().to_dict())
m = naive[naive.text.str.contains('\n')]
print('messages swallowed into one cell by the default read', int(m.text.str.count('\n').sum()), '| merged cell length', m.text.str.len().tolist())
print('texts that start with a double quote', int(sms.text.str.startswith('"').sum()))
print('spam share', round((sms.label == 'spam').mean(), 4))
dup = sms.text.duplicated()
print('duplicated texts', int(dup.sum()), sms[dup].label.value_counts().to_dict(),
      '| distinct texts', sms.text.nunique(), '| conflicting labels', int((sms.groupby('text').label.nunique() > 1).sum()))
for c in ['ham', 'spam']:
    x = sms[sms.label == c]
    print(f'{c}: {len(x)} messages, {int(x.text.duplicated().sum())} repeats ({x.text.duplicated().mean():.3f})')
print('most repeated', sms.text.value_counts().head(3).to_dict())
u = sms.drop_duplicates('text').copy()
print('after dedup', len(u), u.label.value_counts().to_dict(), 'spam share', round((u.label == 'spam').mean(), 4))
u['norm'] = (u.text.str.lower().str.replace(r'\d', '0', regex=True)
             .str.replace(r'[^a-z0 ]', ' ', regex=True).str.split().str.join(' '))
extra = u.groupby('label').size() - u.groupby('label').norm.nunique()
print('near-duplicates (same after lower case, digits masked, punctuation dropped):',
      len(u) - u.norm.nunique(), extra.to_dict(), '| groups left', u.norm.nunique())
big = u.groupby('norm').size().sort_values(ascending=False)
print('largest near-duplicate family size', int(big.iloc[0]))

# 8.5 reworded duplicates: sentence embeddings (sentence-transformers, all-MiniLM-L6-v2)
try:
    from sentence_transformers import SentenceTransformer
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = SentenceTransformer('all-MiniLM-L6-v2').encode(u.text.tolist(), normalize_embeddings=True)
    S = E @ E.T
    np.fill_diagonal(S, 0)
    key = u.norm.values
    for th in [0.95, 0.9, 0.85]:
        i_, j_ = np.nonzero(np.triu(S > th))
        print(f'embedding pairs above {th}:', len(i_), '| with different normalized keys', int((key[i_] != key[j_]).sum()),
              '| pairs across labels', int((u.label.values[i_] != u.label.values[j_]).sum()))
    i_, j_ = np.nonzero(np.triu(S > 0.9))
    n_ = len(u)
    kid = pd.Series(key).astype('category').cat.codes.values
    first_ = pd.Series(np.arange(n_)).groupby(kid).transform('min').values
    g_ = coo_matrix((np.ones(len(i_) + n_), (np.r_[i_, np.arange(n_)], np.r_[j_, first_])), shape=(n_, n_))
    k_, lab_ = connected_components(g_, directed=False)
    sizes = pd.Series(lab_).value_counts()
    mixed = pd.DataFrame({'g': lab_, 'l': u.label.values}).groupby('g').l.nunique().gt(1).sum()
    print('groups: normalized key', u.norm.nunique(), '| key plus embedding links above 0.9', k_,
          '| largest', int(sizes.iloc[0]), u.label.values[lab_ == sizes.index[0]][0], '| groups mixing labels', int(mixed))
    print('largest group starts:', u.text.values[lab_ == sizes.index[0]][0][:60])
    tx = u.text.tolist()
    for a_, b_ in [("Sorry, I'll call later in meeting.", "Sorry,in meeting I'll call later"),
                   ('This phone has the weirdest auto correct.', 'Stupid auto correct on my phone')]:
        print(f'cosine "{a_}" / "{b_}":', round(float(S[tx.index(a_), tx.index(b_)]), 3))
except ImportError:
    print('sentence-transformers not installed; skip the embedding check')

# ======================================================== 8.6 length and character patterns
u['chars'] = u.text.str.len()
u['words'] = u.text.str.split().str.len()
print(u.groupby('label')[['chars', 'words']].describe().round(1).T.to_string())
sp = u[u.label == 'spam'].chars
hm = u[u.label == 'ham'].chars
print(f'spam at or under 160 chars {(sp <= 160).mean():.3f}; spam 120 to 160 {(sp.between(120, 160)).mean():.3f}; '
      f'ham over 160 {(hm > 160).mean():.3f} ({int((hm > 160).sum())})')
flags = {'any digit': r'\d', 'run of 5+ digits': r'\d{5,}', 'pound sign': '£',
         'web address': r'http|www\.', 'exclamation mark': '!', 'word of 3+ capitals': r'\b[A-Z]{3,}\b'}
for k, p in flags.items():
    sh = u.groupby('label').text.apply(lambda t: t.str.contains(p, regex=True).mean()).round(3)
    print(f'{k}: ham {sh["ham"]}, spam {sh["spam"]}')
c1 = u.text.str.contains('[\x80-\x9f]', regex=True)
print('messages with C1 control characters (Windows-1252 bytes)', int(c1.sum()), u[c1].label.value_counts().to_dict())
ph = u.text.str.contains(r'\b0\d{9,10}\b', regex=True)
print('messages with a phone-like number', u[ph].label.value_counts().to_dict())
mob = u.text.str.contains(r'\b07\d{9}\b', regex=True)
print('of which UK-style mobile numbers (07 + 9 digits)', u[mob].label.value_counts().to_dict())

# ======================================================== 8.7 distinctive tokens
tok = u.text.str.lower().str.findall(r"[a-z0-9£$']+")
cnt = {'ham': Counter(), 'spam': Counter()}
for lab_, t in zip(u.label, tok):
    cnt[lab_].update(t)
allc = cnt['ham'] + cnt['spam']
V = len(allc)
Nh, Ns = sum(cnt['ham'].values()), sum(cnt['spam'].values())
print('tokens', Nh + Ns, '| vocabulary', V, '| seen once', sum(1 for v in allc.values() if v == 1),
      '| ham tokens', Nh, 'spam tokens', Ns, '| vocab ham', len(cnt['ham']), 'spam', len(cnt['spam']))
L = pd.DataFrame({'w': list(allc)})
L['spam'] = L.w.map(cnt['spam']).astype(int)
L['ham'] = L.w.map(cnt['ham']).astype(int)
L['lr'] = np.log((L.spam + 1) / (Ns + V)) - np.log((L.ham + 1) / (Nh + V))
L = L[L.spam + L.ham >= 20]
print('top spam tokens'); print(L.nlargest(10, 'lr').round(2).to_string(index=False))
print('top ham tokens'); print(L.nsmallest(10, 'lr').round(2).to_string(index=False))
ph_ = u.text.str.contains('&lt;#&gt;', regex=False)
print('messages with the &lt;#&gt; placeholder', u[ph_].label.value_counts().to_dict())

# ======================================================== 8.8 places: coordinates and altitude
cols = ['id', 'name', 'city', 'country', 'iata', 'icao', 'lat', 'lon', 'alt',
        'tz', 'dst', 'tzdb', 'type', 'source']
ap = pd.read_csv(DATA + 'of_airports.dat', header=None, names=cols, na_values='\\N', keep_default_na=False)
print('airports', ap.shape, '| ids unique', ap.id.is_unique, '| countries', ap.country.nunique())
print('lat range', ap.lat.min(), ap.lat.max(), '| lon range', round(ap.lon.min(), 2), round(ap.lon.max(), 2))
print('outside +-90 / +-180', int(((ap.lat.abs() > 90) | (ap.lon.abs() > 180)).sum()))
print('at (0, 0)', ap[(ap.lat == 0) & (ap.lon == 0)][['name', 'city', 'country', 'alt']].to_dict('records'))
print('at the South Pole', ap[ap.lat <= -89.9][['name', 'lat', 'lon']].to_dict('records'))
print('duplicate coordinate pairs', int(ap.duplicated(['lat', 'lon']).sum()))
print('missing: iata', int(ap.iata.isna().sum()), 'tz', int(ap.tz.isna().sum()), 'tzdb', int(ap.tzdb.isna().sum()))
print('altitude ft: median', ap.alt.median(), 'max', ap.alt.max(), f'= {ap.alt.max() * 0.3048:.0f} m',
      ap.loc[ap.alt.idxmax(), 'name'], '| min', ap.alt.min(), f'= {ap.alt.min() * 0.3048:.0f} m',
      ap.loc[ap.alt.idxmin(), 'name'])
print('altitude exactly 0', int((ap.alt == 0).sum()), '| below 0', int((ap.alt < 0).sum()),
      '| above 10,000 ft', int((ap.alt > 10000).sum()))
print('airports per country, top 5', ap.country.value_counts().head(5).to_dict())

# time zone against longitude: solar offset lon/15 hours
a = ap.dropna(subset=['tz']).copy()
a['off'] = ((a.lon / 15 - a.tz + 12) % 24 - 12).abs()
print('airports with a tz', len(a), '| more than 2 h off', int((a.off > 2).sum()), '| more than 3 h off', int((a.off > 3).sum()))
flag = a[a.off > 3].sort_values('off', ascending=False)
print(flag[['id', 'name', 'city', 'country', 'lat', 'lon', 'tz', 'tzdb']].to_string())
antarctic = flag.tzdb.eq('Antarctica/South_Pole')
mismerge_ids = [11100, 13097, 13257, 8816, 12931, 8577, 10173]   # name and coordinates from one place, city and country from another
tz_ids = [12469, 11312, 7909, 13683]                              # coordinates fit the country, the tz value does not
print('of the flagged: Antarctic stations on a South Pole clock', int(antarctic.sum()),
      '| name and coordinates disagree with city and country', int(flag.id.isin(mismerge_ids).sum()),
      '| tz value wrong', int(flag.id.isin(tz_ids).sum()))

# ======================================================== 8.9 distance on a sphere
rc = ['airline', 'airline_id', 'src', 'src_id', 'dst', 'dst_id', 'codeshare', 'stops', 'equip']
r = pd.read_csv(DATA + 'of_routes.dat', header=None, names=rc, na_values='\\N', keep_default_na=False)
ends = ap[['id', 'lat', 'lon', 'country', 'name', 'city']]
m = (r.merge(ends.add_prefix('s_'), left_on='src_id', right_on='s_id')
      .merge(ends.add_prefix('d_'), left_on='dst_id', right_on='d_id'))
print('routes', len(r), '| with both airport ids found', len(m))
m['km'] = haversine(m.s_lat, m.s_lon, m.d_lat, m.d_lon)
m['deg'] = np.hypot(m.d_lat - m.s_lat, m.d_lon - m.s_lon)
print(f'route length: median {m.km.median():,.0f} km, mean {m.km.mean():,.0f} km, '
      f'under 1,000 km {(m.km < 1000).mean():.3f}, over 5,000 km {(m.km > 5000).mean():.3f}, '
      f'90th pct {m.km.quantile(0.9):,.0f}, max {m.km.max():,.0f}')
print('Pearson r(degrees, km)', round(np.corrcoef(m.deg, m.km)[0, 1], 3),
      '| Spearman', round(m[['deg', 'km']].corr('spearman').iloc[0, 1], 3))
for lat in [0, 30, 60]:
    print(f'one degree of longitude at {lat} deg: {2 * np.pi * R_EARTH / 360 * np.cos(np.radians(lat)):.1f} km')
anti = (m.d_lon - m.s_lon).abs() > 180
print('routes that cross the 180th meridian', int(anti.sum()))
ex = m[anti].nsmallest(1, 'km').iloc[0]
print('shortest of them', ex.src, ex.dst, ex.s_name, '-', ex.d_name, f'{ex.km:.0f} km', f'{ex.deg:.1f} "degrees"')
print('self-loops (same airport both ends)', int((m.src_id == m.dst_id).sum()))
dom = m[m.s_country == m.d_country]
print('domestic share', round(len(dom) / len(m), 3))
print('longest domestic routes'); print(dom.nlargest(6, 'km')[['src', 'dst', 's_country', 's_city', 'd_city', 'km']].round(0).to_string())
for i in [5613, 8782]:
    row = ap[ap.id == i].iloc[0]
    print(f'airport {i}: name "{row["name"]}", city {row.city}, country {row.country}, ICAO {row.icao}, lat {row.lat:.2f}, lon {row.lon:.2f}')
print('routes over 15,000 km', int((m.km > 15000).sum()))
print('longest international route', round(m[m.s_country != m.d_country].km.max()), 'km')
print('more than 2 h off, by tz database name', a[a.off > 2].tzdb.value_counts().head(3).to_dict(),
      '| in China', int((a[a.off > 2].country == 'China').sum()))

# ======================================================== Figure 8.1: coverage and the funnel
apply()
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.2)
cov = (vc.cumsum() / n).values
a1.plot(np.arange(1, len(cov) + 1), cov * 100, color=BLUE)
a1.set_xscale('log')
for k in [10, 50, 200]:
    a1.plot(k, cov[k - 1] * 100, 'o', color=ORANGE, ms=6)
    a1.annotate(f'top {k}: {cov[k - 1] * 100:.0f}%', (k, cov[k - 1] * 100), xytext=(6, -14),
                textcoords='offset points', fontsize=9, color='#1b1b1b')
a1.set_xlabel('Number of codes (most common first)')
a1.set_ylabel('Encounters covered (%)')
a1.set_ylim(0, 103)
gg = g.copy()
rng = np.random.default_rng(0)
jit = gg['size'] * np.exp(rng.uniform(-0.12, 0.12, len(gg)))
small = gg['size'] < 10
a2.scatter(jit[~small], gg['mean'][~small] * 100, s=10, color=BLUE, alpha=0.6, lw=0)
a2.scatter(jit[small], gg['mean'][small] * 100, s=10, color=ORANGE, alpha=0.6, lw=0)
a2.axhline(early.mean() * 100, color=GREY, lw=1.2, ls='--')
a2.text(2500, 27, 'all codes:\n11.2%', fontsize=9, color=GREY, ha='center')
a2.set_xscale('log')
a2.set_xlabel('Encounters with the code (log)')
a2.set_ylabel('Readmitted within 30 days (%)')
a2.text(1.2, 88, 'codes with\nunder 10 rows', fontsize=9, color=ORANGE, va='top')
fig.subplots_adjust(wspace=0.35)
finish(fig, a1, title='Fifty codes cover 72%; rare codes give wild rates',
       subtitle='Diabetes encounters, diag_1 · coverage of 716 codes (left), rate per code (right)',
       path=IMG + 'ch08_fig_01.png')

# ======================================================== Figure 8.2: SMS length by class
apply()
fig, axes = new_fig(2, 1, h=4.6, sharex=True)
bins = np.arange(0, 330, 10)
for ax_, (lab_, col) in zip(axes, [('ham', BLUE), ('spam', ORANGE)]):
    v = u.loc[u.label == lab_, 'chars']
    ax_.hist(v.clip(upper=325), bins=bins, histtype='stepfilled', color=col, alpha=0.9)
    ax_.axvline(160, color=GREY, ls='--', lw=1.2)
    ax_.text(0.99, 0.9, f'{lab_}: {len(v):,} distinct messages\nmedian {v.median():.0f} characters',
             transform=ax_.transAxes, ha='right', va='top', fontsize=9.5, color='#1b1b1b')
    ax_.set_ylabel('Messages')
axes[0].text(163, axes[0].get_ylim()[1] * 0.5, '160: one text\nmessage', fontsize=9, color=GREY, va='center')
axes[-1].set_xlabel('Length in characters (longer than 320 shown at 320)')
finish(fig, axes[0], title='Spam fills the message; ham stays short',
       subtitle='SMS Spam Collection, duplicates removed · characters per message by class',
       path=IMG + 'ch08_fig_02.png')

# ======================================================== Figure 8.3: the airport map
apply()
fig, ax = new_fig(h=4.3)
ax.scatter(ap.lon, ap.lat, s=1.5, color=BLUE, alpha=0.5, lw=0)
bad_ids = mismerge_ids + [5613, 8782, 9766]
b = ap[ap.id.isin(bad_ids)]
ax.scatter(b.lon, b.lat, s=28, facecolor='none', edgecolor=ORANGE, lw=1.6)
where = {5613: ('filed under Zambia', (-178, 5)), 8782: ('filed under Russia', (95, -72)),
         9766: ('(0, 0)', (8, -20))}
for _, row in ap[ap.id.isin([5613, 8782, 9766])].iterrows():
    lbl, xy = where[row.id]
    ax.annotate(lbl, (row.lon, row.lat), xytext=xy, textcoords='data', fontsize=9, color=ORANGE,
                ha='left', arrowprops=dict(arrowstyle='-', color=ORANGE, lw=0.8))
ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
ax.set_xlabel('Longitude (degrees)'); ax.set_ylabel('Latitude (degrees)')
ax.set_aspect('equal')
finish(fig, ax, title='A plain scatter is already a map, and shows misfiled points',
       subtitle='OpenFlights, 7,698 airports · orange rings: records flagged in sections 8.8 and 8.9',
       path=IMG + 'ch08_fig_03.png')

# ======================================================== Figure 8.4: degrees against kilometers
apply()
fig, ax = new_fig(h=4.4)
samp = m[~anti].sample(8000, random_state=1)
ax.scatter(samp.deg, samp.km, s=3, color=BLUE, alpha=0.35, lw=0, label='a sample of 8,000 routes')
ax.scatter(m[anti].deg, m[anti].km, s=6, color=ORANGE, alpha=0.7, lw=0, label=f'{int(anti.sum())} routes across the 180th meridian')
ax.set_xlabel('Straight-line distance in degrees, √(Δlat² + Δlon²)')
ax.set_ylabel('Great-circle distance (km)')
ax.set_xlim(0, 370); ax.set_ylim(0, 17500)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:,.0f}'))
ax.legend(loc='upper left', fontsize=9, markerscale=3)
finish(fig, ax, title='Degrees are not distance',
       subtitle='OpenFlights routes · flat distance in degrees against haversine kilometers',
       path=IMG + 'ch08_fig_04.png')
print('figures written')
