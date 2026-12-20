"""Chapter 7. Many variables: a biological dataset. Companion script for 'Exploratory Data Analysis: Look Before You Model'.

Recomputes every number in Chapter 7 and redraws Figures 7.1 to 7.4.
Needs umap-learn for section 7.8.
Data: Breast Cancer Wisconsin (Diagnostic), UCI dataset 17, shipped with scikit-learn.
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

IMG = os.path.join(ROOT, 'images')
X, y = load_breast_cancer(return_X_y=True, as_frame=True)   # y: 0 = malignant, 1 = benign
mal = y == 0
print('shape', X.shape, 'missing', X.isna().sum().sum(), 'duplicate rows', X.duplicated().sum())

# ---------- 7.1 scale ----------
desc = X.describe().T
print('\n7.1 mean area %.1f (range %.1f to %.1f); mean smoothness %.4f (range %.4f to %.4f)' % (
    X['mean area'].mean(), X['mean area'].min(), X['mean area'].max(),
    X['mean smoothness'].mean(), X['mean smoothness'].min(), X['mean smoothness'].max()))
print('largest column mean / smallest column mean: %.0f (%s / %s)' % (
    desc['mean'].max() / desc['mean'].min(), desc['mean'].idxmax(), desc['mean'].idxmin()))
raw_pca = PCA().fit(X)
print('PCA on raw units: PC1 share %.3f; largest loadings worst area %.2f, mean area %.2f' % (
    raw_pca.explained_variance_ratio_[0], raw_pca.components_[0][list(X.columns).index('worst area')],
    raw_pca.components_[0][list(X.columns).index('mean area')]))

# ---------- 7.1 which scale: skew, scaler behaviour, downstream effect ----------
from sklearn.preprocessing import (MinMaxScaler, RobustScaler, PowerTransformer,
                                   QuantileTransformer, FunctionTransformer)
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

sk = X.skew()
print("skew>1:", (sk > 1).sum(), "skew>2:", (sk > 2).sum(), "max:", sk.idxmax(), round(sk.max(), 2))
v = X[['area error']]
print(v['area error'].quantile([.5, .99]).round(2).tolist(), v['area error'].max())
for nm, t in [("minmax", MinMaxScaler()), ("standard", StandardScaler()), ("robust", RobustScaler()),
              ("log1p+std", make_pipeline(FunctionTransformer(np.log1p), StandardScaler())),
              ("yeo-johnson", PowerTransformer())]:
    z = pd.Series(t.fit_transform(v).ravel())
    print(nm, round(z.median(), 3), round(z.quantile(.99), 3), round(z.max(), 3), round(z.skew(), 2))
lo, hi = v['area error'].quantile([.01, .99]); c = v['area error'].clip(lo, hi)
print("clip", round(lo, 2), round(hi, 2), int(((v['area error'] < lo) | (v['area error'] > hi)).sum()), round(c.skew(), 2))

cv = StratifiedKFold(5, shuffle=True, random_state=0)
prep = {"none": [], "minmax": [MinMaxScaler()], "standard": [StandardScaler()], "robust": [RobustScaler()],
        "log1p+standard": [FunctionTransformer(np.log1p), StandardScaler()],
        "yeo-johnson": [PowerTransformer()],
        "quantile-normal": [QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=0)]}  # 200: default 1,000 exceeds the training rows
for nm, steps in prep.items():
    knn = cross_val_score(make_pipeline(*steps, KNeighborsClassifier(5)), X, y, cv=cv).mean()
    lr = cross_val_score(make_pipeline(*steps, LogisticRegression(max_iter=5000)), X, y, cv=cv).mean()
    Z = make_pipeline(*steps).fit_transform(X) if steps else X.values
    ari = adjusted_rand_score(y, KMeans(2, n_init=10, random_state=0).fit_predict(Z))
    print(nm, round(knn, 3), round(lr, 3), round(ari, 3), round(PCA().fit(Z).explained_variance_ratio_[0], 3))

# repeat over 20 shuffles of the folds: is the gap between scalers more than fold noise?
rk, rl = {}, {}
for nm, steps in prep.items():
    k, l = [], []
    for s in range(20):
        cv_s = StratifiedKFold(5, shuffle=True, random_state=s)
        k.append(cross_val_score(make_pipeline(*steps, KNeighborsClassifier(5)), X, y, cv=cv_s).mean())
        l.append(cross_val_score(make_pipeline(*steps, LogisticRegression(max_iter=5000)), X, y, cv=cv_s).mean())
    rk[nm], rl[nm] = np.array(k), np.array(l)
    Z = make_pipeline(*steps).fit_transform(X) if steps else X.values
    lab = KMeans(2, n_init=10, random_state=0).fit_predict(Z)
    print('%s 20 shuffles: knn mean %.3f sd %.4f | logreg mean %.3f sd %.4f | k-means misplaced %d' % (
        nm, rk[nm].mean(), rk[nm].std(), rl[nm].mean(), rl[nm].std(), min((lab == y).sum(), (lab != y).sum())))
dl = rl['standard'] - rl['minmax']; dk = rk['minmax'] - rk['standard']
print('logreg standard minus minmax: mean %.4f, positive in %d of 20 | knn minmax minus standard: mean %.4f, positive in %d of 20' % (
    dl.mean(), (dl > 0).sum(), dk.mean(), (dk > 0).sum()))

Xtr, Xte = train_test_split(X, test_size=0.2, random_state=0, stratify=y)
T = MinMaxScaler().fit(Xtr).transform(Xte); out = (T < 0) | (T > 1)
print("held-out outside [0,1]:", out.any(axis=1).sum(), "of", len(T), "features:", out.any(axis=0).sum(), "max", round(T.max(), 2))

# ---------- 7.2 base rate ----------
print('\n7.2 malignant %d, benign %d, share malignant %.3f; always-benign accuracy %.3f' % (
    mal.sum(), (~mal).sum(), mal.mean(), (~mal).mean()))

# ---------- 7.3 effect sizes ----------
def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp
d = pd.Series({c: cohen_d(X.loc[mal, c], X.loc[~mal, c]) for c in X.columns}).sort_values()
print('\n7.3 Cohen d (malignant minus benign), largest five:', d.tail(5).round(2).to_dict())
print('smallest five:', d.head(5).round(2).to_dict())
print('|d| > 0.8: %d, |d| > 1.5: %d, |d| < 0.2: %d' % ((d.abs() > 0.8).sum(), (d.abs() > 1.5).sum(), (d.abs() < 0.2).sum()))
c = 'worst concave points'
a_, b_ = X.loc[mal, c], X.loc[~mal, c]
print('%s: malignant mean %.4f sd %.4f, benign mean %.4f sd %.4f, d %.2f' % (c, a_.mean(), a_.std(), b_.mean(), b_.std(), d[c]))

# ---------- 7.4 redundancy ----------
R = X.corr()
iu = np.triu_indices(30, 1); rv = R.values[iu]
print('\n7.4 r(mean radius, mean perimeter) %.4f, r(mean radius, mean area) %.4f' % (
    R.loc['mean radius', 'mean perimeter'], R.loc['mean radius', 'mean area']))
print('pairs %d, |r| > 0.9: %d, |r| > 0.8: %d' % (len(rv), (np.abs(rv) > 0.9).sum(), (np.abs(rv) > 0.8).sum()))
Z = linkage(squareform((1 - R.abs()).values, checks=False), 'average')
cl = fcluster(Z, 0.2, 'distance')
print('clusters at 1 - |r| = 0.2:', len(set(cl)))
for k in sorted(set(cl)):
    if (cl == k).sum() > 2:
        print('  ', list(X.columns[cl == k]))
keep = []
for col in X.columns:
    if all(abs(R.loc[col, k]) <= 0.9 for k in keep):
        keep.append(col)
print('greedy keep with |r| <= 0.9:', len(keep))

# ---------- 7.5 multiple comparisons ----------
pv = pd.Series([stats.mannwhitneyu(X.loc[mal, col], X.loc[~mal, col]).pvalue for col in X.columns], index=X.columns)
bonf = multipletests(pv, 0.05, 'bonferroni')[0]
bh = multipletests(pv, 0.05, 'fdr_bh')[0]
print('\n7.5 Mann-Whitney p < 0.05: %d; Bonferroni (p < %.5f): %d; Benjamini-Hochberg: %d' % (
    (pv < 0.05).sum(), 0.05 / 30, bonf.sum(), bh.sum()))
print('largest p-values:', pv.sort_values(ascending=False).head(5).apply(lambda v: float('%.3g' % v)).to_dict())
print('dropped by Bonferroni but kept raw:', list(pv.index[(pv < 0.05) & ~bonf]))

# ---------- 7.6 PCA ----------
Zs = StandardScaler().fit_transform(X)
pca = PCA().fit(Zs)
ev = pca.explained_variance_ratio_
print('\n7.6 PC1 %.3f PC2 %.3f together %.3f; components for 90%%: %d, for 95%%: %d' % (
    ev[0], ev[1], ev[:2].sum(), np.searchsorted(np.cumsum(ev), 0.9) + 1, np.searchsorted(np.cumsum(ev), 0.95) + 1))
L = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=['PC1', 'PC2'])
print('PC1 loadings all same sign:', (np.sign(L.PC1) == np.sign(L.PC1.iloc[0])).all(),
      'top 3:', L.PC1.abs().sort_values().tail(3).round(3).to_dict())
print('PC2 most negative:', L.PC2.sort_values().head(3).round(3).to_dict(), 'most positive:', L.PC2.sort_values().tail(3).round(3).to_dict())
S = pca.transform(Zs)[:, :2]
if S[mal.values, 0].mean() < 0:
    S[:, 0] = -S[:, 0]; L['PC1'] = -L['PC1']
print('PC1 mean malignant %.2f, benign %.2f' % (S[mal.values, 0].mean(), S[~mal.values, 0].mean()))

# ---------- 7.7 clustering as exploration ----------
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
diag = np.where(mal, 'malignant', 'benign')
print('\n7.7 k-means on standardized features')
for k in range(2, 7):
    km_k = KMeans(k, n_init=10, random_state=0).fit(Zs)
    print('  k %d: silhouette %.3f, sizes %s' % (k, silhouette_score(Zs, km_k.labels_), sorted(np.bincount(km_k.labels_).tolist(), reverse=True)))
km = KMeans(2, n_init=10, random_state=0).fit(Zs)
lab = km.labels_
if (lab[mal] == 0).mean() > 0.5:                    # name the cluster that holds most malignant tumors 1
    lab = 1 - lab
ct = pd.crosstab(pd.Series(lab, name='cluster'), pd.Series(diag, name='diagnosis'))
print(ct)
print('disagreements %d of 569 (%.1f%%); adjusted Rand index %.3f' % (
    ct.loc[0, 'malignant'] + ct.loc[1, 'benign'], 100 * (ct.loc[0, 'malignant'] + ct.loc[1, 'benign']) / 569,
    adjusted_rand_score(mal, lab)))
from sklearn.metrics import silhouette_samples
print('share of tumors with a negative silhouette: %.3f' % (silhouette_samples(Zs, lab) < 0).mean())
seeds = [KMeans(2, n_init=1, random_state=s_).fit(Zs).labels_ for s_ in range(20)]
print('k-means k = 2, lowest agreement (ARI) across 20 single-start seeds: %.3f' % min(adjusted_rand_score(seeds[0], l_) for l_ in seeds))
wa = 'worst area'
odd = mal & (lab == 0)
print('malignant in the benign-like cluster: %d, median worst area %.0f vs %.0f for the other malignant, %.0f for benign' % (
    odd.sum(), X.loc[odd, wa].median(), X.loc[mal & (lab == 1), wa].median(), X.loc[~mal, wa].median()))
for link in ['ward', 'average']:
    ag = AgglomerativeClustering(2, linkage=link).fit(Zs).labels_
    small = np.bincount(ag).min()
    print('hierarchical, %s linkage: sizes %s, ARI with diagnosis %.3f' % (
        link, sorted(np.bincount(ag).tolist(), reverse=True), adjusted_rand_score(mal, ag)))
    if link == 'average':
        idx = np.where(ag == np.argmin(np.bincount(ag)))[0]
        print('   the small cluster: rows %s, diagnosis %s, largest |z| %s' % (
            idx.tolist(), diag[idx].tolist(), np.round(np.abs(Zs[idx]).max(axis=1), 1).tolist()))

# ---------- 7.8 t-SNE ----------
from sklearn.manifold import TSNE
from scipy.spatial.distance import pdist
spread = lambda A: pdist(A).mean()
print('\n7.8 mean pairwise distance in 30-D standardized space: malignant %.2f, benign %.2f, ratio %.2f' % (
    spread(Zs[mal.values]), spread(Zs[~mal.values]), spread(Zs[mal.values]) / spread(Zs[~mal.values])))
tsne = {}
for perp in [5, 50]:
    T = TSNE(2, perplexity=perp, random_state=0, init='pca').fit_transform(Zs)
    tsne[perp] = T
    print('  perplexity %d: malignant/benign spread ratio in the map %.2f' % (perp, spread(T[mal.values]) / spread(T[~mal.values])))
T30 = TSNE(2, perplexity=30, random_state=0, init='pca').fit_transform(Zs)
print('  perplexity 30 (default): ratio %.2f' % (spread(T30[mal.values]) / spread(T30[~mal.values])))
# the map evens out density, so a class's area follows its count: repeat with 212 tumors of each class
rng_b = np.random.default_rng(0)
idx_b = np.r_[np.where(mal.values)[0], rng_b.choice(np.where(~mal.values)[0], int(mal.sum()), replace=False)]
Zb, mb = Zs[idx_b], mal.values[idx_b]
print('  balanced sample (212 of each class): 30-D ratio %.2f; map ratio at perplexity 5, 30, 50: %s' % (
    spread(Zb[mb]) / spread(Zb[~mb]),
    [round(float(spread(Tb[mb]) / spread(Tb[~mb])), 2) for Tb in
     (TSNE(2, perplexity=pp, random_state=0, init='pca').fit_transform(Zb) for pp in [5, 30, 50])]))
print('  all 569 tumors, perplexity 30, random start, seeds 0 to 2: map ratios %s' % (
    [round(float(spread(Tr[mal.values]) / spread(Tr[~mal.values])), 2) for Tr in
     (TSNE(2, perplexity=30, random_state=sd, init='random').fit_transform(Zs) for sd in range(3))]))
# UMAP beside t-SNE (umap-learn): same spread check, default 15 neighbors and two other settings
import warnings
warnings.filterwarnings('ignore')
import umap
umap15 = umap.UMAP(n_neighbors=15, random_state=0).fit_transform(Zs)
print('  UMAP (umap-learn %s), malignant/benign spread ratio in the map:' % umap.__version__)
for nn in [5, 15, 50]:
    print('    n_neighbors %d, seeds 0 to 2: %s' % (nn, [round(float(spread(U[mal.values]) / spread(U[~mal.values])), 2)
          for U in (umap.UMAP(n_neighbors=nn, random_state=sd).fit_transform(Zs) for sd in range(3))]))
maxz = np.abs(Zs).max(axis=1)
print('  rows with the largest |z|:', np.argsort(-maxz)[:5].tolist(), np.round(np.sort(maxz)[::-1][:5], 1).tolist(),
      'malignant:', mal.values[np.argsort(-maxz)[:5]].tolist())

# ---------- 7.9 leakage ----------
rng = np.random.default_rng(1)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
Xn = np.hstack([X.values, rng.normal(size=(569, 1000))])
leak, clean = [], []
for i in range(50):
    yp = rng.permutation(y.values)
    sel = SelectKBest(f_classif, k=10).fit(Xn, yp).get_support()
    leak.append(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                                Xn[:, sel], yp, cv=cv, scoring='roc_auc').mean())
    clean.append(cross_val_score(make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression(max_iter=1000)),
                                 Xn, yp, cv=cv, scoring='roc_auc').mean())
print('\n7.9 shuffled labels, 1,030 columns, pick 10: selection outside CV AUC %.3f, inside CV AUC %.3f (50 shuffles)' % (
    np.mean(leak), np.mean(clean)))

leak30, clean30 = [], []
for i in range(50):                                   # same test with only the 30 real columns
    yp = rng.permutation(y.values)
    sel = SelectKBest(f_classif, k=10).fit(X.values, yp).get_support()
    leak30.append(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                                  X.values[:, sel], yp, cv=cv, scoring='roc_auc').mean())
    clean30.append(cross_val_score(make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression(max_iter=1000)),
                                   X.values, yp, cv=cv, scoring='roc_auc').mean())
print('shuffled labels, 30 real columns only: outside CV AUC %.3f, inside CV AUC %.3f' % (np.mean(leak30), np.mean(clean30)))

# ---------- 7.10 label quality: out-of-fold probability of the recorded label ----------
from sklearn.model_selection import cross_val_predict
lq = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
P = cross_val_predict(lq, X, y, cv=cv, method='predict_proba')
p_given = P[np.arange(len(y)), y.values]
for t in [0.5, 0.1]:
    f = p_given < t
    print('\n7.10 out-of-fold P(recorded label) < %.2f: %d tumors (%d labeled malignant, %d benign)' % (
        t, f.sum(), (f & mal.values).sum(), (f & ~mal.values).sum()))
flag = np.where(p_given < 0.1)[0]
print('  flagged rows', flag.tolist(), 'P(recorded label)', p_given[flag].round(3).tolist(),
      'worst area', X['worst area'].values[flag].tolist(), '| median worst area malignant %.0f, benign %.0f' % (
      X.loc[mal, 'worst area'].median(), X.loc[~mal, 'worst area'].median()))
print('  flagged rows in the benign-like k-means cluster (the 36 small malignant):', int(odd.values[flag].sum()), 'of', len(flag))
thr = np.array([P[y.values == k, k].mean() for k in (0, 1)])
oth = 1 - y.values
cl = (P[np.arange(len(y)), oth] >= thr[oth])
print('  confident-learning thresholds (mean self-confidence per class) malignant %.3f, benign %.3f; flagged %d, rows %s' % (
    thr[0], thr[1], cl.sum(), np.where(cl)[0].tolist()))
for sd in range(1, 5):
    Ps = cross_val_predict(lq, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=sd), method='predict_proba')
    print('  fold seed %d: rows with P(recorded label) < 0.1: %s' % (sd, np.where(Ps[np.arange(len(y)), y.values] < 0.1)[0].tolist()))

try:
    import cleanlab
    from cleanlab.filter import find_label_issues
    for how in ['prune_by_noise_rate', 'both', 'confident_learning']:
        iss = find_label_issues(y.values, P, filter_by=how, return_indices_ranked_by='self_confidence')
        print('  cleanlab %s, filter_by=%s: %d flagged, rows %s' % (cleanlab.__version__, how, len(iss), iss.tolist()))
except ImportError:
    print('  cleanlab not installed; skip')

# ---------- figures ----------
sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT
import matplotlib.pyplot as plt
from bookstyle import INK, MUTED
apply()


def finish_tall(fig, title, subtitle, path):
    # same look as bookstyle.finish, with title spacing scaled for a tall figure
    h = fig.get_figheight()
    t, s_, top = 1 - 0.115 / h, 1 - 0.39 / h, 1 - 0.62 / h
    fig.text(0.075, t, title, ha='left', va='top', fontsize=14, fontweight='bold', color=INK)
    fig.text(0.075, s_, subtitle, ha='left', va='top', fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path)
    plt.close(fig)

# Figure 7.1: effect size dot plot
fig, ax = new_fig(h=7.2)
pos = np.arange(len(d))
colors = [BLUE if abs(v) > 0.8 else GREY for v in d.values]
ax.hlines(pos, 0, d.values, color=LIGHT, lw=1.2)
ax.scatter(d.values, pos, color=colors, s=34, zorder=3)
ax.set_yticks(pos); ax.set_yticklabels(d.index, fontsize=8.5)
ax.axvline(0, color='#8a8a8a', lw=0.8)
ax.axvline(0.8, color=ORANGE, lw=1, ls='--')
ax.text(0.83, 1.0, 'd = 0.8', color=ORANGE, fontsize=9, va='bottom')
ax.set_xlabel("Cohen's d, malignant minus benign (pooled SD units)")
ax.set_ylim(-0.8, len(d) - 0.2); ax.grid(axis='y', visible=False)
finish_tall(fig, title='Twenty of thirty features separate the classes',
       subtitle='Breast Cancer Wisconsin (Diagnostic), 569 tumors, effect size per feature',
       path=f'{IMG}/ch07_fig_01.png')

# Figure 7.2: clustered correlation heatmap
order = leaves_list(Z)
Ro = R.iloc[order, order]
fig, ax = new_fig(h=6.9)
im = ax.imshow(Ro.values, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
ax.set_xticks(range(30)); ax.set_yticks(range(30))
ax.set_xticklabels(Ro.columns, rotation=90, fontsize=6.8); ax.set_yticklabels(Ro.index, fontsize=6.8)
ax.grid(False)
for s_ in ax.spines.values():
    s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('Pearson r'); cb.outline.set_visible(False)
finish_tall(fig, title='Thirty columns, far fewer ideas',
       subtitle='Breast Cancer Wisconsin, correlation matrix ordered by clustering on 1 - |r|',
       path=f'{IMG}/ch07_fig_02.png')

# Figure 7.3: PCA scatter
fig, ax = new_fig(h=4.8)
ax.scatter(S[~mal.values, 0], S[~mal.values, 1], s=12, color=BLUE, alpha=0.6, label='Benign (357)', lw=0)
ax.scatter(S[mal.values, 0], S[mal.values, 1], s=12, color=ORANGE, alpha=0.6, label='Malignant (212)', lw=0)
ax.set_xlabel('PC1, %.0f%% of variance (overall size and concavity)' % (100 * ev[0]))
ax.set_ylabel('PC2, %.0f%% of variance' % (100 * ev[1]))
ax.legend(loc='upper right', markerscale=2)
finish(fig, ax, title='One direction does most of the separating',
       subtitle='Breast Cancer Wisconsin, first two principal components of the standardized features',
       path=f'{IMG}/ch07_fig_03.png')

# Figure 7.4: t-SNE at two perplexities, and UMAP
fig, axes = new_fig(1, 3, w=6.9, h=3.6)
maps = [(tsne[5], 't-SNE, perplexity 5'), (tsne[50], 't-SNE, perplexity 50'), (umap15, 'UMAP, 15 neighbors')]
for ax, (T, ttl) in zip(axes, maps):
    ax.scatter(T[~mal.values, 0], T[~mal.values, 1], s=7, color=BLUE, alpha=0.6, lw=0, label='Benign')
    ax.scatter(T[mal.values, 0], T[mal.values, 1], s=7, color=ORANGE, alpha=0.6, lw=0, label='Malignant')
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(ttl, fontsize=9.5, loc='left', color='#1b1b1b')
    ax.set_xlabel('map axis 1 (no unit)', fontsize=8.5); ax.set_ylabel('map axis 2 (no unit)', fontsize=8.5)
axes[2].legend(loc='lower right', bbox_to_anchor=(1.03, 1.08), ncol=2, markerscale=2.5, fontsize=8.5, handletextpad=0.2, columnspacing=0.8)
finish(fig, axes[0], title='Same tumors, same data, three different maps',
       subtitle='Breast Cancer Wisconsin, t-SNE and UMAP of the 30 standardized features',
       path=f'{IMG}/ch07_fig_04.png')
print('\nfigures written')

# ---------- extra checks quoted in the text ----------
from sklearn.metrics import roc_auc_score
auc = pd.Series({col: roc_auc_score(mal.astype(int), X[col]) for col in X.columns}).sort_values(ascending=False)
print('\nrank-based effect (AUC), top 8:', auc.head(8).round(3).to_dict())
top_d = list(d.sort_values(ascending=False).index[:8])
print('top 8 by d:', top_d)
print('in both top-8 lists: %d; only by d: %s; only by rank: %s' % (
    len(set(top_d) & set(auc.index[:8])), sorted(set(top_d) - set(auc.index[:8])), sorted(set(auc.index[:8]) - set(top_d))))
print('Spearman r(mean radius, mean area) %.4f' % X['mean radius'].corr(X['mean area'], method='spearman'))
se = 'symmetry error'
print('symmetry error: mean mal %.4f ben %.4f | median mal %.4f ben %.4f | sd mal %.4f ben %.4f | P(mal > ben) %.3f' % (
    X.loc[mal, se].mean(), X.loc[~mal, se].mean(), X.loc[mal, se].median(), X.loc[~mal, se].median(),
    X.loc[mal, se].std(), X.loc[~mal, se].std(), auc[se]))

# ---------- 7.11 rows odd only in combination ----------
from scipy.stats import chi2
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.ensemble import IsolationForest
cut = chi2.ppf(0.999, 30)
d2 = EmpiricalCovariance().fit(Zs).mahalanobis(Zs)
big = d2 > cut
one = (np.abs(Zs) > 3).any(axis=1)
iso = IsolationForest(random_state=0).fit(Zs).predict(Zs) == -1
print('\n7.11 chi-square 99.9%% cut %.1f (D = %.1f) | rows with some |z| > 3: %d | Mahalanobis flags %d, of which %d with no |z| > 3 %s'
      % (cut, np.sqrt(cut), one.sum(), big.sum(), (big & ~one).sum(), np.where(big & ~one)[0].tolist()))
print('     isolation forest flags %d, %d of them among the Mahalanobis flags' % (iso.sum(), (iso & big).sum()))
iw, ip = list(X.columns).index('worst radius'), list(X.columns).index('worst perimeter')
print('     tumor 28: worst radius z %.2f, worst perimeter z %.2f, r between them %.3f' % (
    Zs[28, iw], Zs[28, ip], X['worst radius'].corr(X['worst perimeter'])))
print('     label-review tumors 40, 73, 297: D =', np.sqrt(d2[[40, 73, 297]]).round(1).tolist())
rob = MinCovDet(random_state=0).fit(Zs).mahalanobis(Zs) > cut
print('     MinCovDet flags %d, of them malignant %d of %d' % (rob.sum(), (rob & mal).sum(), mal.sum()))
