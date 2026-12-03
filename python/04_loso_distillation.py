import sys, json, warnings, itertools
import numpy as np, pandas as pd, scipy.stats as stats
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_recall_fscore_support, confusion_matrix)
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')

df = pd.read_csv(sys.argv[1]); out = sys.argv[2]
DYN = ['mean_velocity', 'max_velocity', 'var_velocity', 'fixation_ratio', 'saccade_ratio',
       'blink_frames', 'dispersion_x', 'dispersion_y', 'dispersion_z']
STAT = ['Fatigue', 'Experience_VR', 'age', 'sexe']

for c in []:  
    df[c] = df.groupby('Participant_ID')[c].transform(lambda x: (x - x.mean()) / x.std()).fillna(0)
FEAT = DYN + STAT
X = df[FEAT].values; y = df['Label'].values; g = df['Participant_ID'].values
GRID = np.round(np.arange(0.30, 0.71, 0.025), 3)

def make(name):
    return {'MLP': lambda: MLPClassifier(hidden_layer_sizes=(16,), max_iter=200, random_state=42),
            'XGBoost': lambda: XGBClassifier(eval_metric='logloss', random_state=42),
            'Random Forest': lambda: RandomForestClassifier(n_estimators=50, max_depth=10, class_weight='balanced',
                                                            random_state=42, n_jobs=-1)}[name]()

def fit_predict(name, Xtr, ytr, Xte):
    """Retourne P(Disengaged) sur Xte."""
    if name == 'MLP':
        sc = StandardScaler().fit(Xtr); m = make(name).fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 0], m
    m = make(name).fit(Xtr, ytr); return m.predict_proba(Xte)[:, 0], m

def inner_threshold(name, Xtr, ytr, gtr):
    p0 = np.zeros(len(ytr))
    for itr, iva in GroupKFold(n_splits=5).split(Xtr, ytr, gtr):
        p0[iva], _ = fit_predict(name, Xtr[itr], ytr[itr], Xtr[iva])
    scores = [f1_score(ytr, np.where(p0 >= t, 0, 1), average='macro') for t in GRID]
    return float(GRID[int(np.argmax(scores))])

MODELS = ['Baseline', 'MLP', 'XGBoost', 'Random Forest', 'Born-Again (distilled)']
R = {n: {k: [] for k in ['acc', 'f1', 'auc', 'p0', 'r0', 'thr', 'yt', 'yp']} for n in MODELS}
fid = []; leaves = []
for k, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, g)):
    Xtr, Xte, ytr, yte, gtr = X[tr], X[te], y[tr], y[te], g[tr]
    maj = int(pd.Series(ytr).mode()[0]); preds = {'Baseline': (np.full(len(yte), maj), np.full(len(yte), 0.5), None)}
    for n in ['MLP', 'XGBoost', 'Random Forest']:
        t = inner_threshold(n, Xtr, ytr, gtr)
        p0, m = fit_predict(n, Xtr, ytr, Xte)
        preds[n] = (np.where(p0 >= t, 0, 1), 1 - p0, t)
        if n == 'Random Forest': rf, t_rf = m, t
    teacher = np.where(rf.predict_proba(Xtr)[:, 0] >= t_rf, 0, 1)
    st = DecisionTreeClassifier(max_depth=8, random_state=42).fit(Xtr, teacher)
    fid.append(accuracy_score(np.where(rf.predict_proba(Xte)[:, 0] >= t_rf, 0, 1), st.predict(Xte)))
    leaves.append(st.get_n_leaves())
    preds['Born-Again (distilled)'] = (st.predict(Xte), st.predict_proba(Xte)[:, 1] if st.n_classes_ == 2 else np.full(len(yte), 0.5), t_rf)
    for n, (yp, score1, t) in preds.items():
        d = R[n]; d['acc'].append(accuracy_score(yte, yp)); d['f1'].append(f1_score(yte, yp, average='macro'))
        d['auc'].append(roc_auc_score(yte, score1))
        p, r, _, _ = precision_recall_fscore_support(yte, yp, labels=[0, 1], zero_division=0)
        d['p0'].append(p[0]); d['r0'].append(r[0]); d['thr'].append(t); d['yt'] += list(yte); d['yp'] += list(yp)
    print(f'fold {k+1}/25 ok', flush=True)

res = {'fidelity_mean': float(np.mean(fid)), 'student_leaves': [int(min(leaves)), int(max(leaves))], 'models': {}}
for n in MODELS:
    d = R[n]
    res['models'][n] = {k: float(np.mean(d[k])) for k in ['acc', 'f1', 'auc', 'p0', 'r0']}
    res['models'][n].update({'auc_sd': float(np.std(d['auc'], ddof=1)), 'f1_sd': float(np.std(d['f1'], ddof=1)),
                             'thr': None if n == 'Baseline' else [float(np.min(d['thr'])), float(np.median(d['thr'])), float(np.max(d['thr']))],
                             'cm': confusion_matrix(d['yt'], d['yp'], labels=[0, 1]).tolist(), 'auc_list': d['auc']})
A = {n: R[n]['auc'] for n in ['Baseline', 'MLP', 'Random Forest', 'Born-Again (distilled)']}
chi, p = stats.friedmanchisquare(*A.values())
res['friedman'] = {'chi2': chi, 'p': p, 'pairs': {f'{a} vs {b}': stats.wilcoxon(A[a], A[b])[1] for a, b in itertools.combinations(A, 2)}}
json.dump(res, open(out, 'w'), default=float, indent=1)
