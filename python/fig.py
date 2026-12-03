import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt


r = json.load(open(sys.argv[1])); out = sys.argv[2]
BA = 'Born-Again (distilled)' if 'Born-Again (distilled)' in r['models'] else 'Decision Tree'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'width_ratios': [1, 1.6]})

#Confusion matrix, row-normalised (= recall per class), single tree, pooled over 25 LOSO folds
cm = np.array(r['models'][BA]['cm']); cmn = cm / cm.sum(1, keepdims=True)
ax[0].imshow(cmn, cmap='Blues', vmin=0, vmax=1)
lab = ['Disengaged', 'Engaged']
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, f"{cmn[i,j]*100:.1f}%\n(n={cm[i,j]:,})", ha='center', va='center',
                   color='white' if cmn[i, j] > 0.55 else '#1a1a1a', fontsize=8)
ax[0].set_xticks([0, 1], lab); ax[0].set_yticks([0, 1], lab, rotation=90, va='center')
ax[0].set_xlabel('Predicted'); ax[0].set_ylabel('Ground truth')
ax[0].set_title('(a) Born-Again Tree, pooled LOSO', fontsize=8.5)
for s in ax[0].spines.values(): s.set_visible(False)

#Per-participant AUC-ROC distribution
names = ['MLP', 'XGBoost', 'Random Forest', BA]
data = [r['models'][n]['auc_list'] for n in names]
bp = ax[1].boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                   medianprops=dict(color='#1a1a1a', lw=1.2), whiskerprops=dict(lw=0.8, color='#555'),
                   capprops=dict(lw=0.8, color='#555'), boxprops=dict(lw=0.8, edgecolor='#555'))
for b, c in zip(bp['boxes'], ['#d4d4d4', '#d4d4d4', '#d4d4d4', '#6b9bd1']):
    b.set_facecolor(c)
rng = np.random.default_rng(0)
for k, d in enumerate(data, 1):
    ax[1].scatter(k + rng.uniform(-0.12, 0.12, len(d)), d, s=9, color='#1a1a1a', alpha=0.55, lw=0, zorder=3)
ax[1].axhline(0.5, color='#555', ls='--', lw=0.8)
ax[1].text(4.45, 0.503, 'chance', ha='right', va='bottom', fontsize=7, color='#555')
ax[1].set_xticks(range(1, 5), ['MLP', 'XGBoost', 'Random\nForest', 'Born-Again\nTree'])
ax[1].set_ylabel('AUC-ROC per held-out participant')
ax[1].set_title('(b) Inter-subject variability (n = 25)', fontsize=8.5)
ax[1].grid(axis='y', color='#e5e5e5', lw=0.5); ax[1].set_axisbelow(True)
for s in ['top', 'right']:
    ax[1].spines[s].set_visible(False)

plt.tight_layout(w_pad=2.5)
plt.savefig(out)
plt.savefig(out.replace('.pdf', '.png'), dpi=200)
