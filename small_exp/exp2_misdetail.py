# -*- coding: utf-8 -*-
"""2-2 补充：交叉验证误判样本明细（独立脚本，不改 exp2_bayes.py）"""
import os, sys
import numpy as np
import pyreadstat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

DATA = r"D:\bigdata_experiment_tangjinping\small_exp\data"
OUT  = r"D:\bigdata_experiment_tangjinping\small_exp\fig_q2"
COLS = ["X1","X2","X3","X4","X5","X6"]

def fit(A, B):
    m1, m2 = A.mean(axis=0), B.mean(axis=0)
    Sp = ((A-m1).T@(A-m1) + (B-m2).T@(B-m2)) / (len(A)+len(B)-2)
    a = np.linalg.solve(Sp, m1-m2)
    return a, (m1+m2)/2

tr, _ = pyreadstat.read_sav(os.path.join(DATA, "2-1.sav"))
Xtr   = tr[COLS].to_numpy(dtype=float)
truth = tr["g"].to_numpy(dtype=float).astype(int)
n = len(truth)

# 回代法：用全部 53 个样本构造判别函数
a_f, m_f = fit(Xtr[truth==1], Xtr[truth==2])
w_full = (Xtr - m_f) @ a_f
g_full = np.where(w_full >= 0, 1, 2)

# 留一法：逐个剔除，重建判别函数
w_loo = np.zeros(n); g_loo = np.zeros(n, dtype=int)
for i in range(n):
    keep = np.arange(n) != i
    Xi, gi = Xtr[keep], truth[keep]
    a_i, m_i = fit(Xi[gi==1], Xi[gi==2])
    w_loo[i] = (Xtr[i] - m_i) @ a_i
    g_loo[i] = 1 if w_loo[i] >= 0 else 2

# 对账：必须与 q2_2_error.png 完全一致
n12  = int(((truth==1)&(g_full==2)).sum()); n21  = int(((truth==2)&(g_full==1)).sum())
n12c = int(((truth==1)&(g_loo==2)).sum());  n21c = int(((truth==2)&(g_loo==1)).sum())
print(f"[对账] 回代 n(2|1)={n12}, n(1|2)={n21} | 留一 n*(2|1)={n12c}, n*(1|2)={n21c}")
assert (n12, n21, n12c, n21c) == (0, 0, 0, 2), "与主表不一致，请核查!"

mis = np.where(g_loo != truth)[0]
print(f"\n=== 交叉验证误判样本（共 {len(mis)} 个，均来自 2-1.sav）===")
rows = []
for i in mis:
    post = 1/(1+np.exp(-w_loo[i]))          # 等先验下 P(pi1|x)
    rows.append([f"{i+1}",
                 "I组(一级)" if truth[i]==1 else "II组(健将级)",
                 f"{w_full[i]:+.4f}", "I" if g_full[i]==1 else "II",
                 f"{w_loo[i]:+.4f}", "I" if g_loo[i]==1 else "II",
                 f"{w_loo[i]-w_full[i]:+.4f}", f"{post:.4f}"])
    print(f"  行号 {i+1}: 真实={'I' if truth[i]==1 else 'II'}  "
          f"回代W={w_full[i]:+.4f}  留一W={w_loo[i]:+.4f}  "
          f"变化={w_loo[i]-w_full[i]:+.4f}  留一后验P(pi1|x)={post:.4f}")
    print(f"          六项指标 = {np.round(Xtr[i], 2).tolist()}")

cols = ["2-1行号","真实组别","回代 W(x)","回代归属",
        "留一 W(x)","留一归属","W 变化量","留一后验 P(π1|x)"]
fig, ax = plt.subplots(figsize=(12, 0.6*(len(rows)+1)+1.2))
ax.axis("off")
t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", colLoc="center", loc="center")
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.7)
for (r,c), cell in t.get_celld().items():
    cell.set_edgecolor("#888888")
    if r == 0:
        cell.set_facecolor("#D9E2F3"); cell.set_text_props(weight="bold")
    elif r % 2 == 0:
        cell.set_facecolor("#F5F7FA")
ax.set_title("2-2) 附表：交叉验证误判样本明细", fontsize=13, weight="bold", pad=14)
plt.tight_layout()
path = os.path.join(OUT, "q2_2_misdetail.png")
plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("\n[PNG]", path)