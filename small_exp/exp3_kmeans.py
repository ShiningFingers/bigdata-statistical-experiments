# -*- coding: utf-8 -*-
"""第3题 第二版：K=5 下 类平均法 / Ward / k均值 三法聚类 + 结果表 + 对照
不改动第一版 exp3_cluster.py；标准化与谱系在此独立重算（秒级）。
"""
import os, sys
import numpy as np
import pandas as pd
import pyreadstat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

DATA   = r"D:\bigdata_experiment_tangjinping\small_exp\data"
OUT    = r"D:\bigdata_experiment_tangjinping\small_exp\fig_q3"
os.makedirs(OUT, exist_ok=True)
COLS   = [f"x{i}" for i in range(1, 9)]
K      = 5          # 由聚合系数碎石图 + 实用目的确定
SEED   = 20261110
N_INIT = 50

# ---------- 0. 数据 + 标准化（与第一版完全一致）----------
df, meta = pyreadstat.read_sav(os.path.join(DATA, "3.sav"))
nation = df["nation"].astype(str).to_numpy()
X = df[COLS].to_numpy(float)
n = X.shape[0]
Z = (X - X.mean(0)) / X.std(0, ddof=1)
print(f"=== 数据 n={n}, K={K} ===  标准化后各列 mean≈0, sd≈1")

# ---------- 1. 两种系统聚类，各切 K 类 ----------
La = linkage(Z, method="average", metric="euclidean")   # 类平均法 UPGMA
Lw = linkage(Z, method="ward",    metric="euclidean")   # 离差平方和法
g_avg = fcluster(La, K, criterion="maxclust")
g_wd  = fcluster(Lw, K, criterion="maxclust")
assert len(set(g_avg)) == K and len(set(g_wd)) == K, "maxclust 未切出 K 类，需检查"

# ---------- 2. k均值（批量 Lloyd，符合教材三步骤）----------
def kmeans_lloyd(Zmat, centers, max_iter=200):
    C = np.array(centers, float)
    log = []
    for it in range(1, max_iter + 1):
        d = ((Zmat[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1) + 1
        sse = ((Zmat - C[lab - 1]) ** 2).sum()
        nmove = 0
        newC = C.copy()
        for j in range(1, K + 1):
            m = (lab == j)
            if m.any():
                newC[j - 1] = Zmat[m].mean(0)
        log.append((it, sse, int(np.sum(np.bincount(lab, minlength=K + 1)[1:] == 0))))
        if np.allclose(newC, C):
            break
        C = newC
    d = ((Zmat[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    lab = d.argmin(1) + 1
    sse = ((Zmat - C[lab - 1]) ** 2).sum()
    return lab, C, sse, log

# 2a. 50 组随机初始凝聚点，取 SSE 最小
rng = np.random.default_rng(SEED)
best, sse_all = None, []
for t in range(N_INIT):
    idx = rng.choice(n, K, replace=False)
    lab, C, sse, log = kmeans_lloyd(Z, Z[idx])
    sse_all.append(sse)
    if best is None or sse < best[2] - 1e-9:
        best = (lab.copy(), C, sse, log, t)
g_km, Cbest, sse_best, log_best, t_best = best

print("\n=== k均值：随机初始凝聚点 × 50 ===")
print(f"  最优来自第 {t_best+1} 次初始，SSE={sse_best:.4f}")
print(f"  SSE 范围: {min(sse_all):.4f} ~ {max(sse_all):.4f}")
print(f"  收敛到最优解的次数: {sum(abs(s-sse_best)<1e-6 for s in sse_all)}/{N_INIT}")
print("  最优解迭代日志（迭代次数, 类内平方和, 空类数）：")
for r in log_best:
    print("   ", r)

# 2b. 教材推荐初值：类平均法各类重心
init_avg = np.array([Z[g_avg == j].mean(0) for j in range(1, K + 1)])
g_km2, C2, sse2, log2 = kmeans_lloyd(Z, init_avg)
print("\n=== k均值：以类平均法类重心为初始凝聚点 ===")
print(f"  SSE={sse2:.4f}  迭代 {len(log2)} 次  与随机最优 SSE 差 = {sse2-sse_best:.4f}")
print("  迭代日志：", log2)
# 采用 SSE 更小者作为最终 k均值结果
if sse2 < sse_best - 1e-9:
    g_km, sse_final = g_km2, sse2
    print("  -> 教材初值更优，最终采用该解")
else:
    sse_final = sse_best
    print("  -> 随机多初始解不劣，最终采用该解")

# ---------- 3. 三法对照工具 ----------
def cross_tab(a, b):
    T = np.zeros((K, K), int)
    for x, y in zip(a, b):
        T[x - 1, y - 1] += 1
    return T

def ari(a, b):
    def c2(v): return v * (v - 1) / 2
    T = cross_tab(a, b)
    ai, bj = T.sum(1), T.sum(0)
    s   = sum(c2(v) for v in T.ravel())
    sa  = sum(c2(v) for v in ai)
    sb  = sum(c2(v) for v in bj)
    tot = c2(n)
    exp = sa * sb / tot
    return (s - exp) / ((sa + sb) / 2 - exp)

def agree(a, b):
    T = cross_tab(a, b)
    r, c = linear_sum_assignment(-T)      # 类别编号本身无意义，做最优重匹配
    return T[r, c].sum() / n, T

pairs = [("类平均法", g_avg, "离差平方和法", g_wd),
         ("类平均法", g_avg, "k均值", g_km),
         ("离差平方和法", g_wd, "k均值", g_km)]
print("\n=== 三法两两对照（标签最优重匹配后的一致率 / 调整兰德指数）===")
cmp_rows = []
for n1, a1, n2, a2 in pairs:
    ag, _ = agree(a1, a2)
    cmp_rows.append([f"{n1} vs {n2}", f"{ag:.4f}", f"{ari(a1,a2):.4f}"])
    print(f"  {n1} vs {n2}: 一致率={ag:.4f}  ARI={ari(a1,a2):.4f}")

# ---------- 4. 类特征：原始均值 + 标准化均值 ----------
rows_raw, rows_std = [], []
for j in range(1, K + 1):
    m = (g_km == j)
    rows_raw.append([j, int(m.sum())] + [f"{v:.3f}" for v in X[m].mean(0)])
    rows_std.append([j] + [f"{v:+.3f}" for v in Z[m].mean(0)])
df_raw = pd.DataFrame(rows_raw, columns=["类"] + ["n"] + COLS)
df_std = pd.DataFrame(rows_std, columns=["类"] + COLS)
print("\n=== k均值各类原始均值（径赛成绩越小越好）===")
print(df_raw.to_string(index=False))
print("\n=== k均值各类标准化均值（负值=快于全体平均）===")
print(df_std.to_string(index=False))

# ---------- 5. 分类结果表（左右两栏）----------
res = pd.DataFrame({
    "编号": np.arange(1, n + 1), "国家/地区": nation,
    "类平均": g_avg, "Ward": g_wd, "k均值": g_km,
    "三法全同": ["是" if a == b == c else "否" for a, b, c in zip(g_avg, g_wd, g_km)],
})
res.to_csv(os.path.join(OUT, "q3_3_result.csv"), index=False, encoding="utf-8-sig")

def draw_table(ax, frame, title, fs=8):
    ax.axis("off")
    ax.set_title(title, fontsize=11, weight="bold", pad=8)
    t = ax.table(cellText=frame.values, colLabels=frame.columns,
                 cellLoc="center", loc="center")
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.32)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc"); cell.set_linewidth(.5)
        if r == 0:
            cell.set_facecolor("#dce6f1"); cell.set_text_props(weight="bold")

half = (n + 1) // 2
fig, axes = plt.subplots(1, 2, figsize=(13, 20))
draw_table(axes[0], res.iloc[:half], "3) 三法分类归属表（1/2）")
draw_table(axes[1], res.iloc[half:], "3) 三法分类归属表（2/2）")
plt.tight_layout()
p = os.path.join(OUT, "q3_3_members.png")
plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("\n[PNG]", p); print("[CSV]", os.path.join(OUT, "q3_3_result.csv"))

# ---------- 6. 类特征图：标准化均值折线 + 原始均值表 ----------
fig = plt.figure(figsize=(13, 10))
ax1 = fig.add_subplot(2, 1, 1)
for j in range(1, K + 1):
    m = (g_km == j)
    ax1.plot(range(1, 9), Z[m].mean(0), "o-", lw=1.8, ms=5,
             label=f"第{j}类 (n={m.sum()})")
ax1.axhline(0, color="gray", ls="--", lw=1)
ax1.set_xticks(range(1, 9)); ax1.set_xticklabels(COLS)
ax1.set_ylabel("标准化均值（负=快于全体平均）")
ax1.set_title("3) k均值各类 8 项指标剖面", fontsize=13, weight="bold")
ax1.legend(fontsize=9); ax1.grid(alpha=.3)
ax2 = fig.add_subplot(2, 1, 2)
draw_table(ax2, df_raw, "3) k均值各类原始均值（x1~x3 秒；x4~x8 分）", fs=9)
plt.tight_layout()
p = os.path.join(OUT, "q3_4_profile.png")
plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("[PNG]", p)

# ---------- 7. 三法列联表 + 一致率汇总 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, (n1, a1, n2, a2) in zip(axes.ravel()[:3], pairs):
    T = cross_tab(a1, a2)
    frame = pd.DataFrame(T, index=[f"{n1}{j}" for j in range(1, K + 1)],
                         columns=[f"{n2}{j}" for j in range(1, K + 1)])
    frame.insert(0, "", frame.index)
    draw_table(ax, frame, f"{n1} × {n2} 列联表", fs=8)
draw_table(axes.ravel()[3], pd.DataFrame(cmp_rows, columns=["方法对", "一致率", "ARI"]),
           "三法一致性汇总", fs=9)
plt.tight_layout()
p = os.path.join(OUT, "q3_5_compare.png")
plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("[PNG]", p)

print("\n>>> 第二版完成。把控制台输出整段贴给我（尤其类均值表 + 三法一致率），")
print("    据此写每类的命名与「合理解释」正文。")