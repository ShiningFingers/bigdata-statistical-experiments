# -*- coding: utf-8 -*-
"""第3题 第一版：标准化 + 系统聚类（类平均法 / 离差平方和法）+ 定类数曲线
k均值待 k 确定后由第二版加入。
"""
import os, sys
import numpy as np
import pandas as pd
import pyreadstat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

DATA = r"D:\bigdata_experiment_tangjinping\small_exp\data"
OUT  = r"D:\bigdata_experiment_tangjinping\small_exp\fig_q3"
os.makedirs(OUT, exist_ok=True)
COLS = [f"x{i}" for i in range(1, 9)]

# ===== 0. 读数据 =====
df, meta = pyreadstat.read_sav(os.path.join(DATA, "3.sav"))
assert list(df.columns) == ["nation", "Alphabet"] + COLS, list(df.columns)
nation = df["nation"].astype(str).to_numpy()
X = df[COLS].to_numpy(dtype=float)
n, p = X.shape
print(f"=== 数据 ===  n={n} 国家/地区, p={p} 个径赛项目, 缺失={np.isnan(X).sum()}")
print("标签列 nation / Alphabet 仅作图标签，不参与距离计算")

# ===== 1. 标准化：x* = (x - mean_j)/S_j,  S_j 分母用 n-1 =====
mu = X.mean(axis=0)
sd = X.std(axis=0, ddof=1)
Z = (X - mu) / sd
print("\n=== 标准化核对（均值应≈0，标准差应=1）===")
print(pd.DataFrame({
    "变量": COLS, "原均值": np.round(mu, 4), "原标准差(n-1)": np.round(sd, 4),
    "标准化后均值": np.round(Z.mean(axis=0), 6),
    "标准化后标准差(n-1)": np.round(Z.std(axis=0, ddof=1), 6),
}).to_string(index=False))

# ===== 2. 系统聚类：仅类间距离定义不同 =====
# average = UPGMA = 组间联结（类平均法）；ward = 离差平方和法
methods = {"类平均法": ("average", "average"),
           "离差平方和法": ("ward", "ward")}
Zlink = {name: linkage(Z, method=m, metric="euclidean")
         for name, (m, _) in methods.items()}

# ===== 3. 两张谱系图（k未定，统一黑色，避免颜色被误读成分类结果）=====
for name, L in Zlink.items():
    tag = methods[name][1]
    fig, ax = plt.subplots(figsize=(10, 18))
    dendrogram(L, labels=nation, orientation="left",
               leaf_font_size=8.5, color_threshold=0, ax=ax)
    ax.set_title(f"3) 系统聚类谱系图 —— {name}（标准化数据 / 欧氏距离）",
                 fontsize=14, weight="bold", pad=12)
    ax.set_xlabel("并类距离"); ax.grid(axis="x", alpha=.3)
    plt.tight_layout()
    path = os.path.join(OUT, f"q3_1_dendro_{tag}.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[PNG]", path)

# ===== 4. 聚合系数曲线（教材：类似碎石图，取曲线开始平缓处）=====
ks = np.arange(2, 16)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
print("\n=== 聚合系数（并类距离）随分类数变化 ===")
for ax, (name, L) in zip(axes, Zlink.items()):
    coef = np.array([L[n - k - 1, 2] for k in ks])   # 剩 k 类时的最后一次并类距离
    delta = np.full(len(ks), np.nan)
    delta[1:] = coef[:-1] - coef[1:]                  # 由 k 类合并到 k-1 类的跃升
    ax.plot(ks, coef, "o-", lw=1.8, ms=5)
    ax.set_title(f"{name}：聚合系数曲线")
    ax.set_xlabel("分类数 k"); ax.set_ylabel("聚合系数（并类距离）")
    ax.set_xticks(ks); ax.grid(alpha=.3)
    print(f"\n--- {name} ---")
    print(pd.DataFrame({
        "k": ks, "聚合系数": np.round(coef, 4),
        "Δ(合并到k-1类)": np.round(delta, 4),
    }).to_string(index=False))
plt.tight_layout()
path = os.path.join(OUT, "q3_2_agglom.png")
plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("\n[PNG]", path)

print("\n>>> 第一版完成。把「标准化核对 + 两张聚合系数表」贴给我，")
print("    据此定 k 后给第二版（k均值 + 分类结果表 + 两法对照）。")