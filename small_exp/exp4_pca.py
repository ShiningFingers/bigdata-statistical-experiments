# -*- coding: utf-8 -*-
"""第4题 第一版：从相关阵R出发求主成分（选取依据 + 载荷矩阵 + 两种方程形式）"""
import os, sys
import numpy as np
import pandas as pd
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
OUT  = r"D:\bigdata_experiment_tangjinping\small_exp\fig_q4"
os.makedirs(OUT, exist_ok=True)

COLS  = [f"x{i}" for i in range(1, 8)]
NAMES = ["杀人罪", "强奸罪", "抢劫罪", "伤害罪", "夜盗罪", "盗窃罪", "汽车犯罪"]
LAB   = [f"{c} {nm}" for c, nm in zip(COLS, NAMES)]

df, meta = pyreadstat.read_sav(os.path.join(DATA, "4.sav"))
state = df["state"].astype(str).to_numpy()
X = df[COLS].to_numpy(float)
n, p = X.shape

# ---------- 1. 标准化 ----------
mu = X.mean(axis=0)
sd = X.std(axis=0, ddof=1)          # n-1，与探测输出一致
Z  = (X - mu) / sd
S  = np.cov(X, rowvar=False, ddof=1)
R  = np.cov(Z, rowvar=False, ddof=1)
assert np.allclose(R, np.corrcoef(X, rowvar=False), atol=1e-10)

print("=== 0. 变量与量纲 ===")
print(f"  n={n}, p={p}")
print("  " + " | ".join(f"{c}={nm}" for c, nm in zip(COLS, NAMES)))
print(f"  方差 max/min = {S.diagonal().max()/S.diagonal().min():.2f}"
      f"   x6 方差占总方差 = {S[5,5]/np.trace(S):.1%}")
print("  -> 单位相同但方差差异极大，按课件须从 R 出发")

# ---------- 2. 对照：若从 S 出发（本题不采用） ----------
lamS, TS = np.linalg.eigh(S)
o = np.argsort(lamS)[::-1]
lamS, TS = lamS[o], TS[:, o]
if TS[:, 0].sum() < 0:
    TS[:, 0] = -TS[:, 0]
print("\n=== 1. 对照：若直接从协差阵 S 出发 ===")
print("  特征值 λ(S) =", np.round(lamS, 2))
print(f"  第一主成分贡献率 = {lamS[0]/lamS.sum():.4f}")
print("  第一特征向量 =", dict(zip(COLS, np.round(TS[:, 0], 4))))
print("  -> 几乎由 x6(盗窃罪) 一家主导，其余变量被吞没，不可取")

# ---------- 3. 从 R 出发 ----------
lam, T = np.linalg.eigh(R)
o = np.argsort(lam)[::-1]
lam, T = lam[o], T[:, o]
# 符号约定：特征向量可整体取反，统一令每列载荷之和为正，便于解释
for k in range(p):
    if T[:, k].sum() < 0:
        T[:, k] = -T[:, k]

contrib = lam / lam.sum()
cum = np.cumsum(contrib)

print("\n=== 2. 从相关阵 R 出发（本题采用）===")
print(f"  Σλ = {lam.sum():.6f}  (应 = p = {p})")
print(f"  T'T 与 I 的最大偏差 = {np.abs(T.T@T - np.eye(p)).max():.2e}")
print(f"  R - TΛT' 最大绝对误差 = {np.abs(R - T@np.diag(lam)@T.T).max():.2e}")

tab = pd.DataFrame({
    "主成分": [f"y{i}" for i in range(1, p + 1)],
    "特征值λ": np.round(lam, 4),
    "贡献率": np.round(contrib, 4),
    "累计贡献率": np.round(cum, 4),
})
print("\n" + tab.to_string(index=False))
print(f"\n  λ>1 的个数 = {int((lam > 1).sum())}   (从 R 出发平均特征值恰为 1)")
for th in (0.80, 0.85, 0.90):
    m = min(int(np.searchsorted(cum, th) + 1), p)
    print(f"  累计达 {th:.0%} 需 m={m}，实际累计 = {cum[m-1]:.4f}")

# ---------- 4. 载荷与相关系数 ----------
RHO = np.sqrt(lam)[None, :] * T
Ldf = pd.DataFrame(np.round(T, 4), index=LAB,
                   columns=[f"t{i}" for i in range(1, p + 1)])
Cdf = pd.DataFrame(np.round(RHO, 4), index=LAB,
                   columns=[f"r{i}" for i in range(1, p + 1)])
print("\n=== 3. 载荷矩阵 T（即主成分方程的系数 / 特征向量）===")
print(Ldf.to_string())
print("\n=== 4. 相关系数 ρ(x_i*, y_k*) = √λ_k · t_ik ===")
print(Cdf.to_string())
print("  注：从 R 出发，载荷与相关系数用于解释主成分时作用相同，择一即可")

# ---------- 5. 展开回原始变量 ----------
A = T / sd[:, None]                    # y_k = Σ a_ik x_i + c_k
c = -(A * mu[:, None]).sum(axis=0)
Adf = pd.DataFrame(np.round(A, 6), index=LAB,
                   columns=[f"a{i}" for i in range(1, p + 1)])
print("\n=== 5. 展开回原始变量的系数 a_ik = t_ik / s_i ===")
print(Adf.to_string())
print("\n  常数项 c_k = -Σ a_ik·μ_i :")
print(pd.DataFrame([np.round(c, 4)], index=["常数项"],
                   columns=[f"y{i}" for i in range(1, p + 1)]).to_string())

print("\n=== 6. 逐条载荷方程（前 4 个主成分）===")
for k in range(min(4, p)):
    s_terms = " ".join(f"{T[i,k]:+.4f}·{COLS[i]}*" for i in range(p))
    x_terms = " ".join(f"{A[i,k]:+.6f}·{COLS[i]}" for i in range(p))
    print(f"\n  y{k+1} [标准化形式] = {s_terms}")
    print(f"     [原始变量形式] = {x_terms}  {c[k]:+.4f}")
    print(f"     λ={lam[k]:.4f}  贡献率={contrib[k]:.4f}  累计={cum[k]:.4f}")

# ---------- 6. 得分与校验 ----------
Y  = Z @ T
CY = np.cov(Y, rowvar=False, ddof=1)
print("\n=== 7. 校验：50 个州主成分得分的样本协差阵 ===")
print("  diag =", np.round(CY.diagonal(), 4), " (应 = λ)")
print("  与 λ 最大偏差 =", f"{np.abs(CY.diagonal()-lam).max():.2e}")
print("  非对角最大绝对值 =", f"{np.abs(CY-np.diag(np.diag(CY))).max():.2e}")

# ---------- 7. 输出图表 ----------
def draw_table(d_, title, path, figsize=None, fs=9):
    d_ = d_.copy()
    for col in d_.columns:
        d_[col] = d_[col].round(4).astype(str) if pd.api.types.is_numeric_dtype(d_[col]) else d_[col].astype(str)
    if figsize is None:
        figsize = (9.2, 0.9 + 0.42 * len(d_))
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontsize=13, pad=14)
    tb = ax.table(cellText=d_.values, colLabels=list(d_.columns),
                  rowLabels=list(d_.index), cellLoc="center", rowLoc="center", loc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(fs); tb.scale(1, 1.5)
    for (r, cc), cell in tb.get_celld().items():
        if r == 0:
            cell.set_facecolor("#d9e2f3"); cell.set_text_props(weight="bold")
        elif cc == -1:
            cell.set_facecolor("#f2f2f2")
    plt.tight_layout(); plt.savefig(path, dpi=160, bbox_inches="tight"); plt.close()

k = np.arange(1, p + 1)
fig, ax1 = plt.subplots(figsize=(8.2, 4.9))
ax1.bar(k, lam, width=0.55, color="#8ab4f8", edgecolor="#3b6fb6", label="特征值 λ")
ax1.plot(k, lam, "o-", color="#1a4f9c", lw=1.6)
ax1.axhline(1.0, ls="--", color="#888", lw=1.2, label="λ=1（平均特征值）")
ax1.set_xlabel("主成分序号 k"); ax1.set_ylabel("特征值 λ")
ax1.set_xticks(k); ax1.set_ylim(0, max(lam) * 1.18)
ax2 = ax1.twinx()
ax2.plot(k, cum, "s--", color="#d1495b", lw=1.8, label="累计贡献率")
for th, ls in [(0.80, ":"), (0.90, "-.")]:
    ax2.axhline(th, ls=ls, color="#d1495b", alpha=0.55, lw=1)
ax2.set_ylabel("累计贡献率"); ax2.set_ylim(0, 1.05)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=9)
ax1.set_title("陡坡图与累计贡献率（从相关阵 R 出发）", fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "q4_1_scree.png"), dpi=160); plt.close()

draw_table(tab.set_index("主成分"), "特征值、贡献率与累计贡献率",
           os.path.join(OUT, "q4_2_eigen.png"))
draw_table(Ldf,  "载荷矩阵 T（主成分方程系数）", os.path.join(OUT, "q4_3_loadings.png"))
draw_table(Cdf,  "相关系数 ρ(x_i*, y_k*)",     os.path.join(OUT, "q4_4_corr_pc.png"))
Ldf.to_csv(os.path.join(OUT, "q4_1_loadings.csv"), encoding="utf-8-sig")

print("\n[PNG] q4_1_scree.png / q4_2_eigen.png / q4_3_loadings.png / q4_4_corr_pc.png")
print("[CSV] q4_1_loadings.csv")
print("\n>>> 把控制台输出整段贴给我，据此定 m、写三问正文。")