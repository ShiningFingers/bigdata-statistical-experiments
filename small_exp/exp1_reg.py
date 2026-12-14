# -*- coding: utf-8 -*-
"""第1题 三元线性回归 + 教师补充预测（完整定稿）
输出 5 张表 PNG + 1 张残差图，直接截图插入 Word
"""
import os, sys
import numpy as np
import pandas as pd
import pyreadstat
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

DATA = r"D:\bigdata_experiment_tangjinping\small_exp\data\1.sav"
OUT  = r"D:\bigdata_experiment_tangjinping\small_exp\fig_q1"
os.makedirs(OUT, exist_ok=True)

def save_table(rows, cols, title, fname):
    fig, ax = plt.subplots(figsize=(11, 0.5 * (len(rows) + 1) + 1.0))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="center",
                 colLoc="center", loc="center")
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.7)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#888888")
        if r == 0:
            cell.set_facecolor("#D9E2F3"); cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F5F7FA")
    ax.set_title(title, fontsize=13, weight="bold", pad=14)
    plt.tight_layout()
    path = os.path.join(OUT, fname)
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[PNG]", path)

# ===== 1. 读全部 11 行，不物理删除 =====
df, meta = pyreadstat.read_sav(DATA)
print("=== 原始数据（共 %d 行，保留全部）===" % len(df))
print(df.to_string())

# 校验前 10 行与教材表 3-9 一致
expect = np.array([
    [160,70,35,1.0], [260,75,40,2.4], [210,65,40,2.0], [265,74,42,3.0],
    [240,72,38,1.2], [220,68,45,1.5], [275,78,42,4.0], [160,66,36,2.0],
    [275,70,44,3.2], [250,65,42,3.0]], dtype=float)
got = df[["Y","X1","X2","X3"]].iloc[:10].to_numpy(dtype=float)
assert np.allclose(got, expect), "前10行与教材表3-9不一致，检查数据文件！"
print("[校验通过] 前10行与教材表3-9逐格一致")

# ===== 2. 建模：仅 Y 非空的 10 行 =====
train = df.dropna(subset=["Y"]).copy()
y = train["Y"].astype(float)
X = sm.add_constant(train[["X1","X2","X3"]].astype(float))
model = sm.OLS(y, X).fit()
print(f"\n=== 建模样本 n = {len(train)}（排除 {len(df)-len(train)} 行 Y 为空的预测样本）===")
print(model.summary())

names = ["X1","X2","X3"]
b = model.params
eq = f"y_hat = {b['const']:.4f}"
for c in names:
    eq += f" {'+' if b[c] >= 0 else '-'} {abs(b[c]):.4f}*{c}"
print("\n[1-1] 三元线性回归方程:", eq)

# ===== 3. 1-2) 方差分析表（回归方程显著性 F 检验）=====
ssr, sse = model.ess, model.ssr
sst = ssr + sse
dfr, dfe = 3, int(model.df_resid)
msr, mse = ssr/dfr, sse/dfe
F, pF = model.fvalue, model.f_pvalue
Fcrit = stats.f.ppf(0.95, dfr, dfe)
rows = [["回归", f"{ssr:.4f}", dfr, f"{msr:.4f}", f"{F:.4f}", f"{pF:.4g}"],
        ["残差", f"{sse:.4f}", dfe, f"{mse:.4f}", "-", "-"],
        ["总计", f"{sst:.4f}", dfr+dfe, "-", "-", "-"]]
save_table(rows, ["来源","平方和 SS","df","均方 MS","F","Sig.(p)"],
           "1-2) 方差分析表（回归方程显著性检验）", "q1_2_anova.png")
print(f"[1-2] H0: b1=b2=b3=0 ; F({dfr},{dfe})={F:.4f}, "
      f"F0.05={Fcrit:.4f}, p={pF:.4g} -> "
      f"{'拒绝H0，方程显著' if pF < 0.05 else '不拒绝H0'}")

# ===== 4. 1-3) 系数表（逐系数 t 检验）=====
ci = model.conf_int()
beta = {c: b[c] * train[c].std(ddof=1) / y.std(ddof=1) for c in names}
rows = []
for key, lab in [("const","常量(截距)")] + [(c,c) for c in names]:
    lo, hi = ci.loc[key]
    rows.append([lab, f"{b[key]:.4f}", f"{model.bse[key]:.4f}",
                 "-" if key=="const" else f"{beta[key]:.4f}",
                 f"{model.tvalues[key]:.4f}",
                 f"{model.pvalues[key]:.4g}", f"[{lo:.4f}, {hi:.4f}]"])
save_table(rows,
           ["变量","非标准化系数 B","系数标准误 Std.Error","标准化系数 Beta","t","Sig.(p)","95% 置信区间"],
           "1-3) 回归系数表（逐系数 t 检验）", "q1_1_coef.png")
print("[1-3] 逐系数 t 检验汇总")
for c in names:
    p = model.pvalues[c]
    print(f"  {c}: b={b[c]:+.4f}, t={model.tvalues[c]:+.4f}, p={p:.4g} -> "
          f"{'显著' if p < 0.05 else '不显著'}")

# ===== 5. 1-4) Model Summary（拟合优度）=====
rows = [["复相关系数 R", f"{np.sqrt(model.rsquared):.4f}"],
        ["决定系数 R2 = SSR/SST", f"{model.rsquared:.4f}"],
        ["调整 R2", f"{model.rsquared_adj:.4f}"],
        ["估计标准误差", f"{np.sqrt(mse):.4f}"],
        ["样本量 n", f"{int(model.nobs)}"],
        ["F 检验自由度", f"({dfr}, {dfe})"]]
save_table(rows, ["指标","数值"], "1-4) Model Summary（拟合优度检验）",
           "q1_3_summary.png")
print(f"[1-4] R2={model.rsquared:.4f}, 调整R2={model.rsquared_adj:.4f}, "
      f"标准误差={np.sqrt(mse):.4f}")

# ===== 6. 1-5) 补充：第 11 行做预测 =====
pred_raw = df.loc[df["Y"].isna(), ["X1","X2","X3"]].astype(float)
if len(pred_raw) > 0:
    x0 = pred_raw.iloc[0]
    exog0 = sm.add_constant(pred_raw, has_constant="add")[X.columns]
    pr = model.get_prediction(exog0).summary_frame(alpha=0.05)
    yhat = float(pr["mean"].iloc[0])
    mlo, mhi = float(pr["mean_ci_lower"].iloc[0]), float(pr["mean_ci_upper"].iloc[0])
    olo, ohi = float(pr["obs_ci_lower"].iloc[0]),  float(pr["obs_ci_upper"].iloc[0])

    print("\n[1-5] 新样本预测（教师补充，不参与系数估计）")
    print(f"  x0 = (X1={x0['X1']:.1f}, X2={x0['X2']:.1f}, X3={x0['X3']:.1f})")
    print(f"  点预测 y_hat0 = {yhat:.4f} 万吨")
    print(f"  E(Y|x0) 95% 均值置信区间 = [{mlo:.4f}, {mhi:.4f}]  宽度={mhi-mlo:.4f}")
    print(f"  单个新 Y 95% 预测区间    = [{olo:.4f}, {ohi:.4f}]  宽度={ohi-olo:.4f}")
    print("  校验：单值区间应更宽 ->", "OK" if (ohi-olo) > (mhi-mlo) else "异常")

    rows = [["自变量 x0",
             f"X1={x0['X1']:.1f}, X2={x0['X2']:.1f}, X3={x0['X3']:.1f}"],
            ["点预测 y_hat0（万吨）", f"{yhat:.4f}"],
            ["E(Y|x0) 95% 均值置信区间", f"[{mlo:.4f}, {mhi:.4f}]"],
            ["单个新 Y 95% 预测区间", f"[{olo:.4f}, {ohi:.4f}]"],
            ["建模样本量 n", f"{int(model.nobs)}"]]
    save_table(rows, ["项目","计算结果"],
               "1-5) 补充：新样本点预测与区间预测", "q1_5_predict.png")

# ===== 7. 附表（无题号，统一放最后，不打断主线）=====
corr = train[["Y"]+names].corr()
rows = [[idx] + [f"{v:.4f}" for v in corr.loc[idx]] for idx in corr.index]
save_table(rows, ["", "Y","X1","X2","X3"],
           "1) 附表：Pearson 相关矩阵", "q1_4_corr.png")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(model.predict(X), model.resid)
ax.axhline(y=0, c="red", linestyle="--")
ax.set_xlabel("拟合值 y_hat"); ax.set_ylabel("残差")
ax.set_title("残差-拟合值诊断图（n=10）"); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "q1_residual.png"), dpi=180)
plt.close(fig)
print("[PNG]", os.path.join(OUT, "q1_residual.png"))

print("\n>>> 完成。所有图片在:", OUT)