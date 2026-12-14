# -*- coding: utf-8 -*-
"""第2题 两类贝叶斯判别 + 误判概率估计（完整定稿）
输出 5 张表 PNG，控制台按 2-1 / 2-2 / 2-3 题号顺序打印
"""
import os, sys
import numpy as np
import pandas as pd
import pyreadstat
from scipy.special import expit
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
os.makedirs(OUT, exist_ok=True)
COLS = ["X1","X2","X3","X4","X5","X6"]

def save_table(rows, cols, title, fname):
    fig, ax = plt.subplots(figsize=(7 if len(cols) <= 2 else 11,
                                   0.5 * (len(rows) + 1) + 1.0))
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

# ===== 0. 读数据 =====
tr, _ = pyreadstat.read_sav(os.path.join(DATA, "2-1.sav"))
te, _ = pyreadstat.read_sav(os.path.join(DATA, "2-2.sav"))
assert list(tr.columns) == COLS + ["g"], list(tr.columns)
assert list(te.columns) == COLS, list(te.columns)

G1 = tr.loc[tr["g"] == 1.0, COLS].to_numpy(dtype=float)   # pi1 = I组(一级)
G2 = tr.loc[tr["g"] == 2.0, COLS].to_numpy(dtype=float)   # pi2 = II组(健将级)
X0 = te[COLS].to_numpy(dtype=float)                       # 14 名待判
Xtr = tr[COLS].to_numpy(dtype=float)
truth = tr["g"].to_numpy(dtype=float).astype(int)
n1, n2, n, p = len(G1), len(G2), len(tr), len(COLS)

print("=== 数据核对 ===")
print(f"2-1.sav: {tr.shape}  g=1(I组/一级) n1={n1}  g=2(II组/健将级) n2={n2}")
print(f"2-2.sav: {te.shape}  待判 {len(X0)} 人，无分组列（正确）")
if (n1, n2) != (28, 25):
    print(f"[警告] 期望 (28,25)，实得 ({n1},{n2})；请核对 g 编码与 I/II 组对应!")
assert (n1, n2) == (28, 25) and n == 53 and len(X0) == 14

# ===== 1. 参数估计：等协方差情形 =====
def fit(A, B):
    m1, m2 = A.mean(axis=0), B.mean(axis=0)
    W1 = (A - m1).T @ (A - m1)
    W2 = (B - m2).T @ (B - m2)
    Sp = (W1 + W2) / (len(A) + len(B) - 2)               # 联合无偏估计
    a  = np.linalg.solve(Sp, m1 - m2)                     # 判别系数
    I1 = np.linalg.solve(Sp, m1); c1 = -0.5 * m1 @ I1
    I2 = np.linalg.solve(Sp, m2); c2 = -0.5 * m2 @ I2
    return dict(m1=m1, m2=m2, Sp=Sp, a=a, mbar=(m1+m2)/2,
                I1=I1, c1=c1, I2=I2, c2=c2)

def classify(x, f, p1, p2):
    """c(1|2)=c(2|1)。返回 (W, 归属1/2, 后验P(pi1|x))"""
    w   = (x - f["mbar"]) @ f["a"]
    thr = np.log(p2 / p1)                                 # 判别阈值
    grp = np.where(w >= thr, 1, 2)
    post = expit(w + np.log(p1 / p2))                     # 最大后验概率法，等价校验
    return w, grp, post

f = fit(G1, G2)
print(f"\n[参数] Sp 条件数 = {np.linalg.cond(f['Sp']):.2f}（远小于1e10即数值稳定）")

# ===== 2-1) 第1问：p1=p2 的贝叶斯判别 =====
w1, g1, post1 = classify(X0, f, 0.5, 0.5)
# 等价性自检：I_i'x + c_i + ln p_i 取最大
s1 = X0 @ f["I1"] + f["c1"] + np.log(0.5)
s2 = X0 @ f["I2"] + f["c2"] + np.log(0.5)
assert np.array_equal(g1, np.where(s1 >= s2, 1, 2)), "两种判别形式不一致!"
print("\n[2-1] p1=p2, 阈值=0, 14名未定级运动员判别结果")
rows = [[f"{i+1}", f"{w1[i]:+.4f}", f"{post1[i]:.4f}",
         "I组(一级)" if g1[i]==1 else "II组(健将级)"]
        for i in range(len(X0))]
save_table(rows, ["编号","W(x)","后验 P(π1|x)","判别归属"],
           "2-1) 贝叶斯判别结果（p1=p2）", "q2_1_pred.png")
print(f"  I组 {int((g1==1).sum())} 人，II组 {int((g1==2).sum())} 人")

# 判别系数表（报告要写判别函数）
rows = [[COLS[j], f"{f['m1'][j]:.4f}", f"{f['m2'][j]:.4f}",
         f"{f['mbar'][j]:.4f}", f"{f['a'][j]:+.6f}"] for j in range(p)]
save_table(rows, ["变量","I组均值 x1","II组均值 x2","均值中心 (x1+x2)/2","判别系数 a"],
           "2-1) 附表：组均值与线性判别函数系数", "q2_1_coef.png")

# ===== 2-2) 第2问：回代法 + 交叉验证法估计误判概率 =====
_, gr, _ = classify(Xtr, f, 0.5, 0.5)
n12  = int(np.sum((truth==1) & (gr==2)))                 # pi1 误判为 pi2
n21  = int(np.sum((truth==2) & (gr==1)))

cv = np.zeros(n, dtype=int)
for i in range(n):
    Xi = np.delete(Xtr, i, axis=0)
    gi = np.delete(truth, i)
    fi = fit(Xi[gi==1], Xi[gi==2])
    cv[i] = classify(Xtr[i].reshape(1,-1), fi, 0.5, 0.5)[1][0]
n12c = int(np.sum((truth==1) & (cv==2)))
n21c = int(np.sum((truth==2) & (cv==1)))

print("\n[2-2] 误判概率估计（针对 2-1 的判别规则，阈值=0）")
p1, p2 = 0.5, 0.5          # 第1问题设先验

rows = [
    ["回代法",     f"{n12}/{n1}", f"{n21}/{n2}", f"{n12/n1:.4f}", f"{n21/n2:.4f}",
     f"{p1*(n12/n1) + p2*(n21/n2):.4f}"],
    ["交叉验证法", f"{n12c}/{n1}", f"{n21c}/{n2}", f"{n12c/n1:.4f}", f"{n21c/n2:.4f}",
     f"{p1*(n12c/n1) + p2*(n21c/n2):.4f}"],
]
save_table(rows, ["方法","n(2|1)","n(1|2)","P(2|1)=n(2|1)/n1","P(1|2)=n(1|2)/n2","平均误判率"],
           "2-2) 回代法与交叉验证法误判概率估计", "q2_2_error.png")
print(f"  回代法      : n(2|1)={n12}, n(1|2)={n21}, 平均误判率={p1*(n12/n1)+p2*(n21/n2):.4f}")
print(f"  交叉验证法  : n*(2|1)={n12c}, n*(1|2)={n21c}, 平均误判率={p1*(n12c/n1)+p2*(n21c/n2):.4f}")
print("  校验：交叉验证 ≥ 回代 ->", "OK" if (n12c+n21c) >= (n12+n21) else "异常，检查留一实现")

# ===== 2-3) 第3问：p1=0.8, p2=0.2 =====
w3, g3, post3 = classify(X0, f, 0.8, 0.2)
thr3 = np.log(0.2 / 0.8)
print(f"\n[2-3] p1=0.8, p2=0.2, 阈值=ln(0.25)={thr3:+.4f}")
rows = [[f"{i+1}", f"{w1[i]:+.4f}", f"{thr3:+.4f}", f"{post3[i]:.4f}",
         "I组(一级)" if g3[i]==1 else "II组(健将级)",
         "改变" if g3[i]!=g1[i] else "不变"] for i in range(len(X0))]
save_table(rows, ["编号","W(x)","判别阈值","后验 P(π1|x)","判别归属","较 2-1"],
           "2-3) 贝叶斯判别结果（p1=0.8, p2=0.2）", "q2_3_pred_p08.png")
print(f"  I组 {int((g3==1).sum())} 人，II组 {int((g3==2).sum())} 人；"
      f"较 2-1 改变 {int(np.sum(g3!=g1))} 人")

rows = [["先验概率", "p1=p2=0.5", "p1=0.8, p2=0.2"],
        ["判别阈值", "0.0000", f"{thr3:+.4f}"],
        ["判入 I 组人数", f"{int((g1==1).sum())}", f"{int((g3==1).sum())}"],
        ["判入 II 组人数", f"{int((g1==2).sum())}", f"{int((g3==2).sum())}"]]
save_table(rows, ["对比项","2-1（等先验）","2-3（不等先验）"],
           "2-3) 附表：两种先验下判别结果对照", "q2_3_compare.png")

print("\n>>> 完成。所有图片在:", OUT)