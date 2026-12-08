# -*- coding: utf-8 -*-
"""Biophysical inter-contact spacing (1-step 2 mm, 2-step 4 mm, 3-step 6 mm) in the
clean left hemisphere and centre-matched skip-1 dorsal-minus-ventral contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

A = Path(r"./project_root\_audit")
f = pd.read_csv(A / "features_long.csv")
lb = f[f.feature == "log_beta"]

rows = []
sum_rows = []
for st in ["off", "on"]:
    sub = lb[lb.state == st].pivot_table(index="patient", columns=["method", "channel"], values="value")
    for pid in sub.index:
        for meth in ["M3", "M4"]:
            s1 = float(sub.loc[pid, (meth, 6)])  # 7+6- (1 step)
            s2 = float(0.5 * (sub.loc[pid, (meth, 4)] + sub.loc[pid, (meth, 5)]))  # mean(5+7-, 6+8-) (2 steps)
            s3 = float(sub.loc[pid, (meth, 7)])  # 8+5- (3 steps)
            dv_l = float(sub.loc[pid, (meth, 5)] - sub.loc[pid, (meth, 4)])  # 6+8- minus 5+7-
            dv_r = float(sub.loc[pid, (meth, 1)] - sub.loc[pid, (meth, 0)])  # 2+4- minus 1+3-
            rows.append(dict(patient=pid, state=st, method=meth,
                             step1_log_beta=s1, step2_log_beta=s2, step3_log_beta=s3,
                             dv_left=dv_l, dv_right=dv_r))
        dv_l_m1 = float(sub.loc[pid, ("M1", 6)] - sub.loc[pid, ("M1", 5)])  # C7 - C6
        dv_r_m1 = float(sub.loc[pid, ("M1", 2)] - sub.loc[pid, ("M1", 1)])  # C3 - C2
        rows.append(dict(patient=pid, state=st, method="M1",
                         step1_log_beta=np.nan, step2_log_beta=np.nan, step3_log_beta=np.nan,
                         dv_left=dv_l_m1, dv_right=dv_r_m1))

df_sp = pd.DataFrame(rows)
df_sp.to_csv(A / "bipolar_spacing_depth.csv", index=False)

for st in ["off", "on"]:
    d = df_sp[df_sp.state == st]
    m1 = d[d.method == "M1"].sort_values("patient")
    m3 = d[d.method == "M3"].sort_values("patient")
    m4 = d[d.method == "M4"].sort_values("patient")
    for meth, dm in [("M3", m3), ("M4", m4)]:
        sum_rows.append(dict(
            state=st, method=meth,
            step1_med=float(dm.step1_log_beta.median()),
            step1_iqr=float(dm.step1_log_beta.quantile(0.75) - dm.step1_log_beta.quantile(0.25)),
            step2_med=float(dm.step2_log_beta.median()),
            step2_iqr=float(dm.step2_log_beta.quantile(0.75) - dm.step2_log_beta.quantile(0.25)),
            step3_med=float(dm.step3_log_beta.median()),
            step3_iqr=float(dm.step3_log_beta.quantile(0.75) - dm.step3_log_beta.quantile(0.25)),
            p_1v2=float(wilcoxon(dm.step1_log_beta, dm.step2_log_beta).pvalue),
            p_2v3=float(wilcoxon(dm.step2_log_beta, dm.step3_log_beta).pvalue),
            p_1v3=float(wilcoxon(dm.step1_log_beta, dm.step3_log_beta).pvalue),
            p_m3_vs_m4_step2=float(wilcoxon(m3.step2_log_beta, m4.step2_log_beta).pvalue),
            dv_left_med=float(dm.dv_left.median()),
            dv_left_m1_med=float(m1.dv_left.median()),
            p_m3_vs_m4_dv_left=float(wilcoxon(m3.dv_left, m4.dv_left).pvalue),
            dv_right_med=float(dm.dv_right.median()),
            p_m3_vs_m4_dv_right=float(wilcoxon(m3.dv_right, m4.dv_right).pvalue),
        ))

df_sum = pd.DataFrame(sum_rows)
df_sum.to_csv(A / "bipolar_spacing_summary.csv", index=False)
print(df_sum.round(4).to_string(index=False))
