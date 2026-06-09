#!/usr/bin/env python3
"""
CDSL Sensitivity Analysis — C方案
补充非高斯噪声测试 + 参数敏感性扫描 + 假设违反测试
输出JSON结果，用于写入论文Section 4
"""

import numpy as np
import json, time, sys

np.random.seed(42)

# ============================================================
# 基础参数（与CDSL论文Scenario A对齐）
# ============================================================
N_BRICKS = 450
N_RUNS = 200

# 真实施工偏差 δ ~ exponential(scale=1mm)
true_delta = np.random.exponential(scale=1.0, size=(N_RUNS, N_BRICKS))
true_delta = np.clip(true_delta, 0, 10)  # 上限10mm

# BIM设计位置（简化为一维，沿墙长方向）
bim_pos = np.linspace(0, 3600, N_BRICKS)  # 3.6m墙


def run_cdsl_decoupling(eta_robot, nu_sigma=1.0, L=3, m_ref=10):
    """
    运行CDSL解耦（Method 1 + 3）
    返回: raw_rmse, cdsl_rmse, suppression_pct
    """
    # η_robot: 每块砖的定位误差 (N_RUNS, N_BRICKS)
    # 原始观测: z = S_des + δ + η_robot + ν
    raw_obs = bim_pos[np.newaxis, :] + true_delta + eta_robot + np.random.normal(0, nu_sigma, size=(N_RUNS, N_BRICKS))

    # Method 1: 参考点校准
    ref_indices = np.linspace(0, N_BRICKS-1, m_ref, dtype=int)
    eta_hat_ref = np.mean(eta_robot[:, ref_indices], axis=1)  # (N_RUNS,)

    # Method 3: 悬停重复测量 L次
    repeated = np.stack([
        bim_pos[np.newaxis, :] + true_delta + eta_robot + np.random.normal(0, nu_sigma, size=(N_RUNS, N_BRICKS))
        for _ in range(L)
    ], axis=-1)
    z_mean = np.mean(repeated, axis=-1)  # (N_RUNS, N_BRICKS)

    # 共模误差分离
    eta_hat_cm = np.mean(z_mean - bim_pos[np.newaxis, :], axis=1)  # (N_RUNS,)

    # 融合: Method 1 + 3
    eta_hat = 0.5 * eta_hat_ref[:, np.newaxis] + 0.5 * eta_hat_cm[:, np.newaxis]
    delta_hat = z_mean - bim_pos[np.newaxis, :] - eta_hat

    # RMSE计算
    raw_rmse = np.sqrt(np.mean((raw_obs - bim_pos[np.newaxis, :] - true_delta)**2, axis=1))
    cdsl_rmse = np.sqrt(np.mean((delta_hat - true_delta)**2, axis=1))

    suppression = (1 - np.mean(cdsl_rmse) / np.mean(raw_rmse)) * 100
    return float(np.mean(raw_rmse)), float(np.mean(cdsl_rmse)), float(suppression)


results = {}

# ============================================================
# TEST 1: 非高斯噪声 — 异方差噪声
# 真实传感器噪声可能是异方差的（距离越远误差越大）
# ============================================================
print("TEST 1: Heteroscedastic noise (non-Gaussian)...")

# 基准: 高斯噪声 baseline
eta_baseline = np.random.normal(8, 2, size=(N_RUNS, N_BRICKS))
raw_rmse, cdsl_rmse, supp = run_cdsl_decoupling(eta_baseline)
results["baseline_gaussian"] = {
    "raw_rmse": raw_rmse, "cdsl_rmse": cdsl_rmse, "suppression": supp,
    "description": "Gaussian η ~ N(8,2), ν ~ N(0,1)"
}

# 异方差: 误差随砖号增大（距离校准原点越远）
eta_het = np.random.normal(8, 2, size=(N_RUNS, N_BRICKS)) * (1 + 0.5 * np.arange(N_BRICKS) / N_BRICKS)
raw_rmse, cdsl_rmse, supp = run_cdsl_decoupling(eta_het)
results["heteroscedastic"] = {
    "raw_rmse": raw_rmse, "cdsl_rmse": cdsl_rmse, "suppression": supp,
    "description": "Heteroscedastic η: σ increases 50% along wall"
}

# 拉普拉斯噪声（厚尾）
eta_laplace = np.random.laplace(8, 2, size=(N_RUNS, N_BRICKS))
raw_rmse, cdsl_rmse, supp = run_cdsl_decoupling(eta_laplace)
results["laplace_noise"] = {
    "raw_rmse": raw_rmse, "cdsl_rmse": cdsl_rmse, "suppression": supp,
    "description": "Laplace η (heavy-tailed, scale=2)"
}

# 突发跳变（传感器瞬间失灵）
eta_spike = np.random.normal(8, 2, size=(N_RUNS, N_BRICKS))
spike_mask = np.random.random((N_RUNS, N_BRICKS)) < 0.05  # 5%概率跳变
eta_spike[spike_mask] += np.random.normal(0, 20, size=np.sum(spike_mask))
raw_rmse, cdsl_rmse, supp = run_cdsl_decoupling(eta_spike)
results["spike_fault"] = {
    "raw_rmse": raw_rmse, "cdsl_rmse": cdsl_rmse, "suppression": supp,
    "description": "5% sensor spike faults (η jumps +20mm)"
}

print(f"  Gaussian baseline: raw={results['baseline_gaussian']['raw_rmse']:.2f}mm, "
      f"CDSL={results['baseline_gaussian']['cdsl_rmse']:.2f}mm, "
      f"supp={results['baseline_gaussian']['suppression']:.1f}%")

# ============================================================
# TEST 2: 参数敏感性 — 传感器精度扫描
# ============================================================
print("\nTEST 2: Sensor noise sensitivity scan...")

noise_levels = [0.5, 1.0, 2.0, 5.0]
sensor_sensitivity = {}
for nu_sigma in noise_levels:
    eta = np.random.normal(8, 2, size=(N_RUNS, N_BRICKS))
    raw, cdsl, supp = run_cdsl_decoupling(eta, nu_sigma=nu_sigma)
    sensor_sensitivity[f"ν_σ={nu_sigma}mm"] = {
        "raw_rmse": raw, "cdsl_rmse": cdsl, "suppression": supp
    }
results["sensor_sensitivity"] = sensor_sensitivity
print(f"  σ=0.5mm: {sensor_sensitivity['ν_σ=0.5mm']['cdsl_rmse']:.2f}mm | "
      f"σ=1.0mm: {sensor_sensitivity['ν_σ=1.0mm']['cdsl_rmse']:.2f}mm | "
      f"σ=2.0mm: {sensor_sensitivity['ν_σ=2.0mm']['cdsl_rmse']:.2f}mm | "
      f"σ=5.0mm: {sensor_sensitivity['ν_σ=5.0mm']['cdsl_rmse']:.2f}mm")

# ============================================================
# TEST 3: 参考点数量m的影响
# ============================================================
print("\nTEST 3: Reference point count sensitivity...")

ref_points = [3, 5, 10, 20, 50]
ref_sensitivity = {}
for m in ref_points:
    eta = np.random.normal(8, 2, size=(N_RUNS, N_BRICKS))
    raw, cdsl, supp = run_cdsl_decoupling(eta, m_ref=m)
    ref_sensitivity[f"m_ref={m}"] = {
        "raw_rmse": raw, "cdsl_rmse": cdsl, "suppression": supp
    }
results["ref_sensitivity"] = ref_sensitivity
print(f"  m=3: {ref_sensitivity['m_ref=3']['cdsl_rmse']:.2f}mm | "
      f"m=5: {ref_sensitivity['m_ref=5']['cdsl_rmse']:.2f}mm | "
      f"m=10: {ref_sensitivity['m_ref=10']['cdsl_rmse']:.2f}mm | "
      f"m=20: {ref_sensitivity['m_ref=20']['cdsl_rmse']:.2f}mm | "
      f"m=50: {ref_sensitivity['m_ref=50']['cdsl_rmse']:.2f}mm")

# ============================================================
# TEST 4: 假设违反 — Method 3的common-mode error假设被违反
# η_robot在不同砖之间存在显著变化（非共模）
# ============================================================
print("\nTEST 4: Common-mode assumption violation (Method 3)...")

# 场景: η_robot是空间相关的（越远的砖误差变化越大）
eta_non_common = np.random.normal(8, 2, size=(N_RUNS, N_BRICKS))
# 加入空间趋势: 从左到右，η逐渐漂移
spatial_drift = np.linspace(0, 5, N_BRICKS)  # 向右漂移5mm
eta_non_common += spatial_drift[np.newaxis, :]

raw_rmse, cdsl_rmse, supp = run_cdsl_decoupling(eta_non_common, L=3)
results["common_mode_violated"] = {
    "raw_rmse": raw_rmse, "cdsl_rmse": cdsl_rmse, "suppression": supp,
    "description": "η has spatial drift (5mm along wall) — violates Method 3 common-mode assumption"
}
print(f"  Spatial drift η: raw={raw_rmse:.2f}mm, CDSL={cdsl_rmse:.2f}mm, "
      f"supp={supp:.1f}%")

# ============================================================
# TEST 5: 多重噪声源叠加（最真实的场景模拟）
# ============================================================
print("\nTEST 5: Combined realistic noise sources...")

eta_combined = (
    np.random.normal(8, 2, size=(N_RUNS, N_BRICKS))  # 基础定位误差
    + 0.3 * np.random.normal(0, 3, size=(N_RUNS, 1)) * np.ones(N_BRICKS)  # 批次间变化
    + 0.2 * bim_pos[np.newaxis, :] / 1000  # 与距离相关的系统误差
    + np.random.exponential(0.5, size=(N_RUNS, N_BRICKS))  # 偶发大幅误差
)
# 5% 传感器故障
spike_mask = np.random.random((N_RUNS, N_BRICKS)) < 0.05
eta_combined[spike_mask] += np.random.normal(0, 15, size=np.sum(spike_mask))

raw_rmse, cdsl_rmse, supp = run_cdsl_decoupling(eta_combined)
results["combined_realistic"] = {
    "raw_rmse": raw_rmse, "cdsl_rmse": cdsl_rmse, "suppression": supp,
    "description": "Combined: Gaussian η + batch variation + distance-dependent + exponential outliers + 5% spikes"
}
print(f"  Combined: raw={raw_rmse:.2f}mm, CDSL={cdsl_rmse:.2f}mm, "
      f"supp={supp:.1f}%")

# ============================================================
# 保存结果
# ============================================================
output_path = "/opt/data/hermes_shared/p1_final/cdsl_sensitivity_results.json"
with open(output_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n✅ Results saved to {output_path}")
print(f"\n=== 摘要 ===")
print(f"Baseline (Gaussian):     {results['baseline_gaussian']['suppression']:.1f}% suppression")
print(f"Heteroscedastic:         {results['heteroscedastic']['suppression']:.1f}%")
print(f"Laplace (heavy-tailed):  {results['laplace_noise']['suppression']:.1f}%")
print(f"Spike faults (5%):       {results['spike_fault']['suppression']:.1f}%")
print(f"Common-mode violated:    {results['common_mode_violated']['suppression']:.1f}%")
print(f"Combined realistic:      {results['combined_realistic']['suppression']:.1f}%")
