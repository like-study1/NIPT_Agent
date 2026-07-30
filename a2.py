import re, os, warnings, math, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.utils import resample
from matplotlib import font_manager
try:
    from . import viz as viz
except Exception:
    import viz as viz
warnings.filterwarnings("ignore")
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.width', 160)

# --------------------------- 核心参数设置 ---------------------------
PATH = r"F:\python_train\math\附件.xlsx"
SHEET = "男胎检测数据"

# 决策与约束变量
DETECT_WIN = (10.0, 25.0)  
P0 = 0.95                  
NMIN = 25                  
K_FIXED = 5             
LAMBDA_PENALTY = 0.4      
NUM_BINS = 12              
# 鲁棒与灵敏度参数
EPS_THRESHOLDS = [3.5, 4.0, 4.5]  
BOOT_N = 500 
FAIL_METRIC = {"AA": 0.15, "M": 0.80, "N": 0.25} 
FAIL_BUFFER_RULE = [(0.10, 0.0), (0.20, 0.5), (1.01, 1.0)] 
# 导出与绘图参数
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
OUT_DIR = "./q2_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------- 期望风险函数参数 ---------------------------
RISK_WEIGHTS = (1.0, 3.0, 8.0)  # (w1, w2, w3)
RISK_KNOTS = {
    'early_hi': 12.0, 
    'mid_lo': 13.0,    
    'mid_hi': 27.0,    
    'late_lo': 28.0   
}

def parse_week(x):
    """孕周格式统一转换为周数"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower() 
    
    if 'w+' in s:
        parts = s.split('w+')
        weeks = int(parts[0])
        days = int(parts[1])
        return weeks + days / 7.0
    elif 'w' in s:
        weeks = int(s.replace('w', ''))
        return float(weeks)

def load_and_prepare(PATH, SHEET):
    a0 = pd.read_excel(PATH, sheet_name=SHEET)

    col_id  = "孕妇代码"                    # B列
    col_t   = "检测孕周"                    # J列
    col_bmi = "孕妇BMI"                     # K列
    col_y   = "Y染色体浓度"                 # V列
    col_I   = "检测抽血次数"                # I列
    col_AA  = "被过滤掉读段数的比例"        # AA列
    col_M   = "在参考基因组上比对的比例"    # M列
    col_N   = "重复读段的比例"              # N列
    
    # 检查必需列
    required_cols = [col_id, col_t, col_bmi, col_y]
    missing_cols = [col for col in required_cols if col not in a0.columns]
    if missing_cols:
        raise ValueError(f"缺失必需列: {missing_cols}")
    
    # 构建列映射
    keep = {'id': col_id, 't_raw': col_t, 'bmi': col_bmi, 'Ypct': col_y}
    if col_I in a0.columns:
        keep['I'] = col_I
    if col_AA in a0.columns:
        keep['AA'] = col_AA
    if col_M in a0.columns:
        keep['M'] = col_M
    if col_N in a0.columns:
        keep['N'] = col_N
    
    da = a0[list(keep.values())].rename(columns={v:k for k,v in keep.items()})
    da['t'] = da['t_raw'].apply(parse_week)
    y99 = pd.to_numeric(da['Ypct'], errors='coerce').dropna().quantile(0.99)
    Y = pd.to_numeric(da['Ypct'], errors='coerce')
    da['Ypct'] = (Y*100.0 if y99<=1.5 else Y).clip(lower=0)
    
    # 清洗
    da = da[(da['t'].between(8, 30)) & da['bmi'].between(12, 60)]
    
    # 质量指标比对比例、重复读段数值化
    for c in ['I','AA','M','N']:
        if c in da.columns:
            da[c] = pd.to_numeric(da[c], errors='coerce')
    
    return da

def build_subject_Tstar(df, threshold=4.0, win=DETECT_WIN):
    out = []
    for pid, g0 in df.groupby('id'):
        g0 = g0.sort_values('t')
        bmi = np.nanmedian(g0['bmi'])
        g_inwin = g0[(g0['t']>=win[0]) & (g0['t']<=max(win[1], g0['t'].max()+1e-9))]
        hit = g_inwin[g_inwin['Ypct'] >= threshold]
        if len(hit)>0:
            t_event = float(hit['t'].iloc[0])
            event = 1
            duration = t_event
        else:
            t_last = float(g0['t'].max())
            event = 0
            duration = t_last
        I = np.nanmax(g0['I']) if 'I' in g0 else np.nan
        AA_bad = np.nanmean((g0['AA']>=FAIL_METRIC['AA']).astype(float)) if 'AA' in g0 else np.nan
        M_bad  = np.nanmean((g0['M']< FAIL_METRIC['M']).astype(float))  if 'M'  in g0 else np.nan
        N_bad  = np.nanmean((g0['N']>=FAIL_METRIC['N']).astype(float)) if 'N'  in g0 else np.nan
        fail_flags = [x for x in [AA_bad, M_bad, N_bad] if not math.isnan(x)]
        q_fail = float(np.mean(fail_flags)) if len(fail_flags)>0 else 0.0
        if not math.isnan(I) and I>=2: q_fail = max(q_fail, 0.25)

        out.append({
            'id': pid, 'BMI': bmi, 'duration': duration, 'event': event,
            't_first': float(g0['t'].min()), 't_last': float(g0['t'].max()),
            'q_fail': q_fail
        })
    sub = pd.DataFrame(out).dropna(subset=['BMI','duration'])
    sub = sub[sub['duration']>=8]
    return sub

def fit_cox_on_BMI(sub_df):
    """
    仅以 BMI 作为协变量拟合 CoxPH，得到 S(t|BMI)
    """
    d1 = sub_df[['duration','event','BMI']].copy()
    d1['BMI_z'] = (d1['BMI'] - d1['BMI'].mean())/d1['BMI'].std()
    cph = CoxPHFitter()
    cph.fit(d1, duration_col='duration', event_col='event', formula="BMI_z")
    return cph, d1['BMI'].values, d1['BMI_z'].values

def S_t_given_BMI(cph, bmi_values, t_grid, bmi_ref_mean, bmi_ref_std):
    """
    用拟合的 CoxPH 计算给定若干 BMI 的 S(t|BMI)，并返回组平均的 F(t)
    """
    b_z = (np.array(bmi_values) - bmi_ref_mean)/bmi_ref_std
    Xb = pd.DataFrame({'BMI_z': b_z})
    sf = cph.predict_survival_function(Xb, times=t_grid)
    # 组平均：对列做均值 -> S_group(t)
    S_group = sf.values.mean(axis=1)
    F_group = 1.0 - S_group
    return F_group  # 与 t_grid 对齐

def quantile_tau_from_F(F_t, t_grid, p0, win=DETECT_WIN):
    """
    返回满足 F(τ)≥p0 的最早 τ；若F(win[1])<p0，则返回None
    """
    mask_win = (t_grid>=win[0]) & (t_grid<=win[1])
    t_w = t_grid[mask_win]; F_w = F_t[mask_win]
    idx = np.where(F_w>=p0)[0]
    if len(idx)==0:
        return None
    return float(t_w[idx[0]])

def bootstrap_lower_F(cph, group_bmi, t_grid, bmi_mean, bmi_std, n_boot=200, alpha=0.05, random_state=42):
    """
    Bootstrap 组内 BMI 抽样，得到 F(t) 的 (1-alpha) 置信下界（逐点）
    """
    rng = np.random.RandomState(random_state)
    F_samples = []
    group_bmi = np.array(group_bmi)
    for b in range(n_boot):
        bmis = resample(group_bmi, replace=True, n_samples=len(group_bmi), random_state=rng)
        Ft = S_t_given_BMI(cph, bmis, t_grid, bmi_mean, bmi_std)
        F_samples.append(Ft)
    F_arr = np.vstack(F_samples)
    # 置信下界：按行分位
    lower = np.quantile(F_arr, q=alpha, axis=0)
    return lower

def failure_buffer(q_fail):
    """
    按proxy给出建议缓冲周数 
    """
    for upper, buf in FAIL_BUFFER_RULE:
        if q_fail < upper:
            return buf
    return FAIL_BUFFER_RULE[-1][1]

# --------------------------- DP分组优化 ---------------------------
def dp_optimize(bmi_values, cph, bmi_mean, bmi_std, P0=0.9, K_fixed=None, lam=0.25,
                nmin=NMIN, num_bins=12, t_grid=None, win=DETECT_WIN, bootN=BOOT_N,
                df_subject=None):
    assert t_grid is not None and df_subject is not None
    # 1) 构造候选bin
    bmi = np.array(bmi_values)
    qs = np.linspace(0, 1, num_bins+1)
    edges = np.unique(np.quantile(bmi, qs))
    if len(edges)<3:
        edges = np.linspace(bmi.min(), bmi.max(), 4)
    dtmp = pd.DataFrame({'BMI': df_subject['BMI'].values})
    dtmp['bin'] = pd.cut(dtmp['BMI'], bins=edges, include_lowest=True, right=False, labels=False)
    dtmp.loc[dtmp['BMI']>=edges[-1], 'bin'] = len(edges)-2

    # 收集每个 bin 的 BMI 列表
    bin_bmis = []
    bin_ids  = []
    for b in range(len(edges)-1):
        idx = dtmp.index[dtmp['bin']==b].tolist()
        if len(idx)==0:
            bin_bmis.append(np.array([]))
            bin_ids.append([])
        else:
            bin_bmis.append(df_subject['BMI'].values[idx])
            bin_ids.append(idx)

    # 2) 预计算 segment(i:j) 的 τ* 与 cost 与统计量
    B = len(edges)-1
    seg = [[None]*(B) for _ in range(B)]  # seg[i][j] = dict or None
    for i in range(B):
        group_idxs = []
        group_bmis = np.array([])
        for j in range(i, B):
            # 增量合并
            group_idxs += bin_ids[j]
            group_bmis = np.concatenate([group_bmis, bin_bmis[j]]) if len(group_bmis)>0 else np.array(bin_bmis[j])
            if len(group_idxs) < nmin: 
                continue
            # 组的 F(t) 及 bootstrap 下界
            if len(group_bmis)==0:
                continue
            F_group = S_t_given_BMI(cph, group_bmis, t_grid, bmi_mean, bmi_std)
            F_lower = bootstrap_lower_F(cph, group_bmis, t_grid, bmi_mean, bmi_std, n_boot=bootN, alpha=(1-P0))
            # 由下界确定 τ*
            tau = quantile_tau_from_F(F_lower, t_grid, p0=P0, win=win)
            if tau is None:
                continue 
            # 组失败率 proxy
            q_fail = float(np.mean(df_subject['q_fail'].values[group_idxs]))
            seg[i][j] = {
                'i': i, 'j': j, 'n': len(group_idxs),
                'bmi_lo': float(edges[i]), 'bmi_hi': float(edges[j+1]),
                'F_group': F_group, 'F_lower': F_lower, 'tau': tau, 'q_fail': q_fail
            }

    # 3) DP
    # 目标：min ∑ tau + lam * (#groups) 
    INF = 1e9
    # dp[k][j] = 覆盖至第 j 个bin（含）且使用 k 组的最小代价
    maxK = (K_fixed if K_fixed else B)
    dp = [[INF]*(B) for _ in range(maxK+1)]
    pre = [[None]*(B) for _ in range(maxK+1)]

    # 初始化 k=1：i=0..j
    for j in range(B):
        if seg[0][j] is not None:
            cost = seg[0][j]['tau']
            if K_FIXED is None:
                cost += LAMBDA_PENALTY 
            dp[1][j] = cost
            pre[1][j] = (0, j)

    # 递推
    for k in range(2, maxK+1):
        for j in range(k-1, B):
            best = INF; best_prev = None
            for i in range(k-2, j):  # 前一段结束在 i，当前段是 i+1..j
                if dp[k-1][i] >= INF: continue
                if seg[i+1][j] is None: continue
                c = dp[k-1][i] + seg[i+1][j]['tau']
                if K_FIXED is None:
                    c += LAMBDA_PENALTY
                if c < best:
                    best = c; best_prev = (i+1, j)
            dp[k][j] = best; pre[k][j] = best_prev

    # 选择最优
    if K_fixed:
        k_star = K_fixed
        j_star = B-1
    else:
        # 选所有 k 的 dp[k][B-1] 最小
        vals = [(k, dp[k][B-1]) for k in range(1, maxK+1)]
        k_star, _ = min(vals, key=lambda x: x[1])
        j_star = B-1

    # 回溯
    groups = []
    k, j = k_star, j_star
    while k>=1 and j is not None and pre[k][j] is not None:
        i, jj = pre[k][j]
        info = seg[i][jj]
        groups.append(info)
        j = i-1
        k = k-1
    groups = groups[::-1]

    # 单调性微调：确保 τ 非递减
    taus = [g['tau'] for g in groups]
    for idx in range(1, len(taus)):
        if taus[idx] < taus[idx-1]:
            taus[idx] = taus[idx-1]
    for idx, g in enumerate(groups):
        g['tau_mono'] = float(min(max(taus[idx], win[0]), win[1]))

    return groups, edges

# --------------------------- 鲁棒与灵敏度分析 ---------------------------
def robust_and_sensitivity(groups, cph, bmi_mean, bmi_std, t_grid, df_subject):
    rows = []
    for g in groups:
        idxs = []
        # 按照BMI范围重构该组的个体集合
        within = (df_subject['BMI']>=g['bmi_lo']) & (df_subject['BMI']<g['bmi_hi'])
        group_bmi = df_subject.loc[within, 'BMI'].values
        q_fail = float(np.mean(df_subject.loc[within, 'q_fail'].values))
        # 灵敏度。通过"平移事件定义"并重新估计 τ
        tau_base = g['tau_mono']
        # 失败缓冲
        buf = failure_buffer(q_fail)
        tau_robust = float(min(tau_base + buf, DETECT_WIN[1]))
        # Bootstrap 下界处的达标率
        F_lower = g['F_lower']
        F_at_base   = float(np.interp(tau_base, t_grid, F_lower))
        F_at_robust = float(np.interp(tau_robust, t_grid, F_lower))
        rows.append({
            'BMI区间': f"[{g['bmi_lo']:.1f}, {g['bmi_hi']:.1f})",
            '样本量': g['n'],
            'τ*基线(周)': round(tau_base,2),
            'τ*鲁棒(加缓冲,周)': round(tau_robust,2),
            'F_lower(τ*基线)': round(F_at_base,3),
            'F_lower(τ*鲁棒)': round(F_at_robust,3),
            '失败率proxy': round(q_fail,3),
            '缓冲(周)': buf
        })
    res = pd.DataFrame(rows)
    return res

# --------------------------- 期望风险的计算与绘图 ---------------------------
def compute_expected_risk_curve_for_group(cph, group_bmi, tau_grid, bmi_mean, bmi_std,
                                          weights=RISK_WEIGHTS, knots=RISK_KNOTS,
                                          t_eval=None):
    """
    计算某 BMI 组在不同 τ 下的期望风险曲线。
    Risk_k(τ) = w1 * [F(12) - F(τ)]_+ + w2 * [F(27) - F(max{τ,13})]_+ + w3 * S(max{τ,28})
    返回：tau_grid, risk_values, components(dict)
    """
    if t_eval is None:
        t_eval = np.linspace(10, 30, 401)

    # 组平均 F(t)
    F_group = S_t_given_BMI(cph, group_bmi, t_eval, bmi_mean, bmi_std)

    # 常量点值
    F12 = float(np.interp(knots['early_hi'], t_eval, F_group))
    F27 = float(np.interp(knots['mid_hi'], t_eval, F_group))
    # S(max{τ,28})
    S28 = float(1.0 - np.interp(knots['late_lo'], t_eval, F_group))

    # 各 τ 的 F(τ) 与 F(max{τ,13})
    Ftau = np.interp(tau_grid, t_eval, F_group)
    tau_or_13 = np.maximum(tau_grid, knots['mid_lo'])
    Fmax13 = np.interp(tau_or_13, t_eval, F_group)

    # 三段风险分量
    term1 = np.maximum(F12 - Ftau, 0.0)
    term2 = np.maximum(F27 - Fmax13, 0.0)
    term3 = np.ones_like(tau_grid) * S28

    w1, w2, w3 = weights
    risk = w1 * term1 + w2 * term2 + w3 * term3

    components = {
        'term1': term1,
        'term2': term2,
        'term3': term3,
        'F_group': F_group,
        't_eval': t_eval
    }
    return tau_grid, risk, components

def compute_expected_risk_for_all_groups(groups, cph, df_subject, bmi_mean, bmi_std,
                                         weights=RISK_WEIGHTS, knots=RISK_KNOTS):
    """
    为每个 DP 得到的组计算期望风险曲线，找到最优 τ
    返回：risk_df（每组 τ*与最小风险），并在 groups 内写入 'tau_risk','risk_curve','tau_grid'
    """
    rows = []
    tau_grid = np.linspace(DETECT_WIN[0], DETECT_WIN[1], 301)
    for i, g in enumerate(groups):
        within = (df_subject['BMI']>=g['bmi_lo']) & (df_subject['BMI']<g['bmi_hi'])
        group_bmi = df_subject.loc[within, 'BMI'].values
        if len(group_bmi) == 0:
            continue
        t_eval = np.linspace(10, 30, 401)
        taus, risk_vals, comp = compute_expected_risk_curve_for_group(
            cph, group_bmi, tau_grid, bmi_mean, bmi_std, weights, knots, t_eval
        )
        idx = int(np.argmin(risk_vals))
        tau_star = float(taus[idx])
        risk_min = float(risk_vals[idx])
        # 回 groups 
        g['tau_risk'] = tau_star
        g['risk_curve'] = risk_vals
        g['tau_grid'] = taus
        g['risk_components'] = comp
        rows.append({
            '组序号': i+1,
            'BMI区间': f"[{g['bmi_lo']:.1f}, {g['bmi_hi']:.1f})",
            '样本量': g['n'],
            'τ*期望风险(周)': round(tau_star, 2),
            '期望风险最小值': round(risk_min, 3)
        })
    risk_df = pd.DataFrame(rows)
    return risk_df

def create_expected_risk_plot(groups, res_risk):
    viz.create_expected_risk_plot(groups, res_risk, OUT_DIR, risk_knots=RISK_KNOTS)


# --------------------------- 主流程 ---------------------------
def main():
    print("读取与预处理数据 ")
    raw = load_and_prepare(PATH, SHEET)

    print("构建 per-subject T*（首次观测达标或删失）")
    sub = build_subject_Tstar(raw, threshold=4.0, win=DETECT_WIN)

    print("拟合 CoxPH（仅 BMI）以得到 S(t|BMI）")
    cph, all_bmi, all_bmi_z = fit_cox_on_BMI(sub)
    # 终端输出美化
    df_sum = cph.summary.copy()
    df_sum['协变量'] = df_sum.index
    df_sum = df_sum.reset_index(drop=True)
    col_map = {
        'coef': '系数',
        'exp(coef)': '风险比',
        'se(coef)': '系数标准误',
        'coef lower 95%': '系数95%下界',
        'coef upper 95%': '系数95%上界',
        'exp(coef) lower 95%': '风险比95%下界',
        'exp(coef) upper 95%': '风险比95%上界',
        'z': 'z值',
        'p': 'P值',
        '-log2(p)': '-log2(P)'
    }
    df_sum = df_sum.rename(columns={k: v for k, v in col_map.items() if k in df_sum.columns})
    order = ['协变量','风险比','系数','系数标准误','z值','P值','系数95%下界','系数95%上界','风险比95%下界','风险比95%上界','-log2(P)']
    order = [c for c in order if c in df_sum.columns]
    df_show = df_sum[order].copy().round(3)
    print("\n=== CoxPH 模型摘要 ===")
    print(df_show.to_string(index=False, col_space=10))

    # 时间网格
    t_grid = np.linspace(10, 25, 301)
    bmi_mean, bmi_std = sub['BMI'].mean(), sub['BMI'].std()

    print("在 BMI 轴做 DP 分组与 τ* 优化（机会约束+bootstrap下界）")
    groups, edges = dp_optimize(
        bmi_values=all_bmi, cph=cph, bmi_mean=bmi_mean, bmi_std=bmi_std,
        P0=P0, K_fixed=K_FIXED, lam=LAMBDA_PENALTY,
        nmin=NMIN, num_bins=NUM_BINS, t_grid=t_grid, win=DETECT_WIN,
        bootN=BOOT_N, df_subject=sub
    )

    # 结果表
    print("计算鲁棒/失败缓冲与摘要表")
    res = robust_and_sensitivity(groups, cph, bmi_mean, bmi_std, t_grid, sub)
    print("\n=== 建议分组与时点（仅BMI, 机会约束） ===")
    print(res.to_string(index=False))
    print("\n计算以组级期望风险为目标的最优 τ ")
    res_risk = compute_expected_risk_for_all_groups(groups, cph, sub, bmi_mean, bmi_std,
                                                   weights=RISK_WEIGHTS, knots=RISK_KNOTS)
    if len(res_risk) == len(res):
        res['τ*期望风险(周)'] = res_risk['τ*期望风险(周)'].values
        res['期望风险最小值'] = res_risk['期望风险最小值'].values
    print("\n=== 期望风险目标（每组最优τ与最小风险） ===")
    if not res_risk.empty:
        print(res_risk.to_string(index=False))
    res_path = viz.savepath_cn(OUT_DIR, "q2_groups_recommendations.csv")
    res.to_csv(res_path, index=False, encoding="utf-8-sig")
    print(f"\n已导出结果表：{res_path}")

# ---------- 可视化 ----------
    print("开始生成完整可视化图表")
    viz.create_enhanced_visualizations(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, OUT_DIR, P0,
                                       s_t_given_bmi_fn=S_t_given_BMI)
    # 期望风险目标图
    viz.create_expected_risk_plot(groups, res_risk, OUT_DIR, risk_knots=RISK_KNOTS)
def create_basic_plots(sub, cph, groups, res, t_grid, bmi_mean, bmi_std):
    viz.create_basic_plots(sub, res, OUT_DIR)
def create_enhanced_visualizations(sub, cph, groups, res, t_grid, bmi_mean, bmi_std):
    viz.create_enhanced_visualizations(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, OUT_DIR, P0,
                                       s_t_given_bmi_fn=S_t_given_BMI)
def create_model_results_dashboard(sub, cph, groups, res, t_grid, bmi_mean, bmi_std):
    """创建模型结果分析仪表板"""
    viz.create_model_results_dashboard(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, OUT_DIR, P0,
                                       s_t_given_bmi_fn=S_t_given_BMI)
def create_survival_analysis_dashboard(groups, t_grid, res):
    """创建生存分析专业仪表板"""
    viz.create_survival_analysis_dashboard(groups, t_grid, res, OUT_DIR, P0)
def create_risk_assessment_dashboard(sub, res):
    """创建风险评估仪表板"""
    viz.create_risk_assessment_dashboard(sub, res, OUT_DIR)
def create_additional_professional_charts(sub, cph, groups, res, t_grid, bmi_mean, bmi_std):
    """创建专业图表"""
    viz.create_additional_professional_charts(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, OUT_DIR)
def create_exploratory_dashboard(sub):
    """创建数据探索性分析仪表板"""
    viz.create_exploratory_dashboard(sub, OUT_DIR)
if __name__ == "__main__":
    main()