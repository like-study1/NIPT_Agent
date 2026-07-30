import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec
try:
    import seaborn as sns
    USE_SNS = True
except Exception:
    USE_SNS = False


def setup_chinese_theme(font_family: str = 'SimHei') -> None:
    plt.rcParams['axes.unicode_minus'] = False
    if USE_SNS:
        sns.set_theme(style='whitegrid', context='talk', font=font_family)
    else:
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams['font.sans-serif'] = [font_family]


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# -------- 文件名中文本地化工具 --------
FNAME_ZH = {
    # a1
    'dist_bmi': 'BMI分布',
    'dist_t': '孕周分布',
    'dist_Ypct': 'Y染色体浓度分布',
    'Ypct_vs_t_lowess': 'Y浓度_孕周_LOWESS',
    'facet_Ypct_vs_t_by_BMI': '按BMI分组_Y浓度与孕周',
    'kde_t_vs_bmi': '孕周_BMI二维密度',
    'resid_vs_fitted': '残差_拟合值',
    'ridge_coef_importance': '系数重要性',
    'vif_bar': 'VIF多重共线性',
    'gc_vs_Ypct': 'GC含量与Y浓度',
    'F_t_by_BMI_multifactor': '不同BMI分位_Ft',

    # a2
    'expected_risk_objective': '期望风险目标',
    'BMI_distribution': 'BMI分布',
    'group_recommendations': '分组推荐时点',
    '02_model_results_dashboard': '02_模型结果仪表板',
    '03_survival_analysis_dashboard': '03_生存分析仪表板',
    '04_risk_assessment_dashboard': '04_风险评估仪表板',

    # a3
    'risk_heatmap_overall': '总体期望风险热图',
    'qfail_and_buffers': '失败率与缓冲量',
    'F_LCB_by_group': '各组鲁棒下界曲线',

    # a4 可视化
    'ROC_CV': 'ROC曲线_CV',
    'PR_CV': 'PR曲线_CV',
    'Reliability_CV': '可靠性曲线_CV',
    'Confusion_CV': '混淆矩阵_CV',
    'Threshold_Recall_FPR_CV': '阈值_召回_FPR_CV',
    'Probability_Distribution': '概率分布',
    'Triage_Bar': '三段分流条形图',
    'Feature_Distributions': '特征分布',
    'Scatter_Prob_vs_Features': '概率_特征散点',
    'Correlation_Heatmap': '相关性热力图',
    'QC_Reason_Bar': '质控否决理由Top10',
    'ZFlag_vs_Label_Heatmap': '基线候选_vs_标签热力图',

    # 文本/表格文件
    'q2_groups_recommendations': '分组建议',
    'q3_groups_recommendations': '分组与推荐时点',
}


def _localized_basename(name_or_filename: str) -> (str, str):
    base, ext = os.path.splitext(name_or_filename)
    if ext == '':
        ext = '.png'
    zh_base = FNAME_ZH.get(base, base)
    return zh_base, ext


def savepath_cn(out_dir: str, name_or_filename: str) -> str:
    ensure_dir(out_dir)
    zh_base, ext = _localized_basename(name_or_filename)
    return os.path.join(out_dir, f"{zh_base}{ext}")


def savefig(out_dir: str, name: str) -> None:
    ensure_dir(out_dir)
    path = savepath_cn(out_dir, f"{name}.png")
    plt.savefig(path, dpi=220, bbox_inches='tight')
    print(f"[保存] {path}")



# --------------------------- a1可视化 ---------------------------=
LABEL_MAP_A1 = {
    't': '孕周',
    'bmi': 'BMI',
    'M': '在参考基因组上比对的比例',
    'N': '重复读段比例',
    'AA': '被过滤掉读段数的比例',
    'gc': 'GC 含量',
    'L': '原始读段数',
    'O': '唯一比对的读段数',
    't:bmi': '孕周×BMI',
}


def visualize_a1(main: pd.DataFrame,
                 m2_nc=None,
                 ridge_final=None,
                 X_available=None,
                 scaler=None,
                 fig_dir: str = "q1_outputs") -> None:
    setup_chinese_theme()
    ensure_dir(fig_dir)

    if main is None or len(main) == 0:
        print("可视化提示:main 数据集为空,跳过绘图。请检查前序数据处理")
        return

    # 直方/核密度: Ypct, t, bmi
    for col, title, unit in [
        ('Ypct', 'Y 染色体浓度分布', '%'),
        ('t', '孕周分布', '周'),
        ('bmi', 'BMI 分布', '')
    ]:
        if col in main.columns and main[col].notna().sum() > 0:
            plt.figure(figsize=(7.5, 5))
            if USE_SNS:
                sns.histplot(main[col].dropna(), kde=True, color='#1f77b4', edgecolor='white', bins=30)
            else:
                plt.hist(main[col].dropna(), bins=30, color='#1f77b4', edgecolor='white', alpha=0.85)
            plt.title(title)
            plt.xlabel(f"{col} ({unit})" if unit else col)
            plt.ylabel("频数")
            savefig(fig_dir, f"dist_{col}")
            plt.close()

    # Y 浓度 vs 孕周 (LOWESS)
    if {'t', 'Ypct'}.issubset(main.columns):
        plt.figure(figsize=(8.5, 6))
        if USE_SNS:
            sns.regplot(data=main, x='t', y='Ypct', lowess=True,
                        scatter_kws=dict(s=18, alpha=0.35, color='#4c72b0'),
                        line_kws=dict(color='#d62728', lw=2.8))
        else:
            plt.scatter(main['t'], main['Ypct'], s=18, alpha=0.35, color='#4c72b0')
            t_bins = np.linspace(main['t'].min(), main['t'].max(), 25)
            gb = main.groupby(pd.cut(main['t'], t_bins, include_lowest=True))['Ypct'].mean().dropna()
            centers = gb.index.map(lambda c: 0.5*(c.left + c.right))
            plt.plot(centers, gb.values, color='#d62728', lw=2.8)
        plt.axhline(4.0, color='gray', ls='--', lw=1.5, label='4% 阈值')
        plt.title("Y 染色体浓度 vs 孕周(LOWESS)")
        plt.xlabel("孕周(周)")
        plt.ylabel("Y 染色体浓度(%)")
        plt.legend()
        savefig(fig_dir, "Ypct_vs_t_lowess")
        plt.close()

    # 按 BMI 分组的分面图
    if {'t', 'Ypct', 'bmi'}.issubset(main.columns) and USE_SNS:
        main_plot = main.copy()
        bins = [12, 20, 28, 32, 36, 40, 80]
        labels = ['<20', '20-28', '28-32', '32-36', '36-40', '≥40']
        main_plot['BMI组'] = pd.cut(main_plot['bmi'], bins=bins, labels=labels, right=False)
        valid_groups = main_plot['BMI组'].value_counts().sort_index()
        valid_groups = [g for g in valid_groups.index if valid_groups[g] > 5]
        if len(valid_groups) > 0:
            g = sns.lmplot(
                data=main_plot[main_plot['BMI组'].isin(valid_groups)],
                x='t', y='Ypct', col='BMI组', col_wrap=3,
                scatter_kws=dict(s=15, alpha=0.3, color='#4c72b0'),
                lowess=True, height=3.3, aspect=1.1
            )
            for ax in g.axes.flatten():
                ax.axhline(4.0, color='gray', ls='--', lw=1.2)
                ax.set_xlabel("孕周(周)")
                ax.set_ylabel("Y 浓度(%)")
            plt.suptitle("按 BMI 分组的 Y 浓度 vs 孕周(LOWESS)", y=1.02)
            savefig(fig_dir, "facet_Ypct_vs_t_by_BMI")
            plt.close()

    # 孕周 vs BMI 二维密度
    if {'t', 'bmi'}.issubset(main.columns):
        plt.figure(figsize=(8, 6))
        if USE_SNS:
            sns.kdeplot(data=main, x='t', y='bmi', fill=True, levels=30, cmap='rocket', thresh=0.05, alpha=0.95)
        else:
            plt.hexbin(main['t'], main['bmi'], gridsize=35, cmap='viridis')
            cb = plt.colorbar(); cb.set_label('计数')
        plt.title("孕周 vs BMI 的二维密度")
        plt.xlabel("孕周(周)")
        plt.ylabel("BMI")
        savefig(fig_dir, "kde_t_vs_bmi")
        plt.close()

    # OLS(full) 残差诊断
    if m2_nc is not None:
        fitted = pd.Series(m2_nc.fittedvalues, name='拟合值')
        resid = pd.Series(m2_nc.resid, name='残差')
        plt.figure(figsize=(7.8, 5.8))
        if USE_SNS:
            sns.scatterplot(x=fitted, y=resid, s=22, alpha=0.4)
        else:
            plt.scatter(fitted, resid, s=22, alpha=0.4)
        plt.axhline(0, color='gray', lw=1.0)
        plt.title('残差-拟合值')
        plt.xlabel('拟合值')
        plt.ylabel('残差')
        savefig(fig_dir, "resid_vs_fitted")
        plt.close()

    # 岭回归系数重要性
    if ridge_final is not None and scaler is not None and X_available is not None and len(X_available) > 0:
        coefs = pd.Series(ridge_final.coef_, index=list(X_available))
        imp = coefs.reindex(coefs.abs().sort_values(ascending=True).index)
        y_labels = [LABEL_MAP_A1.get(k, k) for k in imp.index]
        plt.figure(figsize=(8.0, 6.2))
        colors = ['#2ca02c' if v > 0 else '#d62728' for v in imp.values]
        plt.barh(y_labels, imp.values, color=colors, alpha=0.9)
        plt.axvline(0, color='gray', lw=1.2)
        plt.title("岭回归(标准化特征)系数大小")
        plt.xlabel("系数(可比较重要性)")
        savefig(fig_dir, "ridge_coef_importance")
        plt.close()

    # VIF 多重共线性
    try:
        if m2_nc is not None:
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            X = m2_nc.model.exog
            names = m2_nc.model.exog_names
            mask = [i for i, n in enumerate(names) if n.lower() not in ('intercept', 'const')]
            vif_df = pd.DataFrame({
                "变量": [names[i] for i in mask],
                "VIF": [variance_inflation_factor(X, i) for i in mask]
            }).sort_values("VIF", ascending=True)
            vif_df["变量_cn"] = vif_df["变量"].map(lambda s: LABEL_MAP_A1.get(s, s))
            plt.figure(figsize=(8.2, 6.0))
            if USE_SNS:
                sns.barplot(data=vif_df, x='VIF', y='变量_cn', color='#4c72b0', alpha=0.9)
            else:
                plt.barh(vif_df['变量_cn'], vif_df['VIF'], color='#4c72b0', alpha=0.9)
            plt.title("VIF 多重共线性指标")
            savefig(fig_dir, "vif_bar")
            plt.close()
    except Exception as e:
        print(f"VIF 绘图跳过:{e}")

    # GC 含量 vs Y 浓度
    if {'gc', 'Ypct'}.issubset(main.columns):
        plt.figure(figsize=(7.8, 5.8))
        if USE_SNS:
            sns.scatterplot(data=main, x='gc', y='Ypct', s=18, alpha=0.4, color='#4c72b0')
            sns.regplot(data=main, x='gc', y='Ypct', scatter=False, lowess=True, color='#d62728', line_kws=dict(lw=2.2))
        else:
            plt.scatter(main['gc'], main['Ypct'], s=18, alpha=0.4, color='#4c72b0')
        plt.title("GC 含量 vs Y 染色体浓度")
        plt.xlabel("GC 含量(比例)")
        plt.ylabel("Y 浓度(%)")
        savefig(fig_dir, "gc_vs_Ypct")
        plt.close()

    print(f"所有可视化已完成并保存到 ./{fig_dir} 文件夹")


# --------------------------- a2可视化 ---------------------------=
def create_expected_risk_plot(groups, res_risk, out_dir: str, risk_knots: dict):
    if len(groups) == 0:
        return
    ensure_dir(out_dir)
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 1, figure=fig, hspace=0.25)
    fig.suptitle('以组级期望风险为目标的分析', fontsize=20, fontweight='bold', y=0.98)

    # 风险曲线
    ax1 = fig.add_subplot(gs[0, 0])
    colors = plt.cm.tab10(np.linspace(0, 1, len(groups)))
    for i, g in enumerate(groups):
        if 'tau_grid' not in g:
            continue
        ax1.plot(g['tau_grid'], g['risk_curve'], color=colors[i], linewidth=3,
                 label=f"组{i+1}: [{g['bmi_lo']:.1f},{g['bmi_hi']:.1f})")
        ax1.axvline(g.get('tau_risk', np.nan), color=colors[i], linestyle='--', linewidth=2, alpha=0.8)
    ax1.set_xlabel('推荐检测孕周 τ (周)', fontweight='bold')
    ax1.set_ylabel('期望风险值', fontweight='bold')
    ax1.set_title('各组期望风险曲线及最优 τ*', fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax1.axvline(risk_knots['early_hi'], color='gray', linestyle=':', alpha=0.7)
    ax1.axvline(risk_knots['mid_lo'], color='gray', linestyle=':', alpha=0.7)
    ax1.axvline(risk_knots['mid_hi'], color='gray', linestyle=':', alpha=0.7)
    ax1.grid(True, alpha=0.3)

    # 最小期望风险值
    ax3 = fig.add_subplot(gs[1, 0])
    x_pos = np.arange(len(res_risk))
    bars2 = ax3.bar(x_pos, res_risk['期望风险最小值'], color='salmon', alpha=0.85, edgecolor='black')
    for i, b in enumerate(bars2):
        ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                 f"{res_risk.iloc[i]['期望风险最小值']:.2f}", ha='center', va='bottom', fontweight='bold')
    ax3.set_title('各组最小期望风险', fontweight='bold')
    ax3.set_xlabel('分组', fontweight='bold')
    ax3.set_ylabel('期望风险', fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'组{i+1}' for i in range(len(res_risk))])
    ax3.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(savepath_cn(out_dir, "expected_risk_objective.png"),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_basic_plots(sub, res, out_dir: str):
    ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(sub['BMI'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax.set_xlabel('BMI')
    ax.set_ylabel('频数')
    ax.set_title('BMI分布')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath_cn(out_dir, "BMI_distribution.png"), dpi=300, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 6))
    x_pos = range(len(res))
    ax.bar(x_pos, res['τ*基线(周)'], alpha=0.7, label='基线τ*')
    ax.bar(x_pos, res['τ*鲁棒(加缓冲,周)'], alpha=0.7, label='鲁棒τ*')
    ax.set_xlabel('分组')
    ax.set_ylabel('推荐检测孕周')
    ax.set_title('各组推荐检测时点')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'组{i+1}' for i in range(len(res))])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath_cn(out_dir, "group_recommendations.png"), dpi=300, bbox_inches='tight')
    plt.close()


def create_model_results_dashboard(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, out_dir: str, P0: float,
                                   s_t_given_bmi_fn=None):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.28)
    fig.suptitle('模型结果分析仪表板', fontsize=20, fontweight='bold', y=0.97)

    # 1. 不同BMI分位数的F(t)曲线
    ax1 = fig.add_subplot(gs[0, :])
    bmi_percentiles = [10, 25, 50, 75, 90]
    bmi_values = [np.percentile(sub['BMI'], p) for p in bmi_percentiles]
    colors = plt.cm.viridis(np.linspace(0, 1, len(bmi_values)))
    for i, (b, p) in enumerate(zip(bmi_values, bmi_percentiles)):
        if s_t_given_bmi_fn is None:
            continue
        F_b = s_t_given_bmi_fn(cph, [b], t_grid, bmi_mean, bmi_std)
        ax1.plot(t_grid, F_b, linewidth=3, color=colors[i], label=f'BMI P{p} = {b:.1f}', alpha=0.8)
    ax1.axhline(P0, linestyle='--', linewidth=3, color='red', alpha=0.8, label=f'目标概率 {P0}')
    ax1.set_xlabel('孕周 (周)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('累积达标概率 F(t)', fontsize=12, fontweight='bold')
    ax1.set_title('不同BMI分位数下的累积达标概率曲线', fontsize=14, fontweight='bold')
    ax1.legend(frameon=True, fancybox=True, shadow=True, ncol=3)
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#f8f9fa')

    # 2. 分组区间可视化
    ax2 = fig.add_subplot(gs[1, 0])
    y_pos = np.arange(len(res))
    colors_group = plt.cm.Set3(np.linspace(0, 1, len(res)))
    bmi_min = float('inf')
    bmi_max = float('-inf')
    for i, (idx, row) in enumerate(res.iterrows()):
        bmi_range = row['BMI区间']
        parts = bmi_range.replace('[', '').replace(')', '').replace(']', '').split(',')
        b0, b1 = float(parts[0].strip()), float(parts[1].strip())
        bmi_min = min(bmi_min, b0)
        bmi_max = max(bmi_max, b1)
        rect = Rectangle((b0, i-0.3), b1-b0, 0.6, facecolor=colors_group[i], alpha=0.8, edgecolor='black', linewidth=2)
        ax2.add_patch(rect)
        ax2.text((b0+b1)/2, i, f"组{i+1}\n(n={row['样本量']})", ha='center', va='center', fontweight='bold', fontsize=10)
    ax2.set_xlim(bmi_min-2, bmi_max+2)
    ax2.set_ylim(-0.5, len(res)-0.5)
    ax2.set_xlabel('BMI', fontweight='bold')
    ax2.set_ylabel('分组', fontweight='bold')
    ax2.set_title('BMI分组区间', fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. 推荐检测时点对比
    ax3 = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(len(res))
    width = 0.35
    bars1 = ax3.bar(x_pos - width/2, res['τ*基线(周)'], width, label='基线τ*', alpha=0.8, color='skyblue', edgecolor='navy')
    bars2 = ax3.bar(x_pos + width/2, res['τ*鲁棒(加缓冲,周)'], width, label='鲁棒τ*', alpha=0.8, color='lightcoral', edgecolor='darkred')
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        ax3.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height() + 0.2, f"{res.iloc[i]['τ*基线(周)']:.1f}", ha='center', va='bottom', fontweight='bold')
        ax3.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height() + 0.2, f"{res.iloc[i]['τ*鲁棒(加缓冲,周)']:.1f}", ha='center', va='bottom', fontweight='bold')
    ax3.set_xlabel('分组', fontweight='bold')
    ax3.set_ylabel('推荐检测孕周', fontweight='bold')
    ax3.set_title('各组推荐检测时点对比', fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'组{i+1}' for i in range(len(res))])
    ax3.legend(frameon=True, fancybox=True, shadow=True)
    ax3.grid(True, alpha=0.3)

    # 4. 统计信息
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')
    aic_text = (f"AIC (partial): {getattr(cph, 'AIC_partial_', float('nan')):.2f}")
    stats_text = f"""模型统计信息:

样本量: {len(sub)}
事件数: {sub['event'].sum()}
删失率: {(1-sub['event'].mean())*100:.1f}%
Concordance: {getattr(cph, 'concordance_index_', float('nan')):.3f}
Log-likelihood: {getattr(cph, 'log_likelihood_', float('nan')):.2f}
{aic_text}

分组摘要:
总分组数: {len(res)}
平均样本量: {res['样本量'].mean():.0f}
推荐时点范围: {res['τ*基线(周)'].min():.1f}-{res['τ*基线(周)'].max():.1f}周"""
    ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes, fontsize=12, verticalalignment='center', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(savepath_cn(out_dir, "02_model_results_dashboard.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_survival_analysis_dashboard(groups, t_grid, res, out_dir: str, P0: float):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.28)
    fig.suptitle('生存分析专业仪表板', fontsize=20, fontweight='bold', y=0.97)
    colors_surv = plt.cm.tab10(np.linspace(0, 1, len(groups)))
    # 1. 各组生存曲线对比
    ax1 = fig.add_subplot(gs[0, :])
    for i, g in enumerate(groups):
        ax1.plot(t_grid, g['F_group'], color=colors_surv[i], linewidth=3, label=f"组{i+1}: [{g['bmi_lo']:.1f}, {g['bmi_hi']:.1f})", alpha=0.8)
        ax1.axvline(g['tau_mono'], color=colors_surv[i], linestyle=':', linewidth=2, alpha=0.7)
    ax1.axhline(P0, color='red', linestyle='-', linewidth=3, label=f'目标概率 {P0}', alpha=0.8)
    ax1.set_xlabel('孕周 (周)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('累积达标概率 F(t)', fontsize=12, fontweight='bold')
    ax1.set_title('各组累积达标概率曲线对比', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#f8f9fa')
    # 2. 置信下界曲线
    ax2 = fig.add_subplot(gs[1, 0])
    for i, g in enumerate(groups):
        ax2.plot(t_grid, g['F_lower'], color=colors_surv[i], linewidth=3, label=f"组{i+1}下界", alpha=0.8)
        ax2.axvline(g['tau_mono'], color=colors_surv[i], linestyle='--', linewidth=2, alpha=0.7)
    ax2.axhline(P0, color='red', linestyle='-', linewidth=3, label=f'目标概率 {P0}', alpha=0.8)
    ax2.set_xlabel('孕周 (周)', fontweight='bold')
    ax2.set_ylabel('累积达标概率下界', fontweight='bold')
    ax2.set_title('各组置信下界曲线', fontweight='bold')
    ax2.legend(frameon=True, fancybox=True, shadow=True)
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor('#f8f9fa')
    # 3. 风险-时点关系散点图
    ax3 = fig.add_subplot(gs[1, 1])
    risk_data = [g['q_fail'] for g in groups]
    tau_data = [g['tau_mono'] for g in groups]
    sample_sizes = [g['n'] for g in groups]
    if len(tau_data) > 0:
        y_min, y_max = min(tau_data), max(tau_data)
        ax3.set_ylim(y_min - 0.3, y_max + 0.9)
    ax3.margins(x=0.06)
    ax3.scatter(risk_data, tau_data, c=range(len(groups)), cmap='viridis', s=[s*2 for s in sample_sizes], alpha=0.7, edgecolors='black', linewidth=2)
    y_upper = ax3.get_ylim()[1]
    for i, (risk, tau, n) in enumerate(zip(risk_data, tau_data, sample_sizes)):
        y_offset = -14 if tau > y_upper - 0.6 else 10
        ax3.annotate(f'组{i+1}\n(n={n})', (risk, tau), xytext=(10, y_offset), textcoords='offset points', bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7), arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    ax3.set_xlabel('失败率proxy', fontweight='bold')
    ax3.set_ylabel('推荐检测孕周 τ*', fontweight='bold')
    ax3.set_title('风险-时点关系\n(气泡大小=样本量)', fontweight='bold', pad=16)
    ax3.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(savepath_cn(out_dir, "03_survival_analysis_dashboard.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_risk_assessment_dashboard(sub, res, out_dir: str):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)
    fig.suptitle('风险评估与决策支持仪表板', fontsize=18, fontweight='bold', y=0.97)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(sub['q_fail'], bins=20, alpha=0.8, color='coral', edgecolor='darkred')
    ax1.axvline(sub['q_fail'].mean(), color='blue', linestyle='--', linewidth=2, label=f'均值: {sub["q_fail"].mean():.3f}')
    ax1.set_title('失败率Proxy分布', fontweight='bold', fontsize=12)
    ax1.set_xlabel('失败率Proxy')
    ax1.set_ylabel('频数')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2 = fig.add_subplot(gs[0, 1])
    x_pos = range(len(res))
    ax2.bar(x_pos, res['失败率proxy'], alpha=0.7, color='orange')
    ax2.set_title('各组失败率对比', fontweight='bold')
    ax2.set_xlabel('分组'); ax2.set_ylabel('失败率proxy')
    ax2.set_xticks(x_pos); ax2.set_xticklabels([f'组{i+1}' for i in range(len(res))])
    ax2.grid(True, alpha=0.3)
    ax3 = fig.add_subplot(gs[1, :])
    decision_matrix = res[['样本量', 'τ*基线(周)', 'τ*鲁棒(加缓冲,周)', 'F_lower(τ*基线)', 'F_lower(τ*鲁棒)', '失败率proxy']].T
    decision_matrix.columns = [f'组{i+1}' for i in range(len(res))]
    if USE_SNS:
        sns.heatmap(decision_matrix, annot=True, cmap='RdYlGn_r', center=0.5, ax=ax3, cbar_kws={'label': '数值'}, fmt='.2f')
    else:
        im = ax3.imshow(decision_matrix.values, cmap='RdYlGn_r')
        fig.colorbar(im, ax=ax3)
        ax3.set_xticks(range(decision_matrix.shape[1])); ax3.set_xticklabels(decision_matrix.columns)
        ax3.set_yticks(range(decision_matrix.shape[0])); ax3.set_yticklabels(decision_matrix.index)
    ax3.set_title('各组决策矩阵热力图', fontweight='bold', fontsize=14)
    ax3.set_xlabel('分组', fontweight='bold'); ax3.set_ylabel('评估指标', fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(savepath_cn(out_dir, "04_risk_assessment_dashboard.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_additional_professional_charts(*args, **kwargs):
    return


def create_exploratory_dashboard(sub, out_dir: str):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.25)
    fig.suptitle('数据探索性分析仪表板', fontsize=20, fontweight='bold', y=0.97)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(sub['BMI'], bins=30, alpha=0.8, color='skyblue', edgecolor='navy')
    ax1.axvline(sub['BMI'].mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {sub["BMI"].mean():.1f}')
    ax1.axvline(sub['BMI'].median(), color='orange', linestyle='--', linewidth=2, label=f'中位数: {sub["BMI"].median():.1f}')
    ax1.set_title('BMI分布', fontweight='bold', fontsize=12)
    ax1.set_xlabel('BMI'); ax1.set_ylabel('频数')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(sub['duration'], bins=25, alpha=0.8, color='lightgreen', edgecolor='darkgreen')
    ax2.axvline(sub['duration'].mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {sub["duration"].mean():.1f}周')
    ax2.set_title('检测孕周分布', fontweight='bold', fontsize=12)
    ax2.set_xlabel('孕周'); ax2.set_ylabel('频数')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    ax4 = fig.add_subplot(gs[0, 3])
    scatter = ax4.scatter(sub['BMI'], sub['duration'], c=sub['event'], cmap='RdYlBu', alpha=0.7, s=40, edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('BMI'); ax4.set_ylabel('检测孕周')
    ax4.set_title('BMI与检测孕周关系', fontweight='bold', fontsize=12)
    cbar = plt.colorbar(scatter, ax=ax4); cbar.set_label('事件类型 (0=删失, 1=达标)')
    ax4.grid(True, alpha=0.3)
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.hist(sub['q_fail'], bins=20, alpha=0.8, color='coral', edgecolor='darkred')
    ax5.axvline(sub['q_fail'].mean(), color='blue', linestyle='--', linewidth=2, label=f'均值: {sub["q_fail"].mean():.3f}')
    ax5.set_title('失败率Proxy分布', fontweight='bold', fontsize=12)
    ax5.set_xlabel('失败率Proxy'); ax5.set_ylabel('频数')
    ax5.legend(); ax5.grid(True, alpha=0.3)
    ax6 = fig.add_subplot(gs[1, 1])
    box_data = [sub[sub['event']==0]['BMI'], sub[sub['event']==1]['BMI']]
    bp = ax6.boxplot(box_data, labels=['删失', '达标'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightcoral'); bp['boxes'][1].set_facecolor('lightblue')
    ax6.set_title('不同事件类型的BMI分布', fontweight='bold', fontsize=12)
    ax6.set_ylabel('BMI'); ax6.grid(True, alpha=0.3)
    ax7 = fig.add_subplot(gs[1, 2])
    corr_data = sub[['BMI', 'duration', 'event', 'q_fail']].corr()
    if USE_SNS:
        sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0, ax=ax7, square=True, fmt='.3f')
    else:
        im = ax7.imshow(corr_data.values, cmap='coolwarm', vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax7)
        ax7.set_xticks(range(corr_data.shape[1])); ax7.set_xticklabels(corr_data.columns, rotation=45)
        ax7.set_yticks(range(corr_data.shape[0])); ax7.set_yticklabels(corr_data.index)
    ax7.set_title('变量相关性热力图', fontweight='bold', fontsize=12)
    ax8 = fig.add_subplot(gs[1, 3])
    for event_type, label in [(0, '删失'), (1, '达标')]:
        data = sub[sub['event'] == event_type]['duration']
        ax8.hist(data, bins=20, alpha=0.6, label=label, density=True)
    ax8.set_title('生存时间密度分布', fontweight='bold', fontsize=12)
    ax8.set_xlabel('生存时间 (周)'); ax8.set_ylabel('密度')
    ax8.legend(); ax8.grid(True, alpha=0.3)
    ax9 = fig.add_subplot(gs[2, 0])
    bmi_bins = pd.cut(sub['BMI'], bins=5)
    bmi_stats = sub.groupby(bmi_bins).agg({'event': ['count', 'mean'], 'duration': 'mean', 'q_fail': 'mean'}).round(3)
    x_pos = range(len(bmi_stats))
    ax9.bar(x_pos, bmi_stats[('event', 'count')], alpha=0.7, color='lightblue')
    ax9.set_title('BMI分组样本量', fontweight='bold', fontsize=12)
    ax9.set_xlabel('BMI区间'); ax9.set_ylabel('样本量')
    ax9.set_xticks(x_pos)
    ax9.set_xticklabels([f'{interval.left:.1f}-{interval.right:.1f}' for interval in bmi_stats.index], rotation=45)
    ax9.grid(True, alpha=0.3)
    ax10 = fig.add_subplot(gs[2, 1])
    ax10.bar(x_pos, bmi_stats[('event', 'mean')], alpha=0.7, color='lightgreen')
    ax10.set_title('各BMI组达标率', fontweight='bold', fontsize=12)
    ax10.set_xlabel('BMI区间'); ax10.set_ylabel('达标率')
    ax10.set_xticks(x_pos)
    ax10.set_xticklabels([f'{interval.left:.1f}-{interval.right:.1f}' for interval in bmi_stats.index], rotation=45)
    ax10.grid(True, alpha=0.3)
    ax11 = fig.add_subplot(gs[2, 2])
    ax11.bar(x_pos, bmi_stats[('duration', 'mean')], alpha=0.7, color='gold')
    ax11.set_title('各BMI组平均检测时间', fontweight='bold', fontsize=12)
    ax11.set_xlabel('BMI区间'); ax11.set_ylabel('平均检测时间(周)')
    ax11.set_xticks(x_pos)
    ax11.set_xticklabels([f'{interval.left:.1f}-{interval.right:.1f}' for interval in bmi_stats.index], rotation=45)
    ax11.grid(True, alpha=0.3)
    ax12 = fig.add_subplot(gs[2, 3])
    ax12.bar(x_pos, bmi_stats[('q_fail', 'mean')], alpha=0.7, color='orange')
    ax12.set_title('各BMI组失败率', fontweight='bold', fontsize=12)
    ax12.set_xlabel('BMI区间'); ax12.set_ylabel('平均失败率')
    ax12.set_xticks(x_pos)
    ax12.set_xticklabels([f'{interval.left:.1f}-{interval.right:.1f}' for interval in bmi_stats.index], rotation=45)
    ax12.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(os.path.join(out_dir, "01_exploratory_dashboard.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_enhanced_visualizations(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, out_dir: str, P0: float,
                                   s_t_given_bmi_fn=None):
    print("生成可视化分析")
    create_exploratory_dashboard(sub, out_dir)
    print("已生成：01_exploratory_dashboard.png")
    create_model_results_dashboard(sub, cph, groups, res, t_grid, bmi_mean, bmi_std, out_dir, P0,
                                   s_t_given_bmi_fn=s_t_given_bmi_fn)
    print("已生成：02_model_results_dashboard.png")
    create_survival_analysis_dashboard(groups, t_grid, res, out_dir, P0)
    print("已生成：03_survival_analysis_dashboard.png")
    create_risk_assessment_dashboard(sub, res, out_dir)
    print("已生成：04_risk_assessment_dashboard.png")
    print("所有可视化图表处理完成!")


# --------------------------- a3可视化 ---------------------------=
def plot_coeff_importance(aft, out_dir: str):
    coef = aft.summary.reset_index()
    coef = coef[coef['covariate']!='Intercept']
    coef = coef[coef['param']=='lambda_'][['covariate','coef','se(coef)','p']]
    coef = coef.reindex(coef['coef'].abs().sort_values(ascending=True).index)
    label_map = {
        'BMI': 'BMI', 'age': '年龄', 'height': '身高', 'weight': '体重', 'ivf': 'IVF妊娠',
        'L': '原始读段数', 'M': '比对比例', 'N': '重复读段比例', 'O': '唯一比对读段数', 'P': 'GC含量',
        'X13': '13号染色体GC', 'Y18': '18号染色体GC', 'Z21': '21号染色体GC',
        'slope_logY': 'log(Y)斜率', 'intercept_logY': 'log(Y)截距'
    }
    coef['label'] = coef['covariate'].map(label_map).fillna(coef['covariate'])
    y = np.arange(len(coef))
    xmax = float(np.nanmax(np.abs(coef['coef'].values) + 2.0*np.abs(coef['se(coef)'].values)))
    xmax = max(xmax, 0.1)
    lim = 1.25 * xmax
    fig, ax = plt.subplots(figsize=(8.8,5.4), constrained_layout=True)
    for i, row in coef.reset_index(drop=True).iterrows():
        val = float(row['coef']); se = float(row['se(coef)']); p = float(row['p']) if np.isfinite(row['p']) else 1.0
        color = '#FF8C42' if val>=0 else '#3A7BD5'
        alpha = 0.95 if p < 5e-2 else 0.45
        ax.barh(i, val, color=color, edgecolor='white', height=0.58, alpha=alpha)
        ax.errorbar(val, i, xerr=1.96*se, fmt='none', ecolor='k', elinewidth=1, capsize=3, alpha=0.7)
        offs = 0.03 * lim
        x = val + (offs if val>=0 else -offs)
        x = float(np.clip(x, -lim*0.95, lim*0.95))
        ha = 'left' if val>=0 else 'right'
        ax.text(x, i, f"p={p:.3g}", va='center', ha=ha, fontsize=9, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.6))
    ax.set_yticks(y); ax.set_yticklabels(coef['label'])
    ax.axvline(0, color='#444', lw=1.2, alpha=0.9)
    ax.set_xlim(-lim, lim)
    ax.grid(axis='x', alpha=0.25)
    ax.set_title('AFT(Weibull) 系数与标准误差', pad=8)
    ax.set_xlabel('系数（lambda_）')
    ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, 'ridge_coef_importance.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_bmi_t_hex(df: pd.DataFrame, out_dir: str):
    fig, ax = plt.subplots(figsize=(7.5,5.2), constrained_layout=True)
    ax.hexbin(df['bmi'], df['t'], gridsize=30, cmap='viridis', mincnt=1)
    ax.set_xlabel('BMI'); ax.set_ylabel('孕周(周)')
    ax.set_title('BMI × 孕周 样本密度图')
    cb = plt.colorbar(ax.collections[0], ax=ax); cb.set_label('样本数')
    ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, 'kde_t_vs_bmi.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_overall_F_and_LCB(S_dict: dict, t_grid: np.ndarray, out_dir: str, P0: float, P1: float):
    S_mat = np.vstack(list(S_dict.values()))
    F_group = 1.0 - S_mat.mean(axis=0)
    rng = np.random.RandomState(2025)
    boots = []
    n = S_mat.shape[0]
    for _ in range(200):
        idx = rng.choice(np.arange(n), size=n, replace=True)
        boots.append(1.0 - S_mat[idx].mean(axis=0))
    F_lcb = np.quantile(np.vstack(boots), q=1-P0, axis=0)  # 近似使用 P0 反映置信下界
    fig, ax = plt.subplots(figsize=(8,5), constrained_layout=True)
    ax.plot(t_grid, F_group, label='总体 F(t)', color='C0', lw=2.2)
    ax.plot(t_grid, F_lcb, label='总体 F_LCB(t)', color='C1', lw=2.0)
    ax.axhline(P0, ls='--', color='k', lw=1.2, label=f"p0={int(P0*100)}%")
    ax.axhline(P1, ls=':', color='k', lw=1.2, label=f"p1={int(P1*100)}%")
    ax.set_ylim(0,1); ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.set_xlabel('孕周(周)'); ax.set_ylabel('达标概率')
    ax.set_title('总体 F(t) 与 鲁棒下界 F_LCB(t)')
    ax.legend(); ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, 'gc_vs_Ypct.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_risk_heatmap(F_group: np.ndarray, t_grid: np.ndarray, out_dir: str, name: str='risk_heatmap.png', detect_win=(10.0, 25.0), delta_grid=None, tau_step=0.1):
    if delta_grid is None:
        delta_grid = [i*0.5 for i in range(0, 9)]
    taus = np.arange(detect_win[0], detect_win[1]+1e-9, tau_step)
    deltas = np.array(delta_grid)
    R = np.zeros((len(deltas), len(taus)))
    def risk_weight(t):
        if t <= 12.0: return 1.0
        if t <= 27.0: return 3.0
        return 6.0
    def expected_risk(F_group, t_grid, tau, delta):
        F_tau  = float(np.interp(tau,  t_grid, F_group))
        F_taup = float(np.interp(min(tau+delta, t_grid[-1]), t_grid, F_group))
        R_tau  = risk_weight(tau)
        R_taup = risk_weight(tau+delta)
        R_late = risk_weight(28.001)
        return R_tau*F_tau + R_taup*(F_taup - F_tau) + R_late*(1.0 - F_taup)
    for i, d in enumerate(deltas):
        for j, tau in enumerate(taus):
            if tau + d > detect_win[1]:
                R[i,j] = np.nan
            else:
                R[i,j] = expected_risk(F_group, t_grid, tau, d)
    fig, ax = plt.subplots(figsize=(8,4.8), constrained_layout=True)
    cmap = plt.get_cmap('magma')
    im = ax.imshow(R, aspect='auto', origin='lower', extent=[taus[0], taus[-1], deltas[0], deltas[-1]], cmap=cmap)
    ax.set_xlabel('首检 τ (周)'); ax.set_ylabel('间隔 Δ (周)')
    ax.set_title('期望风险热图（越暗越低）')
    fig.colorbar(im, ax=ax, label='期望风险'); ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, name), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_qfail_bars(groups, out_dir: str):
    labels = [f"[{g['bmi_lo']:.1f},{g['bmi_hi']:.1f})" for g in groups]
    qf = [g['q_fail'] for g in groups]
    buf = [g.get('buf', 0.0) for g in groups]
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(9.2,4.8), constrained_layout=True)
    bars = ax1.bar(x, qf, color='#E76F51', alpha=0.85, width=0.55, edgecolor='white')
    ax1.set_ylabel('失败率 proxy', color='#E76F51')
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=15)
    q_min, q_max = float(np.min(qf)), float(np.max(qf))
    q_rng = max(1e-6, q_max - q_min); q_pad = max(0.002, q_rng * 0.45)
    ax1.set_ylim(max(0.0, q_min - q_pad), min(1.0, q_max + q_pad))
    for rect, val in zip(bars, qf):
        ax1.text(rect.get_x() + rect.get_width()/2.0, rect.get_height(), f"{val:.3f}", ha='center', va='bottom', fontsize=9, color='#333', rotation=0)
    ax2 = ax1.twinx()
    ax2.plot(x, buf, color='#2A9D8F', lw=2.4, marker='o')
    ax2.set_ylabel('缓冲(周)', color='#2A9D8F')
    b_min, b_max = float(np.min(buf)), float(np.max(buf))
    b_rng = max(1e-6, b_max - b_min); b_pad = max(0.002, b_rng * 0.45)
    ax2.set_ylim(b_min - b_pad, b_max + b_pad)
    ax1.grid(axis='y', alpha=0.25)
    ax1.set_title('各组 失败率proxy 与 缓冲量')
    ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, 'qfail_and_buffers.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_F_LCB_by_group(groups, sub, S_dict, t_grid, out_dir: str, P0: float, P1: float, alpha: float, group_F_and_LCB_fn):
    if group_F_and_LCB_fn is None:
        print("[WARN] 缺少 group_F_and_LCB_fn，跳过 F_LCB_by_group 图")
        return
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for g in groups:
        ids = sub.loc[(sub['BMI']>=g['bmi_lo']) & (sub['BMI']<g['bmi_hi']), 'id'].tolist()
        _, F_lcb = group_F_and_LCB_fn(ids, S_dict, t_grid, n_boot=200, alpha=alpha)
        if F_lcb is None:
            continue
        ax.plot(t_grid, F_lcb, alpha=0.9, label=f"[{g['bmi_lo']:.1f},{g['bmi_hi']:.1f})")
        ax.axvline(g.get('tau_buf_mono', g.get('tau_mono', np.nan)), ls='--', alpha=0.6)
        ax.axvline(min(g.get('tau_buf_mono', g.get('tau_mono', np.nan)) + g.get('delta', 0.0), float(t_grid[-1])), ls=':', alpha=0.6)
    ax.axhline(P0, ls='--', color='k', lw=1.2, label=f"p0={int(P0*100)}%")
    ax.axhline(P1, ls=':',  color='k', lw=1.2, label=f"p1={int(P1*100)}%")
    ax.set_xlabel("孕周（周）"); ax.set_ylabel("达标概率 鲁棒下界 F_LCB(t)")
    ax.set_title("各组 F_LCB(t) 与 推荐时点标注")
    ax.set_ylim(0.0, 1.0); ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.legend(fontsize=8, ncol=2, frameon=True)
    ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, "F_LCB_by_group.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_F_t_by_BMI_quantiles(sub: pd.DataFrame, S_dict: dict, t_grid: np.ndarray, P0: float, out_dir: str):
    """
    绘制不同 BMI 分位（P10, P50, P90）对应的组平均 F(t)
    使用 S_dict 直接聚合（不依赖外部 KM/AFT 估计函数）
    """
    def F_for_ids(ids):
        if len(ids) == 0:
            return None
        Sm = np.vstack([S_dict[i] for i in ids if i in S_dict])
        if Sm.size == 0:
            return None
        return 1.0 - Sm.mean(axis=0)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for q in [0.1, 0.5, 0.9]:
        qv = float(np.quantile(sub['BMI'].values, q))
        idx_close = (sub['BMI'] - qv).abs().argsort()[:30]
        ids = sub.iloc[idx_close]['id'].tolist()
        Fq = F_for_ids(ids)
        if Fq is not None:
            ax.plot(t_grid, Fq, label=f"BMI≈P{int(q*100)}")
    ax.axhline(P0, ls='--', color='k', lw=1.2, label=f"p0={int(P0*100)}%")
    ax.set_xlim(float(t_grid[0]), float(t_grid[-1]))
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.set_xlabel("孕周(周)"); ax.set_ylabel("达标累积概率 F(t)")
    ax.set_title("不同BMI分位的组平均 F(t)")
    ax.legend(frameon=True, ncol=2)
    ax.grid(True, which='major', alpha=0.3)
    ensure_dir(out_dir)
    fig.savefig(savepath_cn(out_dir, "F_t_by_BMI_multifactor.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


# --------------------------- a4可视化 ---------------------------=
CN_LABELS = {
    'absZ13': '13号染色体 |Z|',
    'absZ18': '18号染色体 |Z|',
    'absZ21': '21号染色体 |Z|',
    'absZX' : 'X染色体 |Z|',
    'max_absZ': '最大 |Z|',
    'sec_absZ': '次大 |Z|',
    'P': '整体GC含量(%)',
    'X13': '13号染色体GC(%)',
    'Y18': '18号染色体GC(%)',
    'Z21': '21号染色体GC(%)',
    'P_dev': '整体GC偏离(与50%)',
    'X13_dev': '13号GC偏离',
    'Y18_dev': '18号GC偏离',
    'Z21_dev': '21号GC偏离',
    'L': '原始读段数',
    'logL': '原始读段数(对数)',
    'O': '唯一比对读段数',
    'logO': '唯一比对读段数(对数)',
    'M': '参考基因组比对比例',
    'N': '重复读段比例',
    'AA': '过滤读段比例',
    'Pdev_logL': 'GC偏离 × log(读段数)',
    'AA_logL': '过滤比例 × log(读段数)',
    't': '孕周(周)',
    'BMI': 'BMI',
    'age': '年龄'
}


def zh(col_name: str) -> str:
    return CN_LABELS.get(col_name, col_name)


def evaluate_and_plot(y_true, prob, out_dir: str, tag="cv_oof"):
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, brier_score_loss
    roc_auc = roc_auc_score(y_true, prob) if len(np.unique(y_true))>1 else np.nan
    pr_auc  = average_precision_score(y_true, prob) if len(np.unique(y_true))>1 else np.nan
    brier   = brier_score_loss(y_true, prob)
    fpr, tpr, _ = roc_curve(y_true, prob)
    ensure_dir(out_dir)
    plt.figure(); plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0,1],[0,1],'--',color='k')
    plt.xlabel("假阳性率(FPR)"); plt.ylabel("真阳性率(TPR)"); plt.title(f"ROC 曲线（{tag}）")
    plt.legend(); plt.tight_layout(); plt.savefig(savepath_cn(out_dir, f"ROC_{tag}.png"), dpi=150); plt.close()
    prec, rec, _ = precision_recall_curve(y_true, prob)
    plt.figure(); plt.plot(rec, prec, label=f"PR-AUC={pr_auc:.3f}")
    plt.xlabel("召回率"); plt.ylabel("精确率"); plt.title(f"PR 曲线（{tag}）")
    plt.legend(); plt.tight_layout(); plt.savefig(savepath_cn(out_dir, f"PR_{tag}.png"), dpi=150); plt.close()
    bins = np.linspace(0,1,11)
    digit = np.digitize(prob, bins)-1
    mean_pred = []; mean_obs=[]
    for b in range(len(bins)-1):
        idx = (digit==b)
        if np.sum(idx)>0:
            mean_pred.append(np.mean(prob[idx]))
            mean_obs.append(np.mean(y_true[idx]))
    plt.figure(); plt.plot([0,1],[0,1],'--',color='k', label='理想')
    plt.scatter(mean_pred, mean_obs, s=40)
    plt.xlabel("预测概率均值"); plt.ylabel("观测阳性率"); plt.title(f"可靠性曲线（分箱）({tag})")
    plt.tight_layout(); plt.savefig(savepath_cn(out_dir, f"Reliability_{tag}.png"), dpi=150); plt.close()
    return {"roc_auc": float(roc_auc), "pr_auc": float(pr_auc), "brier": float(brier)}


def plot_confusion_matrix(cm, class_names, out_dir: str, tag="CV"):
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum(); pct = cm / total if total>0 else np.zeros_like(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_title(f"混淆矩阵（{tag}）")
    ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(class_names, fontsize=13, fontweight='bold'); ax.set_yticklabels(class_names, fontsize=13, fontweight='bold')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]*100:.1f}%)", ha='center', va='center', color='black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, f"Confusion_{tag}.png")); plt.close()


def plot_threshold_curve(y_true, prob, th_pick, out_dir: str, recall_target: float, max_fpr: float, tag="CV"):
    thresholds = np.linspace(0, 1, 101)
    recalls, fprs = [], []
    for th in thresholds:
        yhat = (prob >= th).astype(int)
        tp = np.sum((yhat==1)&(y_true==1))
        fp = np.sum((yhat==1)&(y_true==0))
        fn = np.sum((yhat==0)&(y_true==1))
        tn = np.sum((yhat==0)&(y_true==0))
        rec = tp/(tp+fn) if (tp+fn)>0 else 0.0
        fpr = fp/(fp+tn) if (fp+tn)>0 else 0.0
        recalls.append(rec); fprs.append(fpr)
    plt.figure(figsize=(6,4))
    plt.plot(thresholds, recalls, label='召回率', linewidth=2)
    plt.plot(thresholds, fprs, label='假阳性率', linewidth=2)
    if isinstance(th_pick, dict) and 'threshold' in th_pick:
        plt.axvline(th_pick['threshold'], color='purple', linestyle='--', label=f"选择阈值={th_pick['threshold']:.2f}")
    plt.axhline(recall_target, color='green', linestyle=':', label=f"目标召回≥{recall_target}")
    plt.axhline(max_fpr, color='red', linestyle=':', label=f"目标FPR≤{max_fpr}")
    plt.xlabel('阈值'); plt.ylabel('指标值'); plt.title(f"阈值-指标曲线（{tag}）")
    plt.legend(); plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, f"Threshold_Recall_FPR_{tag}.png")); plt.close()


def plot_probability_hist(prob, th_low, th_high, th_pick, out_dir: str):
    plt.figure(figsize=(6,4))
    plt.hist(prob, bins=30, color='#4C72B0', alpha=0.9, edgecolor='white')
    plt.axvline(th_low, color='orange', linestyle='--', label=f"低阈值={th_low:.2f}")
    plt.axvline(th_high, color='red', linestyle='--', label=f"高阈值={th_high:.2f}")
    if isinstance(th_pick, dict) and 'threshold' in th_pick:
        plt.axvline(th_pick['threshold'], color='purple', linestyle='--', label=f"选择阈值={th_pick['threshold']:.2f}")
    plt.xlabel('预测概率'); plt.ylabel('样本数量'); plt.title('预测概率分布（全量模型）')
    plt.legend(); plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "Probability_Distribution.png")); plt.close()


def plot_triage_bar(triage_labels, out_dir: str):
    from collections import Counter
    counts = Counter(triage_labels)
    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    total = sum(values) if len(values)>0 else 1
    plt.figure(figsize=(6,4))
    bars = plt.bar(labels, values, color=['#DD8452','#55A868','#C44E52'])
    for b, v in zip(bars, values):
        plt.text(b.get_x()+b.get_width()/2, b.get_height(), f"{v} ({v/total*100:.1f}%)", ha='center', va='bottom')
    plt.ylabel('样本数量'); plt.title('三段分流结果分布')
    plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "Triage_Bar.png")); plt.close()


def plot_feature_distributions(X: pd.DataFrame, out_dir: str):
    cols_interest = ['absZ13','absZ18','absZ21','max_absZ','P','X13','Y18','Z21','AA','M','L','O','t','BMI','age']
    cols = [c for c in cols_interest if c in X.columns]
    if len(cols)==0:
        return
    n = len(cols); ncols = 3; nrows = int(np.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows))
    axes = axes.flatten() if n>1 else [axes]
    for i, c in enumerate(cols):
        ax = axes[i]
        data = pd.to_numeric(X[c], errors='coerce').dropna().values
        ax.hist(data, bins=30, color='#4C72B0', alpha=0.9, edgecolor='white')
        ax.set_title(zh(c)); ax.grid(True, alpha=0.3)
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    fig.suptitle('关键特征分布', y=0.995, fontsize=13)
    plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "Feature_Distributions.png")); plt.close()


def plot_scatter_vs_prob(X: pd.DataFrame, prob: np.ndarray, out_dir: str):
    cols_interest = ['max_absZ','absZ21','absZ13','absZ18','t','BMI','age']
    cols = [c for c in cols_interest if c in X.columns]
    if len(cols)==0:
        return
    n = len(cols); ncols = 3; nrows = int(np.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5*ncols, 3.5*nrows))
    axes = axes.flatten() if n>1 else [axes]
    for i, c in enumerate(cols):
        ax = axes[i]
        x = pd.to_numeric(X[c], errors='coerce').values
        y = prob
        ax.scatter(x, y, s=20, alpha=0.6)
        ax.set_xlabel(zh(c)); ax.set_ylabel('预测概率'); ax.grid(True, alpha=0.3)
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    fig.suptitle('特征与预测概率关系', y=0.995, fontsize=13)
    plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "Scatter_Prob_vs_Features.png")); plt.close()


def plot_correlation_heatmap(X: pd.DataFrame, feat_cols, out_dir: str):
    cols = [c for c in feat_cols if c in X.columns]
    if len(cols) < 2:
        return
    corr = X[cols].corr().values
    fig, ax = plt.subplots(figsize=(1.0*len(cols)+2.5, 1.0*len(cols)+2.5))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels([zh(c) for c in cols], rotation=90, fontsize=17, fontweight='bold')
    ax.set_yticklabels([zh(c) for c in cols], fontsize=17, fontweight='bold')
    ax.set_title('特征相关性热图', fontsize=14, fontweight='bold')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "Correlation_Heatmap.png")); plt.close()


def plot_qc_reason_bar(X: pd.DataFrame, out_dir: str):
    if 'qc_reason' not in X.columns:
        return
    reasons = []
    for s in X['qc_reason'].astype(str).values:
        if s and s!= 'nan' and s.strip()!='':
            reasons.extend([r for r in str(s).split(';') if r and r.strip()!=''])
    if len(reasons)==0:
        return
    from collections import Counter
    cnt = Counter(reasons)
    items = cnt.most_common(10)
    labels = [k for k,_ in items]; values = [v for _,v in items]
    plt.figure(figsize=(max(6, len(labels)*0.7), 4))
    bars = plt.bar(labels, values, color='#4C72B0')
    for b, v in zip(bars, values):
        plt.text(b.get_x()+b.get_width()/2, b.get_height(), f"{v}", ha='center', va='bottom')
    plt.ylabel('次数'); plt.title('质控否决理由 Top10')
    plt.xticks(rotation=30, ha='right'); plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "QC_Reason_Bar.png")); plt.close()


def plot_zflag_vs_label_heatmap(X: pd.DataFrame, y_true: np.ndarray, out_dir: str):
    if 'zflag' not in X.columns:
        return
    tbl = pd.crosstab(X['zflag'], y_true)
    arr = tbl.values
    fig, ax = plt.subplots(figsize=(5, 3.8))
    im = ax.imshow(arr, cmap='OrRd')
    ax.set_xticks(range(arr.shape[1])); ax.set_yticks(range(arr.shape[0]))
    if arr.shape[1]==2:
        ax.set_xticklabels(["阴性","阳性"], fontsize=13, fontweight='bold')
    if arr.shape[0]==2:
        ax.set_yticklabels(["|Z|<Z0","|Z|≥Z0"], fontsize=13, fontweight='bold')
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha='center', va='center', fontsize=12, fontweight='bold')
    ax.set_title('|Z| 基线候选 与 标签', fontsize=14, fontweight='bold')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); ensure_dir(out_dir)
    plt.savefig(savepath_cn(out_dir, "ZFlag_vs_Label_Heatmap.png")); plt.close()


def generate_visualizations(X: pd.DataFrame, y_true: np.ndarray, oof_prob: np.ndarray, prob_all: np.ndarray,
                            th_pick: dict, triage_labels: list, feat_cols: list, cm: np.ndarray, out_dir: str,
                            recall_target: float = 0.95, max_fpr: float = 0.03, tag: str = "CV"):
    try:
        plot_confusion_matrix(cm, ["阴性","阳性"], out_dir, tag=tag)
    except Exception:
        pass
    try:
        plot_threshold_curve(y_true, oof_prob, th_pick, out_dir, recall_target, max_fpr, tag=tag)
    except Exception:
        pass
    try:
        plot_probability_hist(prob_all, 0.30, 0.70, th_pick, out_dir)
    except Exception:
        pass
    try:
        plot_triage_bar(triage_labels, out_dir)
    except Exception:
        pass
    try:
        plot_feature_distributions(X, out_dir)
    except Exception:
        pass
    try:
        plot_scatter_vs_prob(X, prob_all, out_dir)
    except Exception:
        pass
    try:
        plot_correlation_heatmap(X, feat_cols, out_dir)
    except Exception:
        pass
    try:
        plot_qc_reason_bar(X, out_dir)
    except Exception:
        pass
    try:
        plot_zflag_vs_label_heatmap(X, y_true, out_dir)
    except Exception:
        pass


