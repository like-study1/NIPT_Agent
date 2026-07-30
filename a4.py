import os, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, brier_score_loss, classification_report, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
from datetime import datetime

warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['SimHei','Arial Unicode MS','Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('ggplot')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 150
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.width', 160)

try:
    from . import viz as viz
except Exception:
    import viz as viz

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

# --------------------------- 核心参数设置 ---------------------------=
DATA_PATH = r"F:\python_train\math\附件.xlsx"
SHEET = ["女胎检测数据"]
OUT_DIR = "./q4_outputs"
os.makedirs(OUT_DIR, exist_ok=True)
# 层1：QC Gate 阈值
GC_LOW, GC_HIGH = 40.0, 60.0
AA_MAX = 0.05                   
M_MIN  = 0.90                   
L_PCTL = 10                     
# 层2：|Z| 阈值
Z0 = 3.0
# 层3：学习器与代价（正类=异常）：提高召回，限制FPR
RECALL_TARGET = 0.95
MAX_FPR       = 0.03 
# 三段分流阈值
TH_LOW  = 0.30
TH_HIGH = 0.70
RANDOM_STATE = 2025
N_SPLITS = 5  # CV 折数

# ===================== 通用工具 =====================
def find_sheet_name(xlsx_path):
    xl = pd.ExcelFile(xlsx_path)
    for nm in SHEET:
        for sh in xl.sheet_names:
            if nm.lower() in sh.lower():
                return sh
    return xl.sheet_names[0]

def parse_week(x):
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

def find_col(cols, keys):
    for k in keys:
        for c in cols:
            if k in str(c):
                return c
    return None

def _timestamp_path(path):
    root, ext = os.path.splitext(path)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{root}_{ts}{ext}"

def save_csv_utf8sig(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')

# ===================== 读取与预处理 =====================
def load_female_table(path, sheet=None):
    if sheet is None:
        sheet = find_sheet_name(path)
    d0 = pd.read_excel(path, sheet_name=sheet)
    _ = d0.columns.astype(str).tolist()
  
    mp = {}
    mp['id']   = '孕妇代码'  # B列
    mp['J']    = '检测孕周'  # J列
    mp['K']    = '孕妇BMI'  # K列
    mp['L']    = '原始读段数'  # L列
    mp['M']    = '在参考基因组上比对的比例'  # M列
    mp['N']    = '重复读段的比例'  # N列
    mp['O']    = '唯一比对的读段数'  # O列
    mp['P']    = 'GC含量'  # P列
    mp['X13']  = '13号染色体的GC含量'  # X列
    mp['Y18']  = '18号染色体的GC含量'  # Y列
    mp['Z21']  = '21号染色体的GC含量'  # Z列
    mp['AA']   = '被过滤掉读段数的比例'  # AA列

    mp['Q']    = '13号染色体的Z值'  # Q列
    mp['R']    = '18号染色体的Z值'  # R列
    mp['S']    = '21号染色体的Z值'  # S列
    mp['T']    = 'X染色体的Z值'  # T列

    mp['I']    = '检测抽血次数'  # I列
    mp['AB']   = '染色体的非整倍体'  # AB列
    mp['C']    = '年龄'  # C列
    mp['H']    = '检测日期'  # H列

    need = ['id','J','K','L','M','N','O','P','X13','Y18','Z21','AA','Q','R','S','T','I','AB','C']
    use_cols = [mp[k] for k in need if mp.get(k) is not None]
    d = d0[use_cols].copy()
    d = d.rename(columns={v:k for k,v in mp.items() if v in use_cols})

    # 类型与单位
    d['t']   = d['J'].apply(parse_week) if 'J' in d else np.nan
    for c in ['K','L','M','N','O','P','X13','Y18','Z21','AA','Q','R','S','T','I','C']:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors='coerce')

    # 原始读段数低阈值
    L_th = np.nanpercentile(d['L'], L_PCTL) if 'L' in d else np.nan

    return d, L_th, mp

def qc_gate_flags(row, L_th):
    """层1：质控否决标记与理由汇总 """
    rsn = []
    flg = 0
    # GC 检查
    for gcol in ['P','X13','Y18','Z21']:
        if gcol in row and pd.notna(row[gcol]):
            if not (GC_LOW <= row[gcol] <= GC_HIGH):
                rsn.append(f"{gcol}={row[gcol]:.1f}%超范围")
    # AA、M、L
    if 'AA' in row and pd.notna(row['AA']) and row['AA'] >= AA_MAX:
        rsn.append(f"AA={row['AA']:.3f}↑")
    if 'M' in row and pd.notna(row['M']) and row['M'] < M_MIN:
        rsn.append(f"M={row['M']:.3f}↓")
    if 'L' in row and pd.notna(row['L']) and pd.notna(L_th) and row['L'] < L_th:
        rsn.append(f"L过低(<P{L_PCTL})")

    if len(rsn)>0:
        flg = 1
    return flg, ";".join(rsn)

def layer1_rule_absZ(row, z0=Z0):
    """层2：|Z| 阈值基线规则（任一 13/18/21 满足则阳性候选）"""
    z13 = abs(row.get('Q', np.nan))
    z18 = abs(row.get('R', np.nan))
    z21 = abs(row.get('S', np.nan))
    flg = []
    if pd.notna(z13) and z13 >= z0: flg.append("13")
    if pd.notna(z18) and z18 >= z0: flg.append("18")
    if pd.notna(z21) and z21 >= z0: flg.append("21")
    return (1 if len(flg)>0 else 0), ",".join(flg)

# ===================== 特征工程 =====================
def build_feature_table(df, L_th):
    """生成特征矩阵 X 与 标签 y（AB 非空=1，空白/正常=0）"""
    X = df.copy()

    # 目标标签（AB 非空视作阳性；空或“无异常”视作阴性）
    if 'AB' in X:
        y = (~X['AB'].isna()) & (X['AB'].astype(str).str.strip()!='')
        y = y & (~X['AB'].astype(str).str.contains("无|正常|negative|neg", case=False, regex=True, na=False))
        y = y.astype(int)
    else:
        y = pd.Series(np.zeros(len(X), dtype=int), index=X.index)

    # 层1与层2标记
    qc_flags, qc_reasons, z_flags, z_reasons = [], [], [], []
    for r in X.to_dict('records'):
        f, reason = qc_gate_flags(r, L_th)
        qc_flags.append(f); qc_reasons.append(reason)
        zf, zr = layer1_rule_absZ(r, Z0)
        z_flags.append(zf); z_reasons.append(zr)
    X['qc_flag'] = qc_flags
    X['qc_reason'] = qc_reasons
    X['zflag'] = z_flags
    X['zreason'] = z_reasons

    # 主特征
    def gc_dev(v): 
        return np.abs(v-50.0) if pd.notna(v) else np.nan

    X['absZ13'] = X['Q'].abs()
    X['absZ18'] = X['R'].abs()
    X['absZ21'] = X['S'].abs()
    X['absZX']  = X['T'].abs()

    X['max_absZ'] = X[['absZ13','absZ18','absZ21']].max(axis=1)
    X['sec_absZ'] = X[['absZ13','absZ18','absZ21']].apply(
        lambda r: np.sort(r.values)[-2] if np.sum(~np.isnan(r.values))>=2 else np.nan, axis=1)

    for gcol in ['P','X13','Y18','Z21']:
        if gcol in X:
            X[f'{gcol}_dev'] = X[gcol].apply(gc_dev)

    X['logL'] = np.log(np.clip(X['L'].values, 1, None)) if 'L' in X else np.nan
    X['logO'] = np.log(np.clip(X['O'].values, 1, None)) if 'O' in X else np.nan

    if 'P_dev' in X and 'logL' in X:
        X['Pdev_logL'] = X['P_dev'] * X['logL']
    if 'AA' in X and 'logL' in X:
        X['AA_logL'] = X['AA'] * X['logL']

    # 孕周/体格数据
    X['t']   = X['t'] if 't' in X else np.nan
    X['BMI'] = X['K'] if 'K' in X else np.nan
    X['age'] = X['C'] if 'C' in X else np.nan

    # 可用特征
    feat_cols = [
        'absZ13','absZ18','absZ21','absZX','max_absZ','sec_absZ',
        'P_dev','X13_dev','Y18_dev','Z21_dev',
        'logL','M','N','logO','AA','Pdev_logL','AA_logL',
        't','BMI','age'
    ]
    feat_cols = [c for c in feat_cols if c in X.columns]

    # 记录 L_th
    meta = {"L_low_threshold(P{}%)".format(L_PCTL): float(L_th) if not np.isnan(L_th) else None}
    for col in feat_cols:
        if col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].median())
    return X, y.astype(int), feat_cols, meta

# ===================== 训练与校准 =====================
def train_models_calibrated(X, y, feat_cols):
    """
    训练两个基础分类器：L2逻辑回归 + GBDT(非线性)
    使用 CalibratedClassifierCV 进行概率校准
    返回：已在全量数据上拟合的融合模型（平均概率）与交叉验证预测用于评估
    """
    # 按列区分数值特征并标准化
    num_cols = feat_cols
    ct_ = ColumnTransformer(
        transformers=[('num', StandardScaler(), num_cols)],
        remainder='drop'
    )

    # 类权重
    classes = np.array([0,1])
    cw = compute_class_weight('balanced', classes=classes, y=y)
    class_weight = {0: cw[0], 1: cw[1]}

    # 基模型
    lr = LogisticRegression(
        penalty='l2', solver='liblinear', class_weight=class_weight, max_iter=1000, random_state=RANDOM_STATE
    )
    gb = GradientBoostingClassifier(random_state=RANDOM_STATE)

    # 管道
    pipe_lr = Pipeline([('scaler', ct_), ('lr', lr)])
    pipe_gb = Pipeline([('gb', gb)])

    # 概率校准
    cal_lr = CalibratedClassifierCV(pipe_lr, method='sigmoid', cv=5)
    cal_gb = CalibratedClassifierCV(pipe_gb, method='isotonic', cv=5)

    # 交叉验证获得 oof 概率
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_lr = np.zeros(len(X)); oof_gb = np.zeros(len(X))
    for tr, te in skf.split(X[feat_cols], y):
        cal_lr.fit(X.iloc[tr][feat_cols], y.iloc[tr])
        cal_gb.fit(X.iloc[tr][feat_cols], y.iloc[tr])
        oof_lr[te] = cal_lr.predict_proba(X.iloc[te][feat_cols])[:,1]
        oof_gb[te] = cal_gb.predict_proba(X.iloc[te][feat_cols])[:,1]

    oof_prob = (oof_lr + oof_gb)/2.0

    # 全量拟合最终模型
    cal_lr.fit(X[feat_cols], y)
    cal_gb.fit(X[feat_cols], y)

    def predict_proba_all(df_feat):
        p1 = cal_lr.predict_proba(df_feat[feat_cols])[:,1]
        p2 = cal_gb.predict_proba(df_feat[feat_cols])[:,1]
        return (p1+p2)/2.0

    models = {"cal_lr": cal_lr, "cal_gb": cal_gb}
    return models, oof_prob, predict_proba_all

# ===================== 阈值搜索与分流 =====================
def pick_threshold_by_constraints(y_true, y_prob, recall_target=RECALL_TARGET, max_fpr=MAX_FPR):
    """扫描阈值以尽量满足：Recall >= target 且 FPR <= max_fpr；若不可兼得，优先 Recall"""
    thresholds = np.unique(np.concatenate([[0.0,1.0], y_prob]))
    best = None
    for th in thresholds:
        yhat = (y_prob >= th).astype(int)
        tp = np.sum((yhat==1)&(y_true==1))
        fp = np.sum((yhat==1)&(y_true==0))
        fn = np.sum((yhat==0)&(y_true==1))
        tn = np.sum((yhat==0)&(y_true==0))
        recall = tp / (tp+fn) if (tp+fn)>0 else 0.0
        fpr = fp / (fp+tn) if (fp+tn)>0 else 0.0
        # 目标：满足约束下使阈值尽量小，同时控制FPR
        feasible = (recall >= recall_target) and (fpr <= max_fpr)
        key = (-int(feasible), -recall, fpr, th)  # 优先可行；再最大Recall；再最小FPR；再最小阈值
        if (best is None) or (key < best[0]):
            best = (key, {"threshold": float(th), "recall": float(recall), "fpr": float(fpr)})
    return best[1]

def triage_from_prob(prob, qc_flag, th_low=TH_LOW, th_high=TH_HIGH):
    """
    三段分流：
    - 高风险：prob >= th_high → “阳性（建议确证/复检）”
    - 灰区：   th_low < prob < th_high → “不确定（建议复检）”
    - 低风险：prob <= th_low → “阴性”
    对 QC-flag：若标记为1，任何分流都追加“（QC-flag，建议复检）”
    """
    if prob >= th_high: label = "阳性"
    elif prob > th_low: label = "灰区-复检"
    else: label = "阴性"
    if qc_flag==1 and label=="阳性":
        label = "阳性(建议复检-质控风险)"
    elif qc_flag==1 and label!="阳性":
        label = label + "(质控风险-建议复检)"
    return label

# ===================== 评估与绘图 =====================
def evaluate_and_plot(y_true, prob, tag="cv_oof"):
    return viz.evaluate_and_plot(y_true, prob, OUT_DIR, tag=tag)

# ===================== 可视化 =====================
def plot_confusion_matrix(cm, class_names, tag="CV"):
    viz.plot_confusion_matrix(cm, class_names, OUT_DIR, tag=tag)

def plot_threshold_curve(y_true, prob, th_pick, tag="CV"):
    viz.plot_threshold_curve(y_true, prob, th_pick, OUT_DIR, RECALL_TARGET, MAX_FPR, tag=tag)

def plot_probability_hist(prob, th_low, th_high, th_pick):
    viz.plot_probability_hist(prob, th_low, th_high, th_pick, OUT_DIR)

def plot_triage_bar(triage_labels):
    viz.plot_triage_bar(triage_labels, OUT_DIR)

def plot_feature_distributions(X):
    viz.plot_feature_distributions(X, OUT_DIR)

def plot_scatter_vs_prob(X, prob):
    viz.plot_scatter_vs_prob(X, prob, OUT_DIR)

def plot_correlation_heatmap(X, feat_cols):
    viz.plot_correlation_heatmap(X, feat_cols, OUT_DIR)

def plot_qc_reason_bar(X):
    viz.plot_qc_reason_bar(X, OUT_DIR)

def plot_zflag_vs_label_heatmap(X, y):
    viz.plot_zflag_vs_label_heatmap(X, y, OUT_DIR)

def generate_visualizations(X, y_true, oof_prob, prob_all, th_pick, triage_labels, feat_cols, cm):
    viz.generate_visualizations(X, y_true, oof_prob, prob_all, th_pick, triage_labels, feat_cols, cm)

# ===================== 主流程 =====================
def main():
    sheet = find_sheet_name(DATA_PATH)
    df, L_th, mapping = load_female_table(DATA_PATH, sheet)

    print("特征工程与标签构建")
    X, y, feat_cols, meta = build_feature_table(df, L_th)
    print(f"样本数：{len(X)}，阳性(AB!=空)数：{int(y.sum())}")

    # 层0/层1统计表（美化导出）
    X['layer0_qcflag'] = X['qc_flag']
    X['layer1_zflag']  = X['zflag']
    ct = pd.crosstab(X['layer1_zflag'], y)
    # 统一行列次序，并缺失填零
    ct = ct.reindex(index=[0,1], columns=[0,1], fill_value=0)
    # 重命名中文列
    ct.columns = ['阴性数','阳性数']
    ct.index = ['|Z|<Z0','|Z|≥Z0']
    ct['总数'] = ct['阴性数'] + ct['阳性数']
    ct['阳性占比(%)'] = (ct['阳性数'] / ct['总数'] * 100).round(2)
    ct['阴性占比(%)'] = (ct['阴性数'] / ct['总数'] * 100).round(2)
    sum_row = pd.DataFrame({
        '阴性数': [ct['阴性数'].sum()],
        '阳性数': [ct['阳性数'].sum()]
    })
    sum_row['总数'] = sum_row['阴性数'] + sum_row['阳性数']
    sum_row['阳性占比(%)'] = (sum_row['阳性数'] / sum_row['总数'] * 100).round(2)
    sum_row['阴性占比(%)'] = (sum_row['阴性数'] / sum_row['总数'] * 100).round(2)
    sum_row.index = ['合计']
    final_tbl = pd.concat([ct, sum_row])
    final_tbl.insert(0, '分组', final_tbl.index)
    final_tbl = final_tbl.reset_index(drop=True)
    save_csv_utf8sig(final_tbl, viz.savepath_cn(OUT_DIR, "layer1_vs_label.csv"))

    # 层3：训练 + 概率校准
    print("训练代价敏感模型并校准（CV）")
    models, oof_prob, predict_proba_all = train_models_calibrated(X, y, feat_cols)

    # 评估
    print("评估")
    metrics_cv = evaluate_and_plot(y.values, oof_prob, tag="CV")
    th_pick = pick_threshold_by_constraints(y.values, oof_prob)
    th_cn = {
        '阈值': float(th_pick.get('threshold', np.nan)),
        '召回率': float(th_pick.get('recall', np.nan)),
        '假阳性率': float(th_pick.get('fpr', np.nan))
    }
    df_th = pd.DataFrame([th_cn]).round(3)
    print("阈值(满足Recall≥{}且FPR≤{}优先)：\n".format(RECALL_TARGET, MAX_FPR) + df_th.to_string(index=False, col_space=10))

    # 全量拟合后的最终概率
    print("生成全量模型概率并三段分流")
    prob_all = predict_proba_all(X)

    # 三段分流和最终标签
    triage_labels = []
    for p, qf in zip(prob_all, X['qc_flag'].values):
        triage_labels.append(triage_from_prob(p, qf, TH_LOW, TH_HIGH))

    # 层1基线的“阳性候选”提示（与层2融合展示）
    final_rule_hint = []
    for zf, zr in zip(X['zflag'].values, X['zreason'].values):
        final_rule_hint.append("基线候选:"+zr if zf==1 and zr!="" else "")

    # 评估报告
    yhat_c = (oof_prob >= th_pick['threshold']).astype(int)
    cm = confusion_matrix(y, yhat_c)
    cls_text = classification_report(y, yhat_c, digits=3)

    with open(viz.savepath_cn(OUT_DIR, "evaluation_report.txt"), "w", encoding="utf-8") as f:
        f.write("=== 配置 ===\n")
        f.write(json.dumps({
            "Z0": Z0, "GC_RANGE":[GC_LOW, GC_HIGH], "AA_MAX":AA_MAX, "M_MIN":M_MIN,
            "RECALL_TARGET": RECALL_TARGET, "MAX_FPR": MAX_FPR,
            "TH_LOW": TH_LOW, "TH_HIGH": TH_HIGH
        }, ensure_ascii=False, indent=2))
        f.write("\n\n=== CV 指标 ===\n")
        f.write(json.dumps(metrics_cv, ensure_ascii=False, indent=2))
        f.write(f"\n\n=== 挑选阈值 ===\n{th_pick}\n")
        f.write("\n\n=== 混淆矩阵(CV, 选阈值) ===\n")
        f.write(str(cm))
        f.write("\n\n=== 分类报告(CV, 选阈值) ===\n")
        f.write(cls_text)

    # 导出结果
    out = pd.DataFrame({
        "样本ID": X['id'] if 'id' in X else np.arange(len(X))+1,
        "孕周(周)": X['t'], "BMI": X['K'] if 'K' in X else np.nan,
        zh('absZ13'): X['absZ13'], zh('absZ18'): X['absZ18'], zh('absZ21'): X['absZ21'], zh('absZX'): X['absZX'],
        zh('max_absZ'): X['max_absZ'],
        zh('P'): X['P'] if 'P' in X else np.nan,
        zh('X13'): X['X13'] if 'X13' in X else np.nan,
        zh('Y18'): X['Y18'] if 'Y18' in X else np.nan,
        zh('Z21'): X['Z21'] if 'Z21' in X else np.nan,
        zh('AA'): X['AA'] if 'AA' in X else np.nan,
        zh('M'): X['M'] if 'M' in X else np.nan,
        zh('L'): X['L'] if 'L' in X else np.nan,
        zh('O'): X['O'] if 'O' in X else np.nan,
        "质控标记": X['qc_flag'], "质控原因": X['qc_reason'],
        "层1_基线候选": final_rule_hint,
        "层2_概率": prob_all,
        "分流结论": triage_labels,
        "真值(AB非空=1)": y.values
    })
    out_path = viz.savepath_cn(OUT_DIR, "female_predictions_with_evidence.csv")
    save_csv_utf8sig(out, out_path)

    print("\n=== 关键结果 ===")
    print(f"CV 评估：ROC-AUC={metrics_cv['roc_auc']:.3f}  PR-AUC={metrics_cv['pr_auc']:.3f}  Brier={metrics_cv['brier']:.3f}")
    # 以表格形式输出阈值选择
    th_cn2 = {
        '阈值': float(th_pick.get('threshold', np.nan)),
        '召回率': float(th_pick.get('recall', np.nan)),
        '假阳性率': float(th_pick.get('fpr', np.nan))
    }
    df_th2 = pd.DataFrame([th_cn2]).round(3)
    print("阈值选择：\n" + df_th2.to_string(index=False, col_space=10))
    print(f"结果导出：{out_path}")
    print(f"图表与报告保存在：{OUT_DIR}")

    viz.generate_visualizations(X, y.values, oof_prob, prob_all, th_pick, triage_labels, feat_cols, cm, OUT_DIR,
                                recall_target=RECALL_TARGET, max_fpr=MAX_FPR, tag="CV")
    print("已生成可视化图表：Confusion_CV.png、Threshold_Recall_FPR_CV.png、Probability_Distribution.png、Triage_Bar.png、Feature_Distributions.png、Scatter_Prob_vs_Features.png、Correlation_Heatmap.png、QC_Reason_Bar.png、ZFlag_vs_Label_Heatmap.png")

if __name__ == "__main__":
    main()