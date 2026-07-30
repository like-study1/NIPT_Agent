import os, re, math, warnings, json, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D

from lifelines import WeibullAFTFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
import statsmodels.formula.api as smf
import torch
import torch.nn as nn
import torch.optim as optim
HAS_TORCH = True
from sklearn.preprocessing import StandardScaler
from statsmodels.api import OLS, add_constant

warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.width', 160)

try:
    from . import viz as viz
except Exception:
    import viz as viz

def _setup_matplotlib():
    plt.style.use("ggplot")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['figure.dpi'] = 120
    plt.rcParams['lines.linewidth'] = 2.0
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['legend.fontsize'] = 9
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10

# --------------------------- 核心参数设置 ---------------------------
PATH  = r"F:\python_train\math\附件.xlsx"
SHEET = "男胎检测数据"
SCHEMA_PATH = r"F:\python_train\math\schema.json"

DETECT_WIN = (10.0, 25.0)
RISK_CUTS  = (12.0, 27.0)
THRESHOLD  = 4.0           
P0  = 0.90                 
P1  = 0.93                 
BOOT_N = 600
ALPHA  = 1 - P0
NMIN         = 50          
NUM_BINS     = 10          
K_FIXED      = 3       
LAMBDA_GROUP = 0.40        
MIN_BMI_WIDTH = 3.0           
DELTA_GRID = [i*0.5 for i in range(0, 9)] 
TAU_STEP   = 0.1
FAIL_RULE    = {"AA": 0.05, "M": 0.90, "N": 0.20}       
FAIL_BUFFERS = [(0.15, 0.0), (0.25, 0.5), (0.40, 1.0), (1.01, 1.5)]  
C_FAIL = 0.5

OUT_DIR = "./q3_outputs"
os.makedirs(OUT_DIR, exist_ok=True)
USE_JOINT_TWO_STAGE = True    # 纵向-生存联合
USE_DEEP_SURV       = True    # 深度生存增强

# ============ 工具函数 ============
def _load_schema_names(schema_path: str, sheet_name: str):
    with open(schema_path, 'r', encoding='utf-8') as f:
        schema = json.load(f)
    for sh in schema.get('sheets', []):
        if sh.get('name') == sheet_name:
            cols = sh.get('columns', [])
            letter_to_name = {c.get('letter'): c.get('name') for c in cols}
            names = [c.get('name') for c in cols]
            return letter_to_name, names
    raise ValueError(f"schema.json 中未找到工作表: {sheet_name}")

def _safe_to_csv(df: pd.DataFrame, path: str) -> str:
    try:
        from . import viz as viz
    except Exception:
        import viz as viz
    out_path = viz.savepath_cn(os.path.dirname(path) if isinstance(path, str) else '.', os.path.basename(path))
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n已导出：{out_path}")
    return out_path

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

def load_raw(PATH, SHEET):
    d0 = pd.read_excel(PATH, sheet_name=SHEET)
    m1, sn = _load_schema_names(SCHEMA_PATH, SHEET)
    sset = set(sn)
    cmr = {
        'id':   '孕妇代码',
        't_raw':'检测孕周',
        'bmi':  '孕妇BMI',
        'Ypct': 'Y染色体浓度',
    }
    cmo = {
        'age':   '年龄',
        'height':'身高',
        'weight':'体重',
        'ivf':   'IVF妊娠',
        'I':     '检测抽血次数',
        'L':     '原始读段数',
        'M':     '在参考基因组上比对的比例',
        'N':     '重复读段的比例',
        'O':     '唯一比对的读段数',
        'P':     'GC含量',
        'X13':   '13号染色体的GC含量',
        'Y18':   '18号染色体的GC含量',
        'Z21':   '21号染色体的GC含量',
        'AA':    '被过滤掉读段数的比例',
    }
    # 重命名
    kp = {**cmr}
    for k, v in cmo.items():
        if v in d0.columns:
            kp[k] = v
    da = d0[list(kp.values())].rename(columns={v:k for k,v in kp.items()})
    # 孕周标准化
    da['t'] = da['t_raw'].apply(parse_week)
    # Y 浓度单位对齐
    y99 = pd.to_numeric(da['Ypct'], errors='coerce').dropna().quantile(0.99)
    Y = pd.to_numeric(da['Ypct'], errors='coerce')
    da['Ypct'] = (Y*100.0 if y99<=1.5 else Y).clip(lower=0)

    # 清洗
    da = da[(da['t'].between(8, 30)) & (da['bmi'].between(12, 60))]
    for c in ['age','height','weight','I','L','M','N','O','P','X13','Y18','Z21','AA']:
        if c in da.columns: da[c] = pd.to_numeric(da[c], errors='coerce')
    if 'ivf' in da.columns:
        da['ivf'] = da['ivf'].astype(str).str.lower().str.contains('y|是|ivf|1|true').astype(int)

    return da

def per_subject_table(df, threshold=THRESHOLD, win=DETECT_WIN, fail_rule=None):
    r0 = []
    for pid, g0 in df.groupby('id'):
        g0 = g0.sort_values('t').copy()
        # 首次达标
        g_in = g0[(g0['t']>=win[0]) & (g0['t']<=max(win[1], g0['t'].max()+1e-9))]
        hit = g_in[g_in['Ypct']>=threshold]
        if len(hit)>0:
            duration = float(hit['t'].iloc[0]); event = 1
        else:
            duration = float(g0['t'].max()); event = 0

        # 纵向特征：log(Y+eps) ~ t
        y = np.log(np.clip(g0['Ypct'].values, 1e-4, None))
        t = g0['t'].values
        slope, intercept = 0.0, float(np.nanmean(y))
        if len(g0)>=2 and np.all(np.isfinite(y)):
            X = add_constant(t)
            fit = OLS(y, X, missing='drop').fit()
            intercept = float(fit.params[0]); slope = float(fit.params[1])

        # 失败proxy
        I = float(np.nanmax(g0['I'])) if 'I' in g0 else np.nan
        rule = FAIL_RULE if fail_rule is None else fail_rule
        AA_bad = np.nanmean((g0['AA']>=rule['AA']).astype(float)) if 'AA' in g0 else np.nan
        M_bad  = np.nanmean((g0['M']< rule['M']).astype(float))  if 'M'  in g0 else np.nan
        N_bad  = np.nanmean((g0['N']>=rule['N']).astype(float)) if 'N'  in g0 else np.nan
        parts = [
            ('M', M_bad, 0.5),
            ('N', N_bad, 0.3),
            ('AA', AA_bad, 0.2),
        ]
        weights = [w for _,v,w in parts if not math.isnan(v)]
        vals    = [v for _,v,w in parts if not math.isnan(v)]
        wts     = [w for _,v,w in parts if not math.isnan(v)]
        q_fail = float(np.average(vals, weights=wts)) if len(vals)>0 else 0.0
        if not math.isnan(I) and I>=2:
            q_fail = max(q_fail, 0.15)  # 放宽下限

        # 个体协变量
        def agg(col, func=np.nanmedian):
            return float(func(g0[col])) if col in g0.columns else np.nan

        row = {
            'id': pid,
            'duration': duration, 'event': event,
            'BMI': agg('bmi'),
            'age': agg('age'), 'height': agg('height'), 'weight': agg('weight'),
            'ivf': int(agg('ivf', np.nanmax)) if 'ivf' in g0 else 0,
            'L': agg('L', np.nanmedian), 'M': agg('M', np.nanmedian),
            'N': agg('N', np.nanmedian), 'O': agg('O', np.nanmedian),
            'P': agg('P', np.nanmedian), 'X13': agg('X13', np.nanmedian),
            'Y18': agg('Y18', np.nanmedian), 'Z21': agg('Z21', np.nanmedian),
            'slope_logY': slope, 'intercept_logY': intercept,
            'q_fail': q_fail
        }
        r0.append(row)
    sub = pd.DataFrame(r0)

    # 过滤
    sub = sub[(sub['duration']>=8) & (sub['BMI'].between(12, 60))]
    return sub

def fit_longitudinal_mixedlm(df):
    try:

        d0 = df.copy()
        d0 = d0.dropna(subset=['id','t','Ypct']).copy()
        d0['logY'] = np.log(np.clip(pd.to_numeric(d0['Ypct'], errors='coerce'), 1e-4, None))
        vc = d0['id'].value_counts()
        keep_ids = vc[vc>=2].index
        d0 = d0[d0['id'].isin(keep_ids)]
        if len(d0)==0:
            raise ValueError('no longitudinal subjects with >=2 obs')
        # MixedLM 需要按组变量
        md = smf.mixedlm("logY ~ t", d0, groups=d0["id"], re_formula="~ t")
        mdf = md.fit(method='lbfgs', reml=True, maxiter=200, disp=False)
        # 提取随机效应
        re = mdf.random_effects  # dict: id -> {'Intercept':a, 't':b}
        rows = []
        for pid, eff in re.items():
            a = float(eff.get('Intercept', 0.0)); b = float(eff.get('t', 0.0))
            rows.append({'id': pid, 're_intercept': a, 're_slope': b})
        re_df = pd.DataFrame(rows)
        return re_df
    except Exception:
        #使用 OLS 个体拟合获取截距/斜率
        rows = []
        for pid, g0 in df.groupby('id'):
            g0 = g0.sort_values('t')
            y = np.log(np.clip(pd.to_numeric(g0['Ypct'], errors='coerce').values, 1e-4, None))
            t = pd.to_numeric(g0['t'], errors='coerce').values
            if np.sum(np.isfinite(y))>=2 and np.sum(np.isfinite(t))>=2:
                X = add_constant(t)
                try:
                    fit = OLS(y, X, missing='drop').fit()
                    rows.append({'id': pid, 're_intercept': float(fit.params[0]), 're_slope': float(fit.params[1])})
                except Exception:
                    continue
        return pd.DataFrame(rows)

def calibrate_fail_rules_from_data(df, base_rule=FAIL_RULE, target_rates=None):
    """
    - AA: 取高分位阈值（如 90% 或 95%），表示比例偏高为“差”
    - M : 取低分位阈值（如 20% 或 25%），表示比例偏低为“差”
    - N : 取高分位阈值（如 90% 或 95%），表示比例偏高为“差”
    target_rates: dict，如 {'AA':0.10,'M':0.25,'N':0.10}
    """
    if target_rates is None:
        target_rates = {'AA': 0.05, 'M': 0.15, 'N': 0.05}
    rule = dict(base_rule)
    def q(series, qv):
        x = pd.to_numeric(series, errors='coerce')
        x = x.replace([np.inf, -np.inf], np.nan).dropna()
        if len(x)==0:
            return None
        return float(np.nanquantile(x, qv))
    try:
        if '被过滤掉读段数的比例' in df.columns:
            thr_AA = q(df['被过滤掉读段数的比例'], 1.0 - target_rates.get('AA', 0.10))
        elif 'AA' in df.columns:
            thr_AA = q(df['AA'], 1.0 - target_rates.get('AA', 0.10))
        else:
            thr_AA = None
        if '在参考基因组上比对的比例' in df.columns:
            thr_M = q(df['在参考基因组上比对的比例'], target_rates.get('M', 0.25))
        elif 'M' in df.columns:
            thr_M = q(df['M'], target_rates.get('M', 0.25))
        else:
            thr_M = None
        if '重复读段的比例' in df.columns:
            thr_N = q(df['重复读段的比例'], 1.0 - target_rates.get('N', 0.10))
        elif 'N' in df.columns:
            thr_N = q(df['N'], 1.0 - target_rates.get('N', 0.10))
        else:
            thr_N = None
        if thr_AA is not None: rule['AA'] = thr_AA
        if thr_M  is not None: rule['M']  = thr_M
        if thr_N  is not None: rule['N']  = thr_N
    except Exception as _:
        pass
    return rule

def fit_aft(sub):
    """
    多因素 AFT（Weibull）建模 T*，处理右删失，返回模型与标准化器
    加入特征稳健性处理，并使用 L2 正则以避免病态解。
    """
    base_feats = ['BMI','age','height','weight','ivf','L','M','N','O','P','X13','Y18','Z21','slope_logY','intercept_logY']
    # 动态加入联合模型随机效应特征
    for extra in ['re_intercept','re_slope']:
        if extra in sub.columns and extra not in base_feats:
            base_feats.append(extra)
    Xr = sub[base_feats].copy()
    # 缺失/无穷清理并用中位数进行填充
    for c in base_feats:
        if c in Xr.columns:
            Xr[c] = pd.to_numeric(Xr[c], errors='coerce')
            Xr[c] = Xr[c].replace([np.inf, -np.inf], np.nan)
            med = np.nanmedian(Xr[c].values)
            if not np.isfinite(med):
                med = 0.0
            Xr[c] = Xr[c].fillna(med)
    # 1) 去常量/低方差特征
    keep = []
    for c in base_feats:
        v = float(np.nanvar(Xr[c].values))
        if np.isfinite(v) and v > 1e-8:
            keep.append(c)
    Xr = Xr[keep]
    # 2) 去除极高相关的一侧特征，0.995
    if Xr.shape[1] > 1:
        corr = Xr.corr(numeric_only=True).abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop_cols = [column for column in upper.columns if any(upper[column] > 0.995)]
        Xr = Xr.drop(columns=drop_cols, errors='ignore')
    feats = list(Xr.columns)
    # 标准化
    scaler = StandardScaler()
    Xz = pd.DataFrame(scaler.fit_transform(Xr), columns=feats, index=sub.index)
    # 训练
    da = pd.concat([sub[['duration','event']], Xz], axis=1)
    da = da.replace([np.inf, -np.inf], np.nan).dropna()
    aft = WeibullAFTFitter(penalizer=1e-2)
    aft.fit(da, duration_col='duration', event_col='event')
    return aft, scaler, feats

if HAS_TORCH:
    class DeepSurvNet(nn.Module):
        def __init__(self, in_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 64), nn.ReLU(),
                nn.Linear(64, 32), nn.ReLU(),
                nn.Linear(32, 1)
            )
        def forward(self, x):
            return self.net(x).squeeze(-1)

    def train_deepsurv(sub, feature_cols, epochs=200, lr=1e-3, weight_decay=1e-4, verbose=False):
        # 准备数据
        X = sub[feature_cols].copy()
        kept_cols = []
        for c in feature_cols:
            x = pd.to_numeric(X[c], errors='coerce')
            med = np.nanmedian(x.values)
            if not np.isfinite(med):
                continue  # 丢弃全NaN列
            X[c] = x.fillna(med)
            kept_cols.append(c)
        if len(kept_cols) < 2:
            print(f"[INFO] DeepSurv 可用特征不足: {len(kept_cols)} 列")
            return None, None, None
        X = X[kept_cols]
        # 标准化
        scaler = StandardScaler()
        Xz = scaler.fit_transform(X.values)
        durations = sub['duration'].values.astype(float)
        events    = sub['event'].values.astype(int)
        # 过滤非有限样本
        mask = np.isfinite(durations) & np.isfinite(events)
        mask &= np.all(np.isfinite(Xz), axis=1)
        Xz = Xz[mask]
        durations = durations[mask]
        events = events[mask]
        if Xz.shape[0] < 10:
            print(f"[INFO] DeepSurv 可用样本不足: n={Xz.shape[0]} (<10)")
            return None, None, None
        # 转张量
        x_t = torch.tensor(Xz, dtype=torch.float32)
        t_t = torch.tensor(durations, dtype=torch.float32)
        e_t = torch.tensor(events.astype(np.float32), dtype=torch.float32)
        model = DeepSurvNet(in_dim=Xz.shape[1])
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        def neg_partial_loglik(y_pred, t, e):
            order = torch.argsort(t, descending=True)
            t_, e_, y_ = t[order], e[order], y_pred[order]
            hazard_logcumsum = torch.logcumsumexp(y_, dim=0)
            loglik = torch.sum((y_ - hazard_logcumsum) * e_)
            return -loglik / (torch.sum(e_) + 1e-8)

        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            y = model(x_t)
            loss = neg_partial_loglik(y, t_t, e_t)
            loss.backward()
            opt.step()
            if verbose and (ep%50==0 or ep==epochs-1):
                with torch.no_grad():
                    ci = concordance_index(durations, -y.detach().numpy(), events)
                print(f"DeepSurv ep={ep} loss={loss.item():.4f} c-index={ci:.3f}")
        return model, scaler, kept_cols
else:
    DeepSurvNet = None
    def train_deepsurv(*args, **kwargs):
        return None, None, None

def predict_survival_curves(aft, scaler, feats, sub, t_grid):
    """
    为每个个体 i 生成 S_i(t)；返回 dict: id -> S(t) ndarray(len(t_grid))
    """
    S = {}
    X = sub[feats].copy()
    # 缺失也用中位填充
    for c in feats:
        med = np.nanmedian(X[c].values)
        X[c] = X[c].fillna(med)
    Xz = pd.DataFrame(scaler.transform(X), columns=feats, index=sub.index)

    for idx, row in Xz.iterrows():
        surv_fn = aft.predict_survival_function(row.to_frame().T, times=t_grid)
        S_i = np.clip(surv_fn.values.flatten(), 0, 1)
        S[sub.loc[idx, 'id']] = S_i
    return S

def failure_buffer(q_fail):
    """连续缓冲映射"""
    # 分段线性控制
    x0, y0 = 0.0, 0.0
    x1, y1 = 0.40, 1.2
    if q_fail <= x0:
        return 0.0
    if q_fail >= 1.0:
        return 1.5
    # 线性插值
    buf = y0 + (y1 - y0) * (q_fail - x0) / (x1 - x0)
    return float(np.clip(buf, 0.0, 1.5))

def risk_weight(t):
    a, b = RISK_CUTS
    if t <= a: return 1.0
    if t <= b: return 3.0
    return 6.0

def expected_risk(F_group, t_grid, tau, delta):
    """
    期望风险
    E[R(T_conf)] = R(τ)F(τ) + R(τ+Δ)[F(τ+Δ)-F(τ)] + R(28^+) [1 - F(τ+Δ)]
    """
    F_tau  = float(np.interp(tau,  t_grid, F_group))
    F_taup = float(np.interp(min(tau+delta, t_grid[-1]), t_grid, F_group))
    # 风险分段代表点
    R_tau  = risk_weight(tau)
    R_taup = risk_weight(tau+delta)
    R_late = risk_weight(28.001)
    return R_tau*F_tau + R_taup*(F_taup - F_tau) + R_late*(1.0 - F_taup)

def plot_coeff_importance(aft, out_dir):
    viz.plot_coeff_importance(aft, out_dir)

def plot_bmi_t_hex(df, out_dir):
    viz.plot_bmi_t_hex(df, out_dir)

def plot_overall_F_and_LCB(S_dict, t_grid, out_dir):
    viz.plot_overall_F_and_LCB(S_dict, t_grid, out_dir, P0=P0, P1=P1)

def plot_risk_heatmap(F_group, t_grid, out_dir, name='risk_heatmap.png'):
    viz.plot_risk_heatmap(F_group, t_grid, out_dir, name=name, detect_win=DETECT_WIN, delta_grid=DELTA_GRID, tau_step=TAU_STEP)

def plot_qfail_bars(groups, out_dir):
    viz.plot_qfail_bars(groups, out_dir)

def group_F_and_LCB(ids, S_dict, t_grid, n_boot=BOOT_N, alpha=ALPHA, rng_seed=2025):
    """
    由个体 S_i(t) 得组平均 F(t)=1-mean(S_i) 及 bootstrap 下界
    """
    if len(ids)==0:
        return None, None
    # 组平均
    Sm = np.vstack([S_dict[i] for i in ids])
    F_group = 1.0 - Sm.mean(axis=0)
    # bootstrap 下界
    rng = np.random.RandomState(rng_seed)
    F_samps = []
    for b in range(n_boot):
        samp_ids = rng.choice(ids, size=len(ids), replace=True)
        Sb = np.vstack([S_dict[i] for i in samp_ids])
        F_samps.append(1.0 - Sb.mean(axis=0))
    F_arr = np.vstack(F_samps)  # (boot, len(t))
    F_lcb = np.quantile(F_arr, q=alpha, axis=0)
    return F_group, F_lcb

def group_F_and_LCB_empirical(sub, ids, t_grid, n_boot=BOOT_N, alpha=ALPHA, rng_seed=2025):
    """
    使用 Kaplan–Meier 对组内个体的 (duration, event) 做经验估计，返回 F(t) 与 bootstrap 下界
    """
    if len(ids)==0:
        return None, None
    df_g = sub.loc[sub['id'].isin(ids), ['duration','event']].copy()
    if len(df_g)==0:
        return None, None
    kmf = KaplanMeierFitter()
    kmf.fit(durations=df_g['duration'].values, event_observed=df_g['event'].values)
    S = np.clip(kmf.survival_function_at_times(t_grid).values.astype(float), 0, 1)
    F_group = 1.0 - S
    # bootstrap 下界（按个体重进行采样）
    rng = np.random.RandomState(rng_seed)
    F_samps = []
    ids_arr = np.array(ids)
    for _ in range(n_boot):
        samp_ids = rng.choice(ids_arr, size=len(ids_arr), replace=True)
        dsub = sub.loc[sub['id'].isin(samp_ids), ['duration','event']]
        km = KaplanMeierFitter()
        km.fit(durations=dsub['duration'].values, event_observed=dsub['event'].values)
        S_b = np.clip(km.survival_function_at_times(t_grid).values.astype(float), 0, 1)
        F_samps.append(1.0 - S_b)
    F_arr = np.vstack(F_samps)
    F_lcb = np.quantile(F_arr, q=alpha, axis=0)
    return F_group, F_lcb

def optimize_tau_delta(F_group, F_lcb, t_grid, p0=P0, p1=P1, win=DETECT_WIN):
    """
    在约束 F_lcb(τ)>=p0, F_lcb(τ+Δ)>=p1 且 τ, τ+Δ ∈ [10,25] 下，搜索 (τ,Δ) 最小化期望风险
    """
    best = None
    eps = 1e-9
    taus = np.arange(win[0], win[1]+1e-9, TAU_STEP)
    for tau in taus:
        # 约束1：首检机会约束
        if float(np.interp(tau, t_grid, F_lcb)) < p0:
            continue
        for delta in DELTA_GRID:
            t2 = tau + delta
            if t2 > win[1]: 
                continue
            if float(np.interp(t2, t_grid, F_lcb)) < p1:
                continue
            risk = expected_risk(F_group, t_grid, tau, delta)
            if best is None:
                best = {'tau': float(tau), 'delta': float(delta), 'risk': float(risk)}
            else:
                if (risk < best['risk'] - eps) or (abs(risk - best['risk']) <= eps and ((tau < best['tau'] - eps) or (abs(tau - best['tau']) <= eps and delta < best['delta'] - eps))):
                    best = {'tau': float(tau), 'delta': float(delta), 'risk': float(risk)}
    return best 

# ============ DP 分段 ============
def dp_partition_bmi(sub, S_dict, t_grid, n_bins=NUM_BINS, nmin=NMIN, k_fixed=K_FIXED, lam=LAMBDA_GROUP, use_km=False, min_bmi_width=MIN_BMI_WIDTH):
    """
    在 BMI 轴上做候选 bin（分位点），预计算每个连续段的最优(τ,Δ)与代价 risk，
    用 DP 求全局最优切分方案（固定K或带组数惩罚）
    """
    # 构造 bin
    bmi_vals = sub['BMI'].values
    qs = np.linspace(0, 1, n_bins+1)
    edges = np.unique(np.quantile(bmi_vals, qs))
    if len(edges) < 3:
        edges = np.linspace(bmi_vals.min(), bmi_vals.max(), 4)
    # 归类入 bin
    sub = sub.copy()
    sub['bin'] = pd.cut(sub['BMI'], bins=edges, include_lowest=True, right=False, labels=False)
    sub.loc[sub['BMI']>=edges[-1], 'bin'] = len(edges)-2  # 右端点并入

    # 每个bin的id列表
    bin_ids = []
    for b in range(len(edges)-1):
        ids = sub.loc[sub['bin']==b, 'id'].tolist()
        bin_ids.append(ids)

    B = len(edges)-1
    # 预计算段 (i..j)
    seg = [[None]*B for _ in range(B)]
    for i in range(B):
        ids_accum = []
        for j in range(i, B):
            ids_accum += bin_ids[j]
            # BMI 宽度约束：跳过过窄区间
            width = float(edges[j+1] - edges[i])
            if width < float(min_bmi_width):
                continue
            if len(ids_accum) < nmin:
                continue
            if use_km:
                F_group, F_lcb = group_F_and_LCB_empirical(sub, ids_accum, t_grid)
            else:
                F_group, F_lcb = group_F_and_LCB(ids_accum, S_dict, t_grid)
            if F_group is None: continue
            best = optimize_tau_delta(F_group, F_lcb, t_grid)
            if best is None:    continue
            # 失败率与缓冲
            q_fail = float(np.mean(sub.loc[sub['id'].isin(ids_accum), 'q_fail'].values))
            buf = failure_buffer(q_fail)
            tau_buf = min(best['tau'] + buf, DETECT_WIN[1])
            # 保障度（在 τ_buf 和 二检 τ_buf+Δ 上）
            Ftau_lcb  = float(np.interp(tau_buf, t_grid, F_lcb))
            Ftaup_lcb = float(np.interp(min(tau_buf+best['delta'], t_grid[-1]), t_grid, F_lcb))
            seg[i][j] = {
                'i': i, 'j': j,
                'bmi_lo': float(edges[i]), 'bmi_hi': float(edges[j+1]),
                'n': len(ids_accum),
                'tau': best['tau'], 'delta': best['delta'], 'risk': best['risk'],
                'q_fail': q_fail, 'buf': buf,
                'tau_buf': tau_buf, 'F_lcb_tau': Ftau_lcb, 'F_lcb_tau2': Ftaup_lcb
            }

    # DP
    INF = 1e12
    if k_fixed:
        maxK = k_fixed
        dp = [[INF]*B for _ in range(maxK+1)]
        pre= [[None]*B for _ in range(maxK+1)]
        # k=1
        for j in range(B):
            if seg[0][j] is not None:
                dp[1][j] = seg[0][j]['risk']
                pre[1][j] = (0, j)
        # k>=2
        for k in range(2, maxK+1):
            for j in range(k-1, B):
                best = INF; pr=None
                for i in range(k-2, j):
                    if dp[k-1][i] >= INF: continue
                    if seg[i+1][j] is None: continue
                    c = dp[k-1][i] + seg[i+1][j]['risk']
                    if c < best:
                        best = c; pr=(i+1, j)
                dp[k][j]=best; pre[k][j]=pr
        k_star = maxK; j_star=B-1
    else:
        # 不固定组数：用组数惩罚
        maxK = B
        dp = [[INF]*B for _ in range(maxK+1)]
        pre= [[None]*B for _ in range(maxK+1)]
        # k=1
        for j in range(B):
            if seg[0][j] is not None:
                dp[1][j] = seg[0][j]['risk'] + LAMBDA_GROUP
                pre[1][j] = (0, j)
        # k>=2
        for k in range(2, maxK+1):
            for j in range(k-1, B):
                best = INF; pr=None
                for i in range(k-2, j):
                    if dp[k-1][i] >= INF: continue
                    if seg[i+1][j] is None: continue
                    c = dp[k-1][i] + seg[i+1][j]['risk'] + LAMBDA_GROUP
                    if c < best:
                        best = c; pr=(i+1, j)
                dp[k][j]=best; pre[k][j]=pr
        # 从所有 k 里选最小
        end_vals = [(k, dp[k][B-1]) for k in range(1, maxK+1)]
        k_star, _ = min(end_vals, key=lambda x: x[1]); j_star=B-1

    # 回溯
    groups = []
    k, j = k_star, j_star
    while k>=1 and j is not None and pre[k][j] is not None:
        i, jj = pre[k][j]
        info = seg[i][jj]
        groups.append(info)
        j = i-1; k = k-1
    groups = groups[::-1]

    # 单调性后处理：τ应非递减
    taus = [g['tau_buf'] for g in groups]
    for idx in range(1, len(taus)):
        if taus[idx] < taus[idx-1]:
            taus[idx] = taus[idx-1]
    for idx, g in enumerate(groups):
        g['tau_buf_mono'] = float(min(max(taus[idx], DETECT_WIN[0]), DETECT_WIN[1]))
    return groups, edges

# ============ 主流程 ============
def main():
    _setup_matplotlib()
    print("读取与预处理")
    raw = load_raw(PATH, SHEET)
    adaptive_rule = calibrate_fail_rules_from_data(raw, base_rule=FAIL_RULE,
                                                   target_rates={'AA':0.05,'M':0.15,'N':0.05})

    print("构建个体级 T*与多因素/纵向特征")
    sub = per_subject_table(raw, fail_rule=adaptive_rule)

    if len(sub) < max(120, 2*NMIN):
        print(f"[WARN] 有效个体数 {len(sub)} 偏少，建议检查数据或放宽过滤")

    print("AFT(Weibull) 多因素生存建模（含纵向斜率/截距特征）")
    aft, scaler, feats = fit_aft(sub)
    # 终端输出美化
    try:
        aft_sum = aft.summary.reset_index()
        aft_sum = aft_sum[aft_sum['param'].isin(['lambda_','rho_'])]
        label_map = {
            'BMI': 'BMI', 'age': '年龄', 'height': '身高', 'weight': '体重', 'ivf': 'IVF妊娠',
            'L': '原始读段数', 'M': '比对比例', 'N': '重复读段比例', 'O': '唯一比对读段数', 'P': 'GC含量',
            'X13': '13号染色体GC', 'Y18': '18号染色体GC', 'Z21': '21号染色体GC',
            'slope_logY': 'log(Y)斜率', 'intercept_logY': 'log(Y)截距',
            'Intercept': '截距'
        }
        if 'covariate' in aft_sum.columns:
            aft_sum['covariate'] = aft_sum['covariate'].map(label_map).fillna(aft_sum['covariate'])
        col_map = {
            'covariate': '变量',
            'param': '参数',
            'coef': '系数',
            'se(coef)': '系数标准误',
            'z': 'z值',
            'p': 'P值',
            'coef lower 95%': '系数95%下界',
            'coef upper 95%': '系数95%上界',
        }
        aft_sum = aft_sum.rename(columns={k: v for k, v in col_map.items() if k in aft_sum.columns})
        if '参数' in aft_sum.columns:
            aft_sum['参数'] = aft_sum['参数'].map({'lambda_':'时间尺度(λ)','rho_':'形状(ρ)'}).fillna(aft_sum['参数'])
        order = ['变量','参数','系数','系数标准误','z值','P值','系数95%下界','系数95%上界']
        order = [c for c in order if c in aft_sum.columns]
        df_show = aft_sum[order].copy().round(3)
        print("\n=== AFT(Weibull) 模型摘要 ===")
        print(df_show.to_string(index=False, col_space=10))
    except Exception:
        print("\n[AFT 摘要显示回退] 直接显示原始摘要：")
        print(aft.summary)
    # AFT 系数重要性
    viz.plot_coeff_importance(aft, OUT_DIR)
    # 个体化 S_i(t)
    print("生成个体化生存曲线 S_i(t)")
    t_grid = np.linspace(10, 25, 301)
    S_dict = predict_survival_curves(aft, scaler, feats, sub, t_grid)

    # 两阶段纵向-生存联合增强
    if USE_JOINT_TWO_STAGE:
        print("纵向-生存联合增强（两阶段 MixedLM 随机效应）")
        re_df = fit_longitudinal_mixedlm(load_raw(PATH, SHEET))
        if re_df is not None and len(re_df)>0:
            sub = sub.merge(re_df, on='id', how='left')
            # 使用增强后的特征重新训练与生成 S_i
            aft_j, scaler_j, feats_j = fit_aft(sub)
            S_dict = predict_survival_curves(aft_j, scaler_j, feats_j, sub, t_grid)
    # 总体 F/LCB 曲线
    viz.plot_overall_F_and_LCB(S_dict, t_grid, OUT_DIR, P0=P0, P1=P1)
    # BMI×孕周 密度图
    viz.plot_bmi_t_hex(raw.rename(columns={'bmi':'BMI'}).rename(columns=str.lower), OUT_DIR) if 'bmi' in raw.columns else viz.plot_bmi_t_hex(raw, OUT_DIR)

    #深度生存增强（DeepSurv）
    if USE_DEEP_SURV and HAS_TORCH:
        try:
            print("深度生存增强（DeepSurv）")
            deep_feats = ['BMI','age','height','weight','ivf','L','M','N','O','P','X13','Y18','Z21','slope_logY','intercept_logY']
            if 're_intercept' in sub.columns and 're_slope' in sub.columns:
                deep_feats = deep_feats + ['re_intercept','re_slope']
            model_ds, scaler_ds, used_cols = train_deepsurv(sub, deep_feats, epochs=120, lr=1e-3, weight_decay=1e-4)
            if model_ds is not None:
                Xd = sub[used_cols].copy()
                for c in used_cols:
                    Xd[c] = pd.to_numeric(Xd[c], errors='coerce').fillna(np.nanmedian(Xd[c]))
                Xdz = torch.tensor(scaler_ds.transform(Xd.values), dtype=torch.float32)
                with torch.no_grad():
                    risk = model_ds(Xdz).detach().numpy()
                ci = concordance_index(sub['duration'].values, -risk, sub['event'].values)
                print(f"DeepSurv 训练完成，样本内 C-index={ci:.3f}")
            else:
                print("[INFO] DeepSurv 样本不足或数据异常，已跳过训练")
        except Exception as err:
            print(f"[WARN] DeepSurv 训练失败，已跳过。原因: {type(err).__name__}: {err}")

    # 直观图：BMI分位上的组平均 F(t)
    viz.plot_F_t_by_BMI_quantiles(sub, S_dict, t_grid, P0, OUT_DIR)

    # DP 分段 + (τ, Δ) 优化（DRO约束 + 失败缓冲 + 单调性）
    print("DP 在 BMI 轴上分段，并联动 (τ, Δ) 优化（鲁棒与失败缓冲）")
    groups, edges = dp_partition_bmi(sub, S_dict, t_grid, use_km=True, min_bmi_width=MIN_BMI_WIDTH)

    if len(groups)==0:
        print("[ERROR] 未找到满足机会/鲁棒约束与样本量的可行分段。请调小 P0/P1、增大 NUM_BINS 或降低 NMIN")
        return

    # 汇总结果表
    rows = []
    for g in groups:
        rows.append({
            "BMI区间": f"[{g['bmi_lo']:.1f}, {g['bmi_hi']:.1f})",
            "样本量": g['n'],
            "τ*(首检,基线)(周)": round(g['tau'],2),
            "Δ*(二检)(周)": round(g['delta'],2),
            "τ*(含失败缓冲)(周)": round(g['tau_buf'],2),
            "τ*(含缓冲,单调)(周)": round(g['tau_buf_mono'],2),
            "F_LCB(τ*)": round(g['F_lcb_tau'],3),
            "F_LCB(τ*+Δ*)": round(g['F_lcb_tau2'],3),
            "期望风险(基线)": round(g['risk'],3),
            "失败率proxy": round(g['q_fail'],3),
            "缓冲(周)": g['buf'],
        })
    res = pd.DataFrame(rows)
    res.attrs['FAIL_RULE'] = adaptive_rule
    # 不再导出DRO过程表，只保留最终推荐表
    print("\n=== 建议 BMI 分组与 (τ, Δ)（连续缓冲 + 单调性） ===")
    print(res.to_string(index=False))
    # 生成“最佳NIPT时点”的推荐表
    print("生成BMI分组的最佳NIPT时点推荐表")
    rec = res.copy()
    rec["推荐首检τ*(周)"] = rec["τ*(含缓冲,单调)(周)"]
    rec["推荐Δ*(周)"] = rec["Δ*(二检)(周)"]
    rec["推荐τ*+Δ*(周)"] = np.minimum(rec["推荐首检τ*(周)"] + rec["推荐Δ*(周)"], DETECT_WIN[1])
    cols = [
        "BMI区间","样本量","推荐首检τ*(周)","推荐Δ*(周)","推荐τ*+Δ*(周)",
        "F_LCB(τ*)","F_LCB(τ*+Δ*)","期望风险(基线)","失败率proxy","缓冲(周)"
    ]
    rec = rec[cols]
    out_tbl = os.path.join(OUT_DIR, "q3_groups_recommendations.csv")
    _safe_to_csv(rec, out_tbl)
    # 以该组 F_group 生成 (τ,Δ) 风险热图
    ids_all = sub['id'].tolist()
    Fg, _ = group_F_and_LCB(ids_all, S_dict, t_grid, n_boot=200, alpha=ALPHA)
    if Fg is not None:
        viz.plot_risk_heatmap(Fg, t_grid, OUT_DIR, name='risk_heatmap_overall.png')

    # 各组的鲁棒下界曲线与 (τ, τ+Δ) 标注
    viz.plot_F_LCB_by_group(groups, sub, S_dict, t_grid, OUT_DIR, P0=P0, P1=P1, alpha=ALPHA, group_F_and_LCB_fn=group_F_and_LCB)
    viz.plot_qfail_bars(groups, OUT_DIR)

if __name__ == "__main__":
    main()