import re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from patsy import dmatrix
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.regression.mixed_linear_model import MixedLM
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
try:
    from sklearn.preprocessing import SplineTransformer
    HAVE_SPLINE = True
except Exception:
    HAVE_SPLINE = False

warnings.filterwarnings("ignore")

# 终端列宽对齐与显示宽度
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.width', 160)

PATH = r"F:\python_train\math\附件.xlsx"       
SHEET = "男胎检测数据"                           

# ---------- 工具函数 ----------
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

# ---------- 读取数据 ----------                     
a0 = pd.read_excel(PATH, sheet_name=SHEET)
m0 = {
    'id':   '孕妇代码',
    't_raw':'检测孕周',
    'bmi':  '孕妇BMI',
    'Ypct': 'Y染色体浓度',
    'L':    '原始读段数',
    'M':    '在参考基因组上比对的比例',
    'N':    '重复读段的比例',
    'O':    '唯一比对的读段数  ',
    'gc':   'GC含量',
    'AA':   '被过滤掉读段数的比例',
    'YZ':   'Y染色体的Z值',
    'XZ':   'X染色体的Z值',
    'GC13': '13号染色体的GC含量',
    'GC18': '18号染色体的GC含量',
    'GC21': '21号染色体的GC含量',
}
m1 = {k: v for k, v in m0.items() if v in a0.columns}
d0 = a0[list(m1.values())].rename(columns={v: k for k, v in m1.items()})

# ---------- 预处理 ----------
d0['t'] = d0['t_raw'].apply(parse_week)

y_max = pd.to_numeric(d0['Ypct'], errors='coerce').dropna().quantile(0.99)
Y = pd.to_numeric(d0['Ypct'], errors='coerce')
if y_max<=1.5:
    d0['Ypct'] = Y*100.0
else:
    d0['Ypct'] = Y
d0['Ypct'] = d0['Ypct'].clip(lower=0)  

# 比对比例、GC含量数值化
for c in ['L','O']:
    d0[c] = pd.to_numeric(d0[c], errors='coerce')
for c in ['M','N','AA','gc','GC13','GC18','GC21']:
    if c in d0.columns:
        d0[c] = pd.to_numeric(d0[c], errors='coerce')

# 主分析集合理范围过滤
mask = (
    d0['t'].between(10, 30) &
    d0['bmi'].between(12, 60) &
    d0['Ypct'].notna()
)
a_main = d0.loc[mask].copy()
e1 = 1e-4
a_main['logY'] = np.log(a_main['Ypct'] + e1)

# ---------- 质量子集分析 ----------
q_sub = a_main.copy()
if 'gc' in q_sub.columns:
    gc_10, gc_90 = a_main['gc'].quantile([0.1, 0.9])
    q_sub = q_sub[(q_sub['gc'].between(gc_10, gc_90)) | q_sub['gc'].isna()]

if 'AA' in q_sub.columns:
    aa_95 = a_main['AA'].quantile(0.95)
    q_sub = q_sub[(q_sub['AA'] <= aa_95) | q_sub['AA'].isna()]

# 确保质量子集有 logY 列
if len(q_sub) > 0:
    q_sub['logY'] = np.log(q_sub['Ypct'] + e1)

# 质量子集回归分析
if len(q_sub) > 50:
    qual_formula = "logY ~ t + bmi + M + N + AA + gc + L + O"
    m2_qual = smf.ols(qual_formula, data=q_sub).fit(cov_type="HC3")

# ---------- 岭回归分析 ----------
xv = ['t', 'bmi', 'M', 'N', 'AA', 'gc', 'L', 'O']
x_cols = [var for var in xv if var in a_main.columns and a_main[var].notna().sum() > 0]

x_ = a_main[x_cols].fillna(a_main[x_cols].median())
y_ = a_main['logY']

# 特征标准化
sc_ = StandardScaler()
X_scaled = sc_.fit_transform(x_)

# 交叉验证选择最优alpha
rgcv = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
rgcv.fit(X_scaled, y_)

# 拟合最终模型
rgf = Ridge(alpha=rgcv.alpha_)
rgf.fit(X_scaled, y_)

# 简化模型-基于岭回归系数选择重要变量
impv = [var for var, coef in zip(x_cols, rgf.coef_) if abs(coef) > 0.01]
f2 = "logY ~ " + " + ".join(impv)

# 拟合简化OLS模型
m_red = smf.ols(f2, data=a_main).fit(cov_type="HC3")

# ---------- OLS模型分析 ----------  
f_base  = "logY ~ t + bmi"
f_inter = "logY ~ t + bmi + t:bmi"
f_full  = "logY ~ t + bmi + t:bmi + M + N + AA + gc + L + O"

def fit_ols(df, formula, cluster=None):
    model = smf.ols(formula, data=df).fit(
        cov_type=("cluster" if cluster else "HC3"),
        cov_kwds={'groups': df[cluster]} if cluster else None
    )
    return model

# 簇稳健（按孕妇代码）OLS模型
clu_col = 'id' if 'id' in a_main.columns else None
m0 = fit_ols(a_main, f_base, cluster=clu_col)
m1 = fit_ols(a_main, f_inter, cluster=clu_col)
m2 = fit_ols(a_main, f_full, cluster=clu_col)

print("\n=== OLS（聚类稳健）摘要 ===")

def _pp(df, title=None, digits=3):
    df_show = df.copy().round(digits)
    if title:
        print(f"\n=== {title} ===")
    print(df_show.to_string(index=False, col_space=10))

def _poc(res, name):
    conf = res.conf_int()
    names = res.params.index.tolist()
    _label_map_cli = {
        't': '孕周',
        'bmi': 'BMI',
        'M': '在参考基因组上比对的比例',
        'N': '重复读段比例',
        'AA': '被过滤掉读段数的比例',
        'gc': 'GC 含量',
        'L': '原始读段数',
        'O': '唯一比对的读段数',
        't:bmi': '孕周×BMI',
        'Intercept': '截距',
        'const': '截距'
    }
    names_cn = [_label_map_cli.get(n, n) for n in names]
    df_cn = pd.DataFrame({
        '变量': names_cn,
        '系数': res.params.values,
        '标准误': res.bse.values,
        't值': res.tvalues.values,
        'P值': res.pvalues.values,
        '95%下界': conf[0].values,
        '95%上界': conf[1].values,
    })
    _pp(df_cn, title=name, digits=3)

_poc(m0, 'OLS M1')
_poc(m1, 'OLS M2')
_poc(m2, 'OLS M3')

# ---------- 交叉验证与模型对比 ----------
def _get_cv_splitter(df, group_col='id', n_splits=5):
    groups = df[group_col] if (group_col in df.columns) else None
    if groups is not None:
        nunique = groups.nunique()
        if nunique >= n_splits:
            return GroupKFold(n_splits=n_splits), groups
    return KFold(n_splits=5, shuffle=True, random_state=42), None

def _build_preprocessor(X_df):
    poly_cols = [c for c in ['t', 'bmi'] if c in X_df.columns]
    other_cols = [c for c in X_df.columns if c not in poly_cols]
    transformers = []
    if len(poly_cols) > 0:
        if HAVE_SPLINE:
            for c in poly_cols:
                transformers.append((
                    f'spline_{c}',
                    Pipeline([
                        ('imp', SimpleImputer(strategy='median')),
                        ('spline', SplineTransformer(degree=3, n_knots=6, include_bias=False))
                    ]),
                    [c]
                ))
        else:
            transformers.append((
                'poly_tb',
                Pipeline([
                    ('imp', SimpleImputer(strategy='median')),
                    ('poly', PolynomialFeatures(degree=2, include_bias=False))
                ]),
                poly_cols
            ))
    if len(other_cols) > 0:
        transformers.append((
            'num_rest',
            Pipeline([
                ('imp', SimpleImputer(strategy='median'))
            ]),
            other_cols
        ))
    ct = ColumnTransformer(transformers=transformers, remainder='drop')
    return ct

def _run_cv_r2(pipe, X_df, y_log, y_orig, splitter, groups=None):
    r2_log_scores, r2_orig_scores = [], []
    if isinstance(splitter, GroupKFold):
        iterator = splitter.split(X_df, y_log, groups)
    else:
        iterator = splitter.split(X_df, y_log)
    for tr_idx, te_idx in iterator:
        X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y_log.iloc[tr_idx], y_log.iloc[te_idx]
        pipe.fit(X_tr, y_tr)
        pred_log = pipe.predict(X_te)
        r2_log_scores.append(r2_score(y_te, pred_log))
        r2_orig_scores.append(r2_score(y_orig.iloc[te_idx], np.exp(pred_log)))
    return float(np.mean(r2_log_scores)), float(np.mean(r2_orig_scores))

if len(a_main) > 0:
    print("\n=== 交叉验证 R^2（logY / 原始Ypct） ===")
    x_df = a_main[x_cols].copy()
    ylog = a_main['logY'].copy()
    yorig = a_main['Ypct'].copy()
    spl, grps = _get_cv_splitter(a_main, group_col='id', n_splits=5)

    # 1) RidgeCV（带交叉验证选择 alpha）
    rgp = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 30), cv=3))
    ])
    r2l1, r2o1 = _run_cv_r2(rgp, x_df, ylog, yorig, spl, grps)
    print(f"RidgeCV: {r2l1:.3f} / {r2o1:.3f}")

    # 2) ElasticNetCV + 样条/二次项
    pre_ = _build_preprocessor(x_df)
    enp = Pipeline([
        ('pre', pre_),
        ('scaler', StandardScaler()),
        ('enet', ElasticNetCV(l1_ratio=[0.05, 0.2, 0.5, 0.8, 0.95],
                              alphas=np.logspace(-4, 1, 40),
                              cv=3, max_iter=4000, n_jobs=None, random_state=0))
    ])
    r2l2, r2o2 = _run_cv_r2(enp, x_df, ylog, yorig, spl, grps)
    print(f"ElasticNet(+样条/二次): {r2l2:.3f} / {r2o2:.3f}")

    # 3) HistGradientBoosting（非线性基准）
    hgp = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('hgb', HistGradientBoostingRegressor(
            random_state=0,
            learning_rate=0.08,
            max_depth=6,
            max_iter=500,
            min_samples_leaf=20,
            l2_regularization=0.001,
            early_stopping=True
        ))
    ])
    r2l3, r2o3 = _run_cv_r2(hgp, x_df, ylog, yorig, spl, grps)
    print(f"HistGradientBoosting: {r2l3:.3f} / {r2o3:.3f}")

    best_cv = max(r2o1, r2o2, r2o3)
    if best_cv >= 0.15:
        print(f"达到目标")
    else:
        print(f"将对 HGB 做小网格搜索优化")

        # ------- 小网格搜索 HGB -------
        pp_grid = [
            dict(learning_rate=0.12, max_depth=6,  min_samples_leaf=5,  l2_regularization=0.0),
            dict(learning_rate=0.10, max_depth=6,  min_samples_leaf=10, l2_regularization=0.001),
            dict(learning_rate=0.08, max_depth=6,  min_samples_leaf=20, l2_regularization=0.001),
            dict(learning_rate=0.15, max_depth=8,  min_samples_leaf=10, l2_regularization=0.0),
            dict(learning_rate=0.05, max_depth=None, min_samples_leaf=10, l2_regularization=0.01),
            dict(learning_rate=0.12, max_depth=8,  min_samples_leaf=5,  l2_regularization=0.001),
            dict(learning_rate=0.10, max_depth=3,  min_samples_leaf=5,  l2_regularization=0.0),
            dict(learning_rate=0.18, max_depth=6,  min_samples_leaf=20, l2_regularization=0.0),
            dict(learning_rate=0.12, max_depth=None, min_samples_leaf=10, l2_regularization=0.0),
            dict(learning_rate=0.08, max_depth=8,  min_samples_leaf=10, l2_regularization=0.01),
        ]
        bestp, best_o, best_l = None, -np.inf, -np.inf
        for pp in pp_grid:
            hgp2 = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('hgb', HistGradientBoostingRegressor(
                    loss='squared_error',
                    random_state=0,
                    early_stopping=True,
                    max_iter=700,
                    **pp
                ))
            ])
            cv_l, cv_o = _run_cv_r2(hgp2, x_df, ylog, yorig, spl, grps)
            print(f"  HGB{pp}: {cv_l:.3f} / {cv_o:.3f}")
            if cv_o > best_o:
                best_o, best_l, bestp = cv_o, cv_l, pp
        if best_o > best_cv:
            print(f"HGB 网格搜索最佳：{best_l:.3f} / {best_o:.3f}，参数={bestp}")
            if best_o >= 0.15:
                print(f"达到目标：原始刻度 R^2≈{best_o:.3f} ≥ 0.15")
        else:
            print("HGB 网格搜索未优于初始结果；需进一步优化")

# 嵌套模型比较（ANOVA）
m0_nc = smf.ols(f_base, data=a_main).fit()
m1_nc = smf.ols(f_inter, data=a_main).fit()
m2_nc = smf.ols(f_full, data=a_main).fit()
print("\n=== 嵌套模型方差分析（ANOVA）：M1→M2→M3 ===")
adf = anova_lm(m0_nc, m1_nc, m2_nc)
acm = {
    'df_resid': '残差自由度',
    'ssr': '残差平方和',
    'df_diff': '自由度差',
    'ss_diff': '平方和差',
    'F': 'F统计量',
    'Pr(>F)': 'P值'
}
adf = adf.rename(columns={k: v for k, v in acm.items() if k in adf.columns})
_aview = adf.copy().reset_index()
_aview = _aview.rename(columns={'index': '模型'})
_pp(_aview, digits=3)

# 异方差、VIF检验
print("\n=== 异方差性检验（Breusch-Pagan，模型 M3） ===")
res_ = m2_nc.resid
ex_ = m2_nc.model.exog
bp_ = het_breuschpagan(res_ , ex_)
print("LM统计量=%.3f, p=%.4g；F统计量=%.3f, p=%.4g" % (bp_[0], bp_[1], bp_[2], bp_[3]))

print("\n=== VIF（剔除截距项） ===")

_label_map_cli = {
    't': '孕周',
    'bmi': 'BMI',
    'M': '在参考基因组上比对的比例',
    'N': '重复读段比例',
    'AA': '被过滤掉读段数的比例',
    'gc': 'GC 含量',
    'L': '原始读段数',
    'O': '唯一比对的读段数',
    't:bmi': '孕周×BMI',
    'Intercept': '截距',
    'const': '截距'
}
_names = m2_nc.model.exog_names[1:]
_names_cn = [_label_map_cli.get(n, n) for n in _names]
vdf = pd.DataFrame({
    "变量": _names_cn,
    "VIF": [variance_inflation_factor(ex_, i) for i in range(1, ex_.shape[1])]
})
_pp(vdf.sort_values("VIF", ascending=False), digits=3)

# ---------- 混合效应模型 ----------
a_spl = a_main.copy()
smt = dmatrix("bs(t, df=4, degree=3, include_intercept=False)", a_spl, return_type='dataframe')
scol = [f"s{i}" for i in range(1, smt.shape[1]+1)]
smt.columns = scol
a_spl = pd.concat([a_spl.reset_index(drop=True), smt.reset_index(drop=True)], axis=1)

grp_idx = a_spl['id']
mix_f = "logY ~ t + bmi"
md0 = MixedLM.from_formula(mix_f, groups=grp_idx, data=a_spl)
m_mix = md0.fit(method='powell', maxiter=100)

def earliest_wk4(model, bmi_values=(22,28,34), weeks=np.linspace(10,25,301)):
    lst=[]
    for b in bmi_values:
        gdf = pd.DataFrame({
            "t": weeks, "bmi": b,
            "M": a_main['M'].median(), "N": a_main['N'].median(),
            "AA": a_main['AA'].median(), "gc": a_main['gc'].median(),
            "L": a_main['L'].median(), "O": a_main['O'].median()
        })
        yp = np.exp(model.predict(gdf))
        ix = np.argmax(yp>=4.0)
        wk = weeks[ix] if (yp>=4.0).any() else np.nan
        lst.append({"BMI":b, "最早达标孕周(预测, 单位:周)": wk})
    return pd.DataFrame(lst)

tstar = earliest_wk4(m2_nc)


# ---------- 可视化 ----------
try:
    from . import viz as viz
except Exception:
    import viz as viz

viz.visualize_a1(
    a_main,
    m2_nc=m2_nc,
    ridge_final=rgf,
    X_available=x_cols,
    scaler=sc_,
    fig_dir="q1_outputs"
)
