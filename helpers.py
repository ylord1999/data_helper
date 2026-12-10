"""Everything built in notebooks 01-08, collected so a later notebook can start with:  from helpers import *
Each block names the notebook that explains it. Run notebooks from this folder (it holds data.csv)."""
import warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate
from sklearn.metrics import make_scorer
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
pd.options.display.float_format = "{:.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 8})

# ---------------------------------------------------------------- constants
COST = 0.005                         # 0.50% of the traded amount
BURN, SPLIT, END = 150, 900, 1500    # burn-in | design | hold-out
H, ANN = 20, 252                     # slow-forecast horizon, trading days per year
SIGS = [f"F{i}" for i in range(1, 11)]
PICK = ["F1", "F2", "F9"]            # the signals chosen in step 4
THETA = 0.0075                       # trading threshold chosen in step 8

# ---------------------------------------------------------------- 01 load, 02 clean
df = pd.read_csv("data.csv", skiprows=2).set_index("Date")
r, X = df["Returns"], df[SIGS].copy()
design, hold = slice(BURN + 1, SPLIT), slice(SPLIT + 1, END)
RAW = X.copy()                                         # signals before cleaning, for reporting
for c in ["F1", "F6"]:                                 # clip the two fast signals at design mean +- 4 SD
    m, s = X.loc[design, c].mean(), X.loc[design, c].std()
    X[c] = X[c].clip(m - 4 * s, m + 4 * s)

# ---------------------------------------------------------------- 03 targets
y1 = r.shift(-1)                                                    # return of day t+1
y20 = r.rolling(H).sum().shift(-H)                                  # sum of returns t+1 .. t+20
D1, D20 = slice(BURN + 1, SPLIT - 1), slice(BURN + 1, SPLIT - H)    # design rows whose label ends by day 900
H1, H20 = slice(SPLIT + 1, END - 1), slice(SPLIT + 1, END - H)      # hold-out rows that have a label
HALF_A, HALF_B = slice(BURN + 1, 525), slice(526, SPLIT - H)        # two halves of the design days


# ---------------------------------------------------------------- 04 signal screen
def nw(y, x, lags):
    """t-statistics of a regression of y on x, with Newey-West errors (correct for overlapping returns)."""
    return sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags}).tvalues.iloc[1:]


def ic(F, y, days):
    """Correlation of each column of F with the future return y, on the given days."""
    return F.loc[days].corrwith(y.loc[days])


def screen(F):
    """Design days only: IC and t for both horizons, plus the IC in each half as a stability check."""
    return pd.DataFrame({"IC 1d": ic(F, y1, D1), "t 1d": [nw(y1.loc[D1], F.loc[D1, c], 5).iloc[0] for c in F],
                         "1d half A": ic(F, y1, HALF_A), "1d half B": ic(F, y1, HALF_B),
                         "IC 20d": ic(F, y20, D20), "t 20d": [nw(y20.loc[D20], F.loc[D20, c], 2 * H).iloc[0] for c in F],
                         "20d half A": ic(F, y20, HALF_A), "20d half B": ic(F, y20, HALF_B)})


def holdout_ic(F):
    """Hold-out days only. Used once, in step 9."""
    return pd.DataFrame({"IC 1d hold": ic(F, y1, H1), "IC 20d hold": ic(F, y20, H20)})


# ---------------------------------------------------------------- 05 features
def build_features(X, r):
    f = {c: X[c] for c in SIGS}                                   # the 10 raw signals
    for c in ["F1", "F6"]:                                        # fast: yesterday's value, 5-day average
        f[f"{c}_lag1"], f[f"{c}_ma5"] = X[c].shift(1), X[c].rolling(5).mean()
    for c in ["F2", "F3", "F4", "F5", "F7", "F8", "F9", "F10"]:   # slow: changes, and level against the last 20 days
        for k in (1, 5, 20):
            f[f"{c}_d{k}"] = X[c].diff(k)
        f[f"{c}_z20"] = (X[c] - X[c].rolling(20).mean()) / X[c].rolling(20).std().replace(0, np.nan)
    f["ret_1"], f["ret_5"], f["ret_20"], f["vol_20"] = r, r.rolling(5).sum(), r.rolling(20).sum(), r.rolling(20).std()
    return pd.DataFrame(f).fillna(0)


F = build_features(X, r)
ALL = list(F.columns)

# ---------------------------------------------------------------- 06 models
CV = TimeSeriesSplit(n_splits=5, gap=H)                        # blocks in time order, 20-day gap
r2_zero = lambda y, p: 1 - ((y - p) ** 2).sum() / (y ** 2).sum()            # how much better than forecasting zero
corr = lambda y, p: np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else 0.0
SCORES = {"R2": make_scorer(r2_zero), "IC": make_scorer(corr)}


def evaluate(name, cols, model, grid=None, holdout=False):
    """Tune and cross-validate on the design days. The hold-out is scored only when holdout=True (step 9)."""
    out = {"model": name}
    for tag, y, d, h in [("1d", y1, D1, H1), ("20d", y20, D20, H20)]:
        Xd, yd = F.loc[d, cols], y.loc[d] - y.loc[d].mean()             # remove the design mean: no drift forecast
        best = GridSearchCV(model, grid or {}, cv=CV, scoring="neg_mean_squared_error").fit(Xd, yd).best_estimator_
        cvs = cross_validate(best, Xd, yd, cv=CV, scoring=SCORES)
        out[f"R2 {tag} fit"] = r2_zero(yd, best.predict(Xd))
        out[f"R2 {tag} CV"], out[f"IC {tag} CV"] = cvs["test_R2"].mean(), cvs["test_IC"].mean()
        if holdout:
            p = best.predict(F.loc[h, cols])
            out[f"R2 {tag} hold"], out[f"IC {tag} hold"] = r2_zero(y.loc[h], p), corr(y.loc[h], p)
    return out


_ols = LinearRegression()
_lasso = make_pipeline(StandardScaler(), Lasso(max_iter=50000))
_xgb = XGBRegressor(learning_rate=0.03, subsample=0.7, colsample_bytree=0.7, min_child_weight=30, reg_lambda=5, random_state=0, n_jobs=1)
_xgb_grid = {"max_depth": [1, 2, 3], "n_estimators": [50, 100, 200, 400]}
MODELS = [("1  OLS on F1 (baseline)", ["F1"], _ols, None),
          ("2  OLS on F1, F2, F9", PICK, _ols, None),
          ("3  OLS on all 50 features", ALL, _ols, None),
          ("4  Lasso on all 50 features", ALL, _lasso, {"lasso__alpha": list(np.logspace(-5, -1.5, 8))}),
          ("5  XGBoost on F1, F2, F9", PICK, _xgb, _xgb_grid),
          ("6  XGBoost on all 50 features", ALL, _xgb, _xgb_grid)]


# ---------------------------------------------------------------- 07 backtest
def backtest(pos, cost=COST, delay=0):
    held = pos.shift(delay).fillna(0)                      # delay=1: trade one day late
    gross = held * y1.reindex(pos.index)                   # position at close t earns the return of day t+1
    paid = cost * held.diff().abs().fillna(held.abs())     # the first day pays for opening the position
    return pd.DataFrame({"pos": held, "gross": gross, "net": gross - paid}).dropna()


def summary(bt, cost=COST):
    traded = bt["pos"].diff().abs().fillna(bt["pos"].abs())
    total = bt["net"].cumsum()
    return pd.Series({"net return /yr": bt["net"].mean() * ANN,
                      "vol /yr": bt["net"].std() * np.sqrt(ANN),
                      "Sharpe net": bt["net"].mean() / bt["net"].std() * np.sqrt(ANN),
                      "Sharpe gross": bt["gross"].mean() / bt["gross"].std() * np.sqrt(ANN),
                      "max drawdown": (total - total.cummax()).min(),
                      "trades": (traded > 0).sum(),
                      "cost /yr": cost * traded.sum() / len(bt) * ANN,
                      "share short": (bt["pos"] < 0).mean()})


# ---------------------------------------------------------------- 08 strategy
def make_forecast(lo, hi, h=H):
    """Fit on days lo..hi and return (forecast for every day, coefficients in bp). Intercept dropped: no drift assumed."""
    Z = X[PICK] - X.loc[lo:hi, PICK].mean()                              # centre on the training window
    yh = r.rolling(h).sum().shift(-h)                                    # next-h-day return
    m = LinearRegression().fit(Z.loc[lo:hi - h], yh.loc[lo:hi - h])      # one regression on F1, F2, F9
    return Z @ m.coef_, {k: float(v) for k, v in zip(PICK, m.coef_ * 1e4)}

def make_forecast_lasso(lo, hi, h=H, cols=ALL):
    yh = r.rolling(h).sum().shift(-h)                                    # next-h-day return
    Xd, yd = F.loc[lo:hi - h, cols], yh.loc[lo:hi - h]                   # training window only
    model = make_pipeline(StandardScaler(), Lasso(max_iter=50000))
    grid = {"lasso__alpha": list(np.logspace(-5, -1.5, 8))}
    best = GridSearchCV(model, grid, cv=CV, scoring="neg_mean_squared_error").fit(Xd, yd - yd.mean()).best_estimator_
    coef = pd.Series(best[-1].coef_ * 1e4, index=cols)                   # bp per standard deviation of each feature
    return pd.Series(best.predict(F[cols]), index=F.index), coef[coef != 0].to_dict()

A_lasso, coef_lasso = make_forecast_lasso(BURN + 1, SPLIT)

def make_forecast_xgb(lo, hi, h=H, cols=ALL):
    yh = r.rolling(h).sum().shift(-h)                                    # next-h-day return
    Xd, yd = F.loc[lo:hi - h, cols], yh.loc[lo:hi - h]                   # training window only
    model = XGBRegressor(learning_rate=0.03, subsample=0.7, colsample_bytree=0.7, min_child_weight=30, reg_lambda=5, random_state=0, n_jobs=1)
    grid = {"max_depth": [1, 2, 3], "n_estimators": [50, 100, 200, 400]}
    gs = GridSearchCV(model, grid, cv=CV, scoring="neg_mean_squared_error").fit(Xd, yd - yd.mean())
    return pd.Series(gs.best_estimator_.predict(F[cols]), index=F.index), gs.best_params_

A_xgb, params_xgb = make_forecast_xgb(BURN + 1, SPLIT)

def rule(A, theta):
    """Long above +theta, short below -theta, otherwise keep the current position."""
    pos, p = [], 0.0
    for a in A:
        p = 1.0 if a > theta else -1.0 if a < -theta else p
        pos.append(p)
    return pd.Series(pos, index=A.index)


A, coef = make_forecast(BURN + 1, SPLIT)      # the frozen forecast used in steps 9 and 10
