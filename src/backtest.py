"""
Week 5 backtest engine.

Turns target weights (decided on signal dates) into daily holdings, trades and returns,
under one explicit execution assumption, and records everything needed to audit a run.

INPUT CONTRACT
  prices          wide table (trading days x tickers) of ADJUSTED closes (splits and
                  dividends), so price changes are total returns. Missing = no price that day.
  target_weights  wide table (signal dates x tickers): the portfolio a strategy wants,
                  computed ONLY from data up to and including the signal date's close.
                  Weights are fractions of the portfolio's value; 1 - sum(weights) is cash.
  config          execution lag, costs, cash rate and edge-case rules (BacktestConfig).

EXECUTION ASSUMPTION
  A signal formed at the close of day t is traded at the close of day t + exec_lag
  (default 1: the next trading day's close). Trading at the same close that produced the
  signal (exec_lag = 0) uses a price nobody could have traded on after seeing the signal,
  so it is refused unless allow_same_close=True is passed on purpose (used only to
  reconcile with earlier research that made that assumption).

EDGE CASES (policies, all recorded in the diagnostics)
  new entrant      a ticker can only be bought once it has a price on the execution day;
                   whether it has enough history to be in the signal is the strategy's job
  missing price    a held name with no price on a day is carried at its last price (0%
                   return) for up to max_stale_days; on an execution day it cannot be
                   traded, so it is frozen at its current weight and the other targets are
                   scaled to fit
  delisting        a held name with no price for more than max_stale_days, or past its last
                   price ever, is sold into cash at its last price
  untradable target weight aimed at a name with no price on the execution day goes to cash
  cash             1 - sum(weights); earns cash_rate (annual, default 0)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    exec_lag: int = 1                 # trading days from signal close to execution close
    allow_same_close: bool = False    # must be True to permit exec_lag = 0
    cost_bps: float = 0.0             # flat cost per unit traded (Task 3 adds richer models)
    cost_fn: object = None            # optional f(trades, date, context) -> cost as a fraction of NAV;
                                      # context = {"prices", "weights_before", "nav" (NAV before costs)}
    cash_rate: float = 0.0            # annual return on cash
    max_stale_days: int = 5           # missing-price days tolerated before a forced exit
    initial_nav: float = 1.0


@dataclass
class BacktestResult:
    daily: pd.DataFrame               # per day: nav, gross/net return, cost, cash weight, names held
    rebalances: pd.DataFrame          # per rebalance: dates, turnover, cost, names, cash, diagnostics
    trades: pd.DataFrame              # per rebalance and ticker: weight before, target, trade
    holdings: pd.DataFrame            # per rebalance and ticker: weight and value after trading
    events: pd.DataFrame = field(default_factory=pd.DataFrame)   # forced exits and frozen names


def execution_dates(calendar, signal_dates, exec_lag):
    """Map each signal date to its execution date, exec_lag trading days later (NaT if past the data)."""
    cal = pd.DatetimeIndex(calendar)
    out = {}
    for s in pd.DatetimeIndex(signal_dates):
        if s not in cal:
            raise ValueError(f"signal date {s.date()} is not a trading day")
        i = cal.get_loc(s) + exec_lag
        out[s] = cal[i] if i < len(cal) else pd.NaT
    return pd.Series(out, name="exec_date")


def run_backtest(prices, target_weights, config=None):
    """
    Simulate the portfolio day by day.

    Each day: every position moves with its own return (weights drift), cash earns the
    cash rate, and the gross return is recorded. On an execution day, after that day's
    return, the portfolio is traded from its drifted weights to the targets at the close,
    costs are charged, and the trades, holdings and diagnostics are recorded.
    """
    cfg = config or BacktestConfig()
    if cfg.exec_lag < 0:
        raise ValueError("exec_lag cannot be negative")
    if cfg.exec_lag == 0 and not cfg.allow_same_close:
        raise ValueError("exec_lag=0 trades on the same close that formed the signal (look-ahead). "
                         "Pass allow_same_close=True only to reproduce research that assumed it.")

    prices = prices.sort_index()
    cal = prices.index
    tw = target_weights.reindex(columns=prices.columns).fillna(0.0).sort_index()
    ex = execution_dates(cal, tw.index, cfg.exec_lag)
    if (ex.dropna().index >= ex.dropna().values).any() and cfg.exec_lag > 0:
        raise AssertionError("an execution date is not after its signal date")
    exec_map = {d: s for s, d in ex.dropna().items()}

    has_px = prices.notna()
    last_px = prices.ffill()
    miss = (~has_px).astype(int).cumsum()
    stale = miss - miss.where(has_px).ffill().fillna(0)                 # consecutive missing days
    last_valid = prices.apply(lambda s: s.last_valid_index())
    rf_day = (1 + cfg.cash_rate) ** (1 / 252) - 1
    rets = last_px.pct_change(fill_method=None).fillna(0.0)             # stale days -> 0% return

    start = min(exec_map) if exec_map else None
    if start is None:
        raise ValueError("no execution date falls inside the price data")

    w = pd.Series(0.0, index=prices.columns)     # weights at the previous close
    cash = 1.0
    nav = cfg.initial_nav
    daily, rebal, trades, holds, events = [], [], [], [], []

    for d in cal[cal >= start]:
        # 1) the day's return on the positions held overnight
        held = w[w != 0].index
        r = rets.loc[d, held]
        gross = float((w[held] * r).sum() + cash * rf_day)
        w.loc[held] = w[held] * (1 + r) / (1 + gross)
        cash = cash * (1 + rf_day) / (1 + gross)
        nav_before_cost = nav * (1 + gross)

        # 2) forced exits: held names with no price for too long, or past their last price
        for tk in w[w != 0].index:
            gone = d > last_valid[tk]
            too_stale = stale.loc[d, tk] > cfg.max_stale_days
            if gone or too_stale:
                events.append({"date": d, "ticker": tk, "event": "delisted" if gone else "stale price",
                               "weight moved to cash": w[tk]})
                cash += w[tk]
                w[tk] = 0.0

        cost = 0.0
        # 3) rebalance at the close on execution days
        if d in exec_map:
            s = exec_map[d]
            target = tw.loc[s].copy()
            tradable = has_px.loc[d]
            frozen = w[(w != 0) & ~tradable]                       # held, but no price today
            untradable = target[(target != 0) & ~tradable & ~target.index.isin(frozen.index)]
            target[untradable.index] = 0.0
            target[frozen.index] = 0.0
            room = 1.0 - frozen.sum()
            if target.sum() > room and target.sum() > 0:           # make room for frozen names
                target *= room / target.sum()
            target[frozen.index] = frozen
            for tk, x in frozen.items():
                events.append({"date": d, "ticker": tk, "event": "frozen (no price on execution day)",
                               "weight moved to cash": 0.0})

            trade = target - w
            traded = float(trade.abs().sum())
            if cfg.cost_fn is not None:
                cost = float(cfg.cost_fn(trade, d, {"prices": prices, "weights_before": w.copy(), "nav": nav_before_cost}))
            else:
                cost = cfg.cost_bps / 1e4 * traded

            before = w.copy()
            w = target
            cash = 1.0 - float(w.sum())
            names = w[w != 0].index.union(before[before != 0].index)
            trades.append(pd.DataFrame({"signal_date": s, "exec_date": d, "ticker": names,
                                        "weight_before": before[names].values, "target_weight": w[names].values,
                                        "trade": trade[names].values}))
            nav_after = nav_before_cost * (1 - cost)
            hold = w[w != 0]
            holds.append(pd.DataFrame({"exec_date": d, "ticker": hold.index, "weight": hold.values,
                                       "value": hold.values * nav_after}))
            rebal.append({"signal_date": s, "exec_date": d, "names_held": int((w != 0).sum()),
                          "cash_weight": cash, "traded (sum |trade|)": traded,
                          "cost (fraction of NAV)": cost,
                          "untradable target weight": float(untradable.sum()),
                          "frozen weight": float(frozen.sum()), "nav_after": nav_after})

        nav_new = nav_before_cost * (1 - cost)
        daily.append({"date": d, "gross_return": gross, "cost": cost, "net_return": nav_new / nav - 1,
                      "nav": nav_new, "cash_weight": cash, "names_held": int((w != 0).sum())})
        nav = nav_new

    skipped = ex[ex.isna()]
    res = BacktestResult(
        daily=pd.DataFrame(daily).set_index("date"),
        rebalances=pd.DataFrame(rebal),
        trades=pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(),
        holdings=pd.concat(holds, ignore_index=True) if holds else pd.DataFrame(),
        events=pd.DataFrame(events, columns=["date", "ticker", "event", "weight moved to cash"]),
    )
    res.daily.attrs["signals_past_end"] = list(skipped.index)
    return res


# ---------------------------------------------------------------------------
# Strategies used for verification
# ---------------------------------------------------------------------------
def month_end_dates(calendar, start=None, end=None):
    """Last trading day of each month in the calendar."""
    cal = pd.Series(pd.DatetimeIndex(calendar), index=pd.DatetimeIndex(calendar))
    me = cal.groupby([cal.index.year, cal.index.month]).max().values
    me = pd.DatetimeIndex(me)
    if start is not None:
        me = me[me >= pd.Timestamp(start)]
    if end is not None:
        me = me[me <= pd.Timestamp(end)]
    return me


def equal_weight_targets(prices, signal_dates, min_history=252, max_missing=5):
    """
    1/N across every stock that, at the signal date's close,
      - has a price that day (so delisted names drop out), and
      - has at least min_history - max_missing daily returns in its last min_history
        trading days (so new listings join only after about a year of history, and a
        brief data gap does not throw a stock out for a whole year).
    Uses data up to the signal date only.
    """
    rets = prices.pct_change(fill_method=None)
    rows = {}
    for s in signal_dates:
        window = rets.loc[:s].tail(min_history)
        ok = (window.notna().sum() >= min_history - max_missing) & prices.loc[s].notna()
        eligible = ok[ok].index
        rows[s] = pd.Series(1.0 / len(eligible), index=eligible)
    return pd.DataFrame(rows).T.fillna(0.0)


# ---------------------------------------------------------------------------
# Task 2: rebalancing schedules, signal-based targets, turnover
# ---------------------------------------------------------------------------
def rebalance_dates(calendar, freq="M", start=None, end=None):
    """
    Signal dates for a rebalancing schedule:
      "M" = last trading day of every month
      "Q" = last trading day of March, June, September and December
    """
    me = month_end_dates(calendar, start, end)
    if freq == "M":
        return me
    if freq == "Q":
        return me[me.month.isin([3, 6, 9, 12])]
    raise ValueError("freq must be 'M' or 'Q'")


def top_quintile_targets(scores, signal_dates, score_col="score", n_groups=5):
    """
    Equal weight across the top quintile of `score_col` at each signal date.
    scores: one row per (date, ticker) with the score known at that date's close.
    Stocks are sorted by score (ticker breaks exact ties) and cut into n_groups equal
    groups by position, the same way the Week 2 quintiles were formed.
    """
    rows = {}
    for s in signal_dates:
        g = scores[(scores["date"] == s) & scores[score_col].notna()].sort_values([score_col, "ticker"])
        if g.empty:
            continue
        q = pd.qcut(np.arange(len(g)), n_groups, labels=False)
        top = g["ticker"].values[q == n_groups - 1]
        rows[s] = pd.Series(1.0 / len(top), index=top)
    return pd.DataFrame(rows).T.fillna(0.0)


def turnover_table(result):
    """
    Per rebalance, from the engine's trades (weights as fractions of the portfolio):
      buys     = sum of positive trades
      sells    = sum of negative trades (as a positive number)
      two_way  = buys + sells = sum |trade|      (everything bought plus everything sold)
      one_way  = two_way / 2                     (the share of the portfolio replaced)
    The first rebalance builds the portfolio from cash and is flagged `initial`.
    """
    t = result.trades
    g = t.groupby("exec_date")["trade"]
    out = pd.DataFrame({"buys": g.apply(lambda x: x[x > 0].sum()),
                        "sells": g.apply(lambda x: -x[x < 0].sum())})
    out["two_way"] = out["buys"] + out["sells"]
    out["one_way"] = out["two_way"] / 2
    out["initial"] = False
    out.iloc[0, out.columns.get_loc("initial")] = True
    return out


def turnover_summary(result, rebalances_per_year):
    """Average turnover per rebalance and per year, excluding the initial build."""
    t = turnover_table(result)
    t = t[~t["initial"]]
    return {"rebalances": len(t),
            "one-way per rebalance": t["one_way"].mean(), "two-way per rebalance": t["two_way"].mean(),
            "one-way per year": t["one_way"].mean() * rebalances_per_year,
            "two-way per year": t["two_way"].mean() * rebalances_per_year}


def position_changes(result, tol=1e-12):
    """
    Every position change by rebalance date and ticker, classified:
      enter     not held before, held after        exit      held before, not held after
      increase  held before and after, weight up   decrease  held before and after, weight down
    `drift` marks increase/decrease trades: they only undo price drift or reweighting,
    not a change in which stocks are held.
    """
    t = result.trades.copy()
    before, after = t["weight_before"].abs() > tol, t["target_weight"].abs() > tol
    t["action"] = np.select([~before & after, before & ~after, t["trade"] > tol, t["trade"] < -tol],
                            ["enter", "exit", "increase", "decrease"], default="no change")
    t["drift"] = t["action"].isin(["increase", "decrease"])
    return t


# ---------------------------------------------------------------------------
# Task 3: transaction cost models
# ---------------------------------------------------------------------------
def corwin_schultz_spread(high, low, close):
    """
    Corwin and Schultz (2012) bid-ask spread estimate from daily highs and lows, with
    their adjustment for overnight price gaps; negative estimates are set to 0.
    Inputs are wide tables (days x tickers). Returns the proportional spread
    (0.004 = 40 bp) for each two-day window, dated on its first day.
    Known bias: for very liquid stocks it also picks up intraday volatility, so it
    overstates their true quoted spread; treat it as an upper bound for large caps.
    """
    prev = close.shift(1)
    h, l = high.copy(), low.copy()
    gap_up = l > prev                                   # whole day traded above yesterday's close
    h[gap_up], l[gap_up] = high[gap_up] - (low[gap_up] - prev[gap_up]), prev[gap_up]
    gap_dn = h < prev                                   # whole day traded below yesterday's close
    l[gap_dn], h[gap_dn] = l[gap_dn] + (prev[gap_dn] - h[gap_dn]), prev[gap_dn]
    h1, l1 = h.shift(-1), l.shift(-1)
    beta = np.log(h / l) ** 2 + np.log(h1 / l1) ** 2
    gamma = np.log(np.maximum(h, h1) / np.minimum(l, l1)) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    return (2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))).clip(lower=0)


def liquidity_panel(ohlcv, window=21, illiquid_quantile=0.2):
    """
    Liquidity inputs for every day and ticker, from raw daily OHLCV (long table with
    date, ticker, high, low, close, adj_close, volume). Each value uses only data up to
    the PREVIOUS trading day, so it is known before trading:
      half_spread  half of the Corwin-Schultz spread, averaged over `window` days
      adv_usd      average daily dollar volume (close x volume) over `window` days
      sigma        standard deviation of daily returns over `window` days
      illiquid     True for the stocks in the lowest `illiquid_quantile` of adv_usd that day
    """
    wide = {c: ohlcv.pivot(index="date", columns="ticker", values=c) for c in ["high", "low", "close", "adj_close", "volume"]}
    spread = corwin_schultz_spread(wide["high"], wide["low"], wide["close"])
    half = (spread.rolling(window, min_periods=window // 2).mean() / 2).shift(1)
    adv = (wide["close"] * wide["volume"]).rolling(window, min_periods=window // 2).mean().shift(1)
    sigma = wide["adj_close"].pct_change(fill_method=None).rolling(window, min_periods=window // 2).std().shift(1)
    cutoff = adv.quantile(illiquid_quantile, axis=1)
    illiquid = adv.lt(cutoff, axis=0)
    return {"half_spread": half, "adv_usd": adv, "sigma": sigma, "illiquid": illiquid}


def make_cost_model(liq, components, fixed_bps=10.0, aum=100e6, impact_k=1.0, illiquid_bps=10.0):
    """
    Build a cost function for run_backtest from any combination of components:
      "fixed"     fixed_bps per unit traded, every stock
      "spread"    each stock's estimated half bid-ask spread (Corwin-Schultz)
      "impact"    square-root market impact: impact_k x daily volatility x sqrt(trade $ / ADV $),
                  the standard rule that cost grows with the square root of the share of daily
                  volume traded; trade $ = |trade weight| x NAV x aum
      "slippage"  extra illiquid_bps on stocks in the bottom 20% of dollar volume that day
    Cost per stock = |trade| x (sum of the per-unit components); total = sum over stocks,
    as a fraction of NAV. All inputs come from `liq` (known before the trade).
    """
    comps = set(components)
    unknown = comps - {"fixed", "spread", "impact", "slippage"}
    if unknown:
        raise ValueError(f"unknown cost components {unknown}")

    def cost_fn(trade, date, ctx):
        tr = trade[trade != 0].abs()
        if tr.empty:
            return 0.0
        names = tr.index
        per_unit = pd.Series(0.0, index=names)
        if "fixed" in comps:
            per_unit += fixed_bps / 1e4
        if "spread" in comps:
            per_unit += liq["half_spread"].loc[date, names].fillna(liq["half_spread"].loc[date].median())
        if "impact" in comps:
            dollars = tr * ctx["nav"] * aum
            adv = liq["adv_usd"].loc[date, names]
            per_unit += impact_k * liq["sigma"].loc[date, names] * np.sqrt(dollars / adv)
        if "slippage" in comps:
            per_unit += liq["illiquid"].loc[date, names].astype(float) * illiquid_bps / 1e4
        return float((tr * per_unit.fillna(0.0)).sum())

    cost_fn.components = sorted(comps)
    return cost_fn


def gross_net_summary(result, rebalances_per_year=None):
    """
    Gross vs net for one run, from its daily record: CAGR and Sharpe before and after
    costs, the yearly cost drag (bp), and the average cost per unit traded (bp).
    """
    d = result.daily
    years = len(d) / 252
    g_nav = (1 + d["gross_return"]).cumprod()
    out = {
        "gross CAGR %": (g_nav.iloc[-1] ** (1 / years) - 1) * 100,
        "net CAGR %": (d["nav"].iloc[-1] ** (1 / years) - 1) * 100,
        "gross Sharpe": d["gross_return"].mean() / d["gross_return"].std() * np.sqrt(252),
        "net Sharpe": d["net_return"].mean() / d["net_return"].std() * np.sqrt(252),
        "cost drag (bp/yr)": d["cost"].sum() / years * 1e4,
    }
    traded = result.rebalances["traded (sum |trade|)"].iloc[1:].sum()
    out["avg cost per unit traded (bp)"] = result.rebalances["cost (fraction of NAV)"].iloc[1:].sum() / traded * 1e4 if traded else np.nan
    out["CAGR lost to costs (pp)"] = out["gross CAGR %"] - out["net CAGR %"]
    return out


# ---------------------------------------------------------------------------
# Task 4: liquidity filters and capacity
# ---------------------------------------------------------------------------
def liquidity_filter(scores, adv_usd, min_adv):
    """
    Drop stocks that are hard to trade from a score table (date, ticker, score):
    a stock is kept at a signal date only if its average daily dollar volume, measured
    up to the day before, is at least min_adv. Returns (kept scores, dropped rows).
    """
    a = adv_usd.stack().rename("adv_usd").reset_index().rename(columns={"level_1": "ticker"})
    a.columns = ["date", "ticker", "adv_usd"]
    s = scores.merge(a, on=["date", "ticker"], how="left")
    ok = s["adv_usd"] >= min_adv
    return s[ok].drop(columns="adv_usd"), s[~ok]


def participation_capacity(result, adv_usd, participation=0.10, days=1):
    """
    Largest portfolio size (in $) at which every trade of a rebalance stays within
    `participation` x average daily dollar volume, spread over `days` trading days:
        capacity at a rebalance = min over traded stocks of participation x ADV x days / |trade weight|
    Also the size at which every HOLDING could be sold within the same limit:
        exit capacity = min over held stocks of participation x ADV x days / weight
    The initial build is left out (it can be phased in). Returns one row per rebalance,
    with the stock that binds.
    """
    rows = []
    t = result.trades[result.trades["exec_date"] > result.trades["exec_date"].min()]
    for d, g in t.groupby("exec_date"):
        g = g[g["trade"].abs() > 1e-9]
        if g.empty:
            continue
        adv = adv_usd.loc[d, g["ticker"]].values
        cap = participation * adv * days / g["trade"].abs().values
        h = g[g["target_weight"] > 0]
        hadv = adv_usd.loc[d, h["ticker"]].values
        exit_cap = participation * hadv * days / h["target_weight"].values
        rows.append({"exec_date": d, "trade capacity $": cap.min(), "binding trade": g["ticker"].values[cap.argmin()],
                     "exit capacity $": exit_cap.min(), "binding holding": h["ticker"].values[exit_cap.argmin()]})
    return pd.DataFrame(rows).set_index("exec_date")
