"""
genetic.py — Multi-Objective GP-Based Alpha Signal Generator
=============================================================
Implements Directional-Change (DC) + Genetic Programming (GP) for
**directional alpha signal generation** (Long / Short predictions).

Evolution uses NSGA-II to simultaneously optimise any combination of:
  • HitRate          — IC = 2×(HitRate − 0.5), higher is better
  • Return           — annualised return %, higher is better
  • MDD              — max drawdown %, lower is better (stored as negative)
  • Profit_after_fee — cumulative PnL after trading fees, higher is better

Labels are derived from future price direction over a user-defined horizon:
  • int  N : sign(Close[t+N] − Close[t])
  • 'OS'   : direction of the next Overshoot (DC event) from bar t

Main entry point
----------------
    from genetic import dc_gp_alpha

    # Maximise Profit_after_fee only
    pareto = dc_gp_alpha(data, params={
        'theta'               : 0.01,
        'horizon'             : 1,
        'pop_size'            : 50,
        'n_gen'               : 30,
        'train_frac'          : 0.7,
        'obj_hit_rate'        : False,
        'obj_return'          : False,
        'obj_mdd'             : False,
        'obj_profit_after_fee': True,
        'fee'                 : 0.4,   # one-way fee per contract (matches F4.py)
    })
    # pareto is a DataFrame with columns:
    #   hit_rate, return_pct, mdd_pct, profit_after_fee, tree_repr, alpha (list of ±1)
"""

from __future__ import annotations

import copy
import random
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import time

warnings.filterwarnings("ignore")


# ============================================================
# 1.  DIRECTIONAL CHANGE EVENT DETECTION
# ============================================================

DC_UP   =  1   # Upturn DC event bar
DC_DOWN = -1   # Downturn DC event bar
OS_UP   =  2   # Upward overshoot phase
OS_DOWN = -2   # Downward overshoot phase


def compute_dc_events(
    prices: np.ndarray,
    theta: float = 0.01,
) -> np.ndarray:
    """
    Detect DC/OS events for a price series.

    Returns an int8 array aligned with prices:
        DC_UP ( 1)  — upward DC event bar
        DC_DOWN(-1) — downward DC event bar
        OS_UP ( 2)  — upward overshoot phase
        OS_DOWN(-2) — downward overshoot phase
    """
    n = len(prices)
    events = np.zeros(n, dtype=np.int8)

    trend = 0
    extreme_price = prices[0]
    dc_confirm_idx = 0
    extreme_idx = 0

    for i in range(1, n):
        p = prices[i]

        if trend == 0:
            change_up   = (p - prices[0]) / prices[0]
            change_down = (prices[0] - p) / prices[0]
            if change_up >= theta:
                events[0:i + 1] = DC_UP
                trend = 1;  extreme_price = p;  extreme_idx = i;  dc_confirm_idx = i
            elif change_down >= theta:
                events[0:i + 1] = DC_DOWN
                trend = -1; extreme_price = p;  extreme_idx = i;  dc_confirm_idx = i

        elif trend == 1:
            if p > extreme_price:
                extreme_price = p; extreme_idx = i
            if (extreme_price - p) / extreme_price >= theta:
                events[dc_confirm_idx + 1: extreme_idx + 1] = OS_UP
                events[extreme_idx + 1: i + 1] = DC_DOWN
                trend = -1; dc_confirm_idx = i; extreme_price = p; extreme_idx = i
            else:
                events[i] = OS_UP

        elif trend == -1:
            if p < extreme_price:
                extreme_price = p; extreme_idx = i
            if (p - extreme_price) / extreme_price >= theta:
                events[dc_confirm_idx + 1: extreme_idx + 1] = OS_DOWN
                events[extreme_idx + 1: i + 1] = DC_UP
                trend = 1;  dc_confirm_idx = i; extreme_price = p; extreme_idx = i
            else:
                events[i] = OS_DOWN

    return events


# ============================================================
# 2.  DC INDICATORS  (28 indicators from Long et al. 2026)
# ============================================================

def compute_dc_indicators(
    data: pd.DataFrame,
    theta: float = 0.01,
) -> pd.DataFrame:
    """
    Compute all 28 DC indicators normalised to [0, 1].

    TMV, OSV, RDC, TDC;  AvgOSV/RDC/TDC (3/5/10);
    NDC (10/20/30/40/50);  CDC (10/20/30/40/50);  AT (10/20/30/40/50).
    """
    prices = data["Close"].values.astype(float)
    n = len(prices)

    trend_records: List[dict] = []
    trend = 0;  extreme_price = prices[0];  extreme_idx = 0
    dc_confirm_idx = 0;  dc_start_idx = 0;  trend_start_price = prices[0]

    for i in range(1, n):
        p = prices[i]
        if trend == 0:
            if (p - prices[0]) / prices[0] >= theta:
                trend = 1;  extreme_price = p;  extreme_idx = i
                dc_confirm_idx = i;  dc_start_idx = 0;  trend_start_price = prices[0]
            elif (prices[0] - p) / prices[0] >= theta:
                trend = -1; extreme_price = p;  extreme_idx = i
                dc_confirm_idx = i;  dc_start_idx = 0;  trend_start_price = prices[0]
        elif trend == 1:
            if p > extreme_price:
                extreme_price = p; extreme_idx = i
            if (extreme_price - p) / extreme_price >= theta:
                trend_records.append({"start_idx": dc_start_idx, "dc_end_idx": extreme_idx,
                                       "end_idx": i, "direction": 1,
                                       "start_price": trend_start_price, "dc_price": extreme_price})
                trend = -1; dc_confirm_idx = i; dc_start_idx = extreme_idx
                trend_start_price = extreme_price; extreme_price = p; extreme_idx = i
        elif trend == -1:
            if p < extreme_price:
                extreme_price = p; extreme_idx = i
            if (p - extreme_price) / extreme_price >= theta:
                trend_records.append({"start_idx": dc_start_idx, "dc_end_idx": extreme_idx,
                                       "end_idx": i, "direction": -1,
                                       "start_price": trend_start_price, "dc_price": extreme_price})
                trend = 1;  dc_confirm_idx = i; dc_start_idx = extreme_idx
                trend_start_price = extreme_price; extreme_price = p; extreme_idx = i

    # tmv_arr = np.full(n, np.nan);  osv_arr = np.full(n, np.nan)
    # rdc_arr = np.full(n, np.nan);  tdc_arr = np.full(n, np.nan)
    # dc_dir_arr = np.zeros(n, dtype=float)
    # bar_dir = np.zeros(n, dtype=float)

    # for rec in trend_records:
    #     si = rec["start_idx"];  dcei = rec["dc_end_idx"];  ei = rec["end_idx"]
    #     d = rec["direction"];   sp = rec["start_price"];   dcp = rec["dc_price"]
    #     tmv = (dcp - sp) / sp / theta * d
    #     tdc = ei - si
    #     rdc = tmv * theta / max(tdc, 1)
    #     for idx in range(si, ei + 1):
    #         tmv_arr[idx] = tmv;  tdc_arr[idx] = tdc;  rdc_arr[idx] = rdc
    #         curr_p = prices[idx]
    #         osv_arr[idx] = (curr_p - dcp) / dcp / theta if d == 1 else (dcp - curr_p) / dcp / theta
    #         bar_dir[idx] = d
    #     dc_dir_arr[ei] = d * (-1)

    # for period in (3, 5, 10):
    #     df[f"AvgOSV_{period}"] = df["OSV"].rolling(period, min_periods=1).mean()
    #     df[f"AvgRDC_{period}"] = df["RDC"].rolling(period, min_periods=1).mean()
    #     df[f"AvgTDC_{period}"] = df["TDC"].rolling(period, min_periods=1).mean()

    # dc_mask = pd.Series((dc_dir_arr != 0).astype(float), index=data.index)
    # abs_tmv  = pd.Series(np.abs(tmv_arr), index=data.index)
    # bar_dir_s = pd.Series(bar_dir, index=data.index)
    # for period in (10, 20, 30, 40, 50):
    #     df[f"NDC_{period}"] = dc_mask.rolling(period, min_periods=1).sum()
    #     df[f"CDC_{period}"] = abs_tmv.rolling(period, min_periods=1).sum()
    #     df[f"AT_{period}"]  = bar_dir_s.rolling(period, min_periods=1).sum() / period

    # df = df.ffill().fillna(0.0)
    # return _minmax_normalise(df)
    tmv_event = np.full(n, np.nan)
    tdc_event = np.full(n, np.nan)
    rdc_event = np.full(n, np.nan)
    dc_marker = np.zeros(n)      # Đánh dấu nến nào có sự kiện DC kết thúc
    
    # 2. Khởi tạo mảng cho các giá trị trạng thái (cập nhật liên tục)
    osv_arr = np.zeros(n)
    bar_dir_arr = np.zeros(n)
    
    # Tạo từ điển để tra cứu nhanh thông tin record theo dc_end_idx và end_idx
    # Lưu ý: OSV bắt đầu từ dc_end_idx, còn TMV/TDC chốt sổ tại end_idx
    # dc_confirms = {rec["dc_end_idx"]: (rec["dc_price"], rec["direction"]) for rec in trend_records}
    dc_confirms = {
        rec["end_idx"]: (rec["dc_price"], rec["direction"])
        for rec in trend_records
    }
    trend_ends = {rec["end_idx"]: rec for rec in trend_records}

    current_dcp = np.nan
    current_dir = 0

    # 3. Vòng lặp mô phỏng thời gian thực (Single Pass)
    for i in range(n):
        # Kiểm tra nếu tại nến i, một ngưỡng DC mới được xác nhận (bắt đầu tính OSV)
        if i in dc_confirms:
            current_dcp, current_dir = dc_confirms[i]
        
        # Cập nhật OSV dựa trên giá hiện tại và DCP đã xác nhận gần nhất
        if not np.isnan(current_dcp):
            osv_arr[i] = (prices[i] - current_dcp) / current_dcp / theta * current_dir
            bar_dir_arr[i] = current_dir
        
        # Kiểm tra nếu tại nến i, một xu hướng kết thúc (chốt TMV, TDC, RDC)
        if i in trend_ends:
            rec = trend_ends[i]
            tmv_val = (rec["dc_price"] - rec["start_price"]) / rec["start_price"] / theta * rec["direction"]
            tdc_val = i - rec["start_idx"]
            
            tmv_event[i] = tmv_val
            tdc_event[i] = tdc_val
            rdc_event[i] = tmv_val * theta / max(tdc_val, 1)
            dc_marker[i] = 1.0

    # 4. Tạo DataFrame và xử lý dữ liệu
    df = pd.DataFrame(index=data.index)
    
    # Các giá trị TMV, TDC, RDC được ffill từ thời điểm kết thúc xu hướng cũ
    df["TMV"] = pd.Series(tmv_event, index=data.index).ffill().fillna(0.0)
    df["TDC"] = pd.Series(tdc_event, index=data.index).ffill().fillna(0.0)
    df["RDC"] = pd.Series(rdc_event, index=data.index).ffill().fillna(0.0)
    df["OSV"] = osv_arr
    df["BarDir"] = bar_dir_arr

    # 5. Tính toán Rolling an toàn (Dùng mảng event để tránh leak)
    # NDC: Số lượng sự kiện kết thúc trong Period
    # CDC: Tổng TMV tuyệt đối của các sự kiện kết thúc trong Period
    abs_tmv_series = pd.Series(np.abs(tmv_event), index=data.index).fillna(0.0)
    dc_marker_series = pd.Series(dc_marker, index=data.index)

    for period in (3, 5, 10):
        df[f"AvgOSV_{period}"] = df["OSV"].rolling(period, min_periods=1).mean()
        df[f"AvgRDC_{period}"] = df["RDC"].rolling(period, min_periods=1).mean()
        df[f"AvgTDC_{period}"] = df["TDC"].rolling(period, min_periods=1).mean()

    for period in (10, 20, 30, 40, 50):
        df[f"NDC_{period}"] = dc_marker_series.rolling(period, min_periods=1).sum()
        df[f"CDC_{period}"] = abs_tmv_series.rolling(period, min_periods=1).sum()
        # AT: Hướng trung bình của các nến trong quá khứ
        df[f"AT_{period}"]  = df["BarDir"].rolling(period, min_periods=1).mean()

    # Xử lý làm sạch lần cuối
    df = df.fillna(0.0)
    
    # Trả về kết quả đã chuẩn hóa (giả định hàm _minmax_normalise đã có sẵn)
    return _minmax_normalise(df)


def _minmax_normalise(df: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    # out = df.copy()
    # for col in out.columns:
    #     mn, mx = out[col].min(), out[col].max()
    #     rng = mx - mn
    #     out[col] = (out[col] - mn) / rng if rng > 1e-12 else 0.0
    # return out
    # Lấy Min và Max trong quá khứ (Rolling)
    roll_min = df.rolling(window=window, min_periods=1).min()
    roll_max = df.rolling(window=window, min_periods=1).max()
    
    # Tránh chia cho 0 nếu max == min
    denom = roll_max - roll_min
    denom[denom == 0] = 1.0
    
    return (df - roll_min) / denom

# ============================================================
# 3.  TECHNICAL ANALYSIS INDICATORS  (28 indicators)
# ============================================================

def compute_ta_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 28 physical-time TA indicators normalised to [0, 1].
    RSI-7/14/21, SMA-5/10/20/50, EMA-5/10/20, MACD, BB%B, Stoch%K/%D,
    ATR-7/14, ADX-14, MFI-14, OBV, Williams%R-14, CCI-20,
    ROC-5/10, MOM-5/10, Chaikin.
    """
    df     = pd.DataFrame(index=data.index)
    close  = data["Close"].astype(float)
    high   = data["High"].astype(float)
    low    = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    for w in (7, 14, 21):
        df[f"RSI_{w}"] = _rsi(close, w)
    for w in (5, 10, 20, 50):
        df[f"SMA_{w}"] = close.rolling(w, min_periods=1).mean()
    for w in (5, 10, 20):
        df[f"EMA_{w}"] = close.ewm(span=w, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    df["MACD"]      = macd
    df["MACD_sig"]  = macd.ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = macd - df["MACD_sig"]

    sma20 = close.rolling(20, min_periods=1).mean()
    std20 = close.rolling(20, min_periods=1).std(ddof=0).replace(0, np.nan)
    df["BB_pctB"] = (close - (sma20 - 2*std20)) / ((4*std20).replace(0, np.nan))

    low14  = low.rolling(14, min_periods=1).min()
    high14 = high.rolling(14, min_periods=1).max()
    stoch_k = 100*(close - low14) / ((high14 - low14).replace(0, np.nan))
    df["STOCH_K"] = stoch_k
    df["STOCH_D"] = stoch_k.rolling(3, min_periods=1).mean()

    prev = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    df["ATR_7"]  = tr.ewm(alpha=1/7,  adjust=False).mean()
    df["ATR_14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    df["ADX_14"] = _adx_series(high, low, close, 14)

    typical = (high + low + close) / 3
    raw_mf  = typical * volume
    sign    = np.sign(typical.diff().fillna(0))
    pos_mf  = raw_mf.where(sign > 0, 0.0).rolling(14, min_periods=1).sum()
    neg_mf  = raw_mf.where(sign < 0, 0.0).rolling(14, min_periods=1).sum().abs().replace(0, np.nan)
    df["MFI_14"] = 100 - 100 / (1 + pos_mf / neg_mf)

    price_change = close.diff()
    obv_dir = np.where(price_change > 0, 1, np.where(price_change < 0, -1, 0))
    df["OBV"] = pd.Series((obv_dir * volume).cumsum(), index=data.index)

    df["WilliamsR_14"] = -100 * (high14 - close) / ((high14 - low14).replace(0, np.nan))

    sma_tp = typical.rolling(20, min_periods=1).mean()
    mad    = typical.rolling(20, min_periods=1).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    df["CCI_20"] = (typical - sma_tp) / (0.015 * mad.replace(0, np.nan))

    for w in (5, 10):
        df[f"ROC_{w}"] = close.pct_change(w) * 100
    for w in (5, 10):
        df[f"MOM_{w}"] = close.diff(w)

    clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    adl = (clv * volume).cumsum()
    df["Chaikin"] = adl.ewm(span=3, adjust=False).mean() - adl.ewm(span=10, adjust=False).mean()

    df = df.ffill().fillna(0.0)
    df = df.clip(lower=df.quantile(0.01), upper=df.quantile(0.99), axis=1)
    return _minmax_normalise(df)


def _rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain  = delta.where(delta > 0, 0.0).ewm(alpha=1/period, adjust=False).mean()
    loss  = (-delta).where(delta < 0, 0.0).ewm(alpha=1/period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _adx_series(high, low, close, period=14) -> pd.Series:
    up = high.diff();  down = -low.diff()
    plus_dm  = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr      = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di  = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/period, adjust=False).mean()


# ============================================================
# 4.  GP TREE  (outputs +1 Long / -1 Short at every bar)
# ============================================================

class GPNode:
    def evaluate(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    def depth(self) -> int:
        raise NotImplementedError
    def clone(self) -> "GPNode":
        return copy.deepcopy(self)
    def __repr__(self) -> str:
        return "GPNode"


class TerminalNode(GPNode):
    """Leaf: returns one indicator column, or an ERC (Ephemeral Random Constant)."""
    def __init__(self, indicator_idx: Optional[int], erc_value: float = 0.5):
        self.indicator_idx = indicator_idx
        self.erc_value = erc_value

    def evaluate(self, features: np.ndarray) -> np.ndarray:
        if self.indicator_idx is not None:
            return features[:, self.indicator_idx]
        return np.full(features.shape[0], self.erc_value)

    def depth(self) -> int:
        return 1

    def __repr__(self) -> str:
        return f"X[{self.indicator_idx}]" if self.indicator_idx is not None else f"ERC({self.erc_value:.3f})"


class CompareNode(GPNode):
    """Comparison: left > right  or  left < right → boolean (0/1) array."""
    def __init__(self, op: str, left: GPNode, right: GPNode):
        assert op in (">", "<")
        self.op = op;  self.left = left;  self.right = right

    def evaluate(self, features: np.ndarray) -> np.ndarray:
        lv = self.left.evaluate(features)
        rv = self.right.evaluate(features)
        return (lv > rv).astype(float) if self.op == ">" else (lv < rv).astype(float)

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def __repr__(self) -> str:
        return f"({self.left} {self.op} {self.right})"


class LogicNode(GPNode):
    """Logic: left AND right  or  left OR right → boolean (0/1) array."""
    def __init__(self, op: str, left: GPNode, right: GPNode):
        assert op in ("AND", "OR")
        self.op = op;  self.left = left;  self.right = right

    def evaluate(self, features: np.ndarray) -> np.ndarray:
        lv = self.left.evaluate(features).astype(bool)
        rv = self.right.evaluate(features).astype(bool)
        return (lv & rv).astype(float) if self.op == "AND" else (lv | rv).astype(float)

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def __repr__(self) -> str:
        return f"({self.left} {self.op} {self.right})"


class GPTree:
    """
    IF condition THEN Long (+1) ELSE Short (-1).

    predict() returns a numpy array of +1 / -1 for every bar.
    """
    def __init__(self, condition: GPNode):
        self.condition = condition

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return ±1 signal: +1 = Long, -1 = Short."""
        cond = self.condition.evaluate(features) > 0.5
        return np.where(cond, 1, -1).astype(int)

    def depth(self) -> int:
        return self.condition.depth()

    def clone(self) -> "GPTree":
        return GPTree(copy.deepcopy(self.condition))

    def __repr__(self) -> str:
        return f"IF {self.condition} THEN Long(+1) ELSE Short(-1)"


# ============================================================
# 5.  TREE GENERATION & MUTATION
# ============================================================

def _random_terminal(n_indicators: int) -> TerminalNode:
    if random.random() < 0.2:
        return TerminalNode(None, erc_value=random.random())
    return TerminalNode(random.randint(0, n_indicators - 1))


def _random_bool_node(n_indicators: int, max_depth: int, current_depth: int) -> GPNode:
    force_leaf = (current_depth >= max_depth - 1)
    if force_leaf or random.random() < 0.3:
        op = random.choice([">", "<"])
        return CompareNode(op, _random_terminal(n_indicators), _random_terminal(n_indicators))
    op = random.choice(["AND", "OR"])
    return LogicNode(op,
                     _random_bool_node(n_indicators, max_depth, current_depth + 1),
                     _random_bool_node(n_indicators, max_depth, current_depth + 1))


def init_population(pop_size: int, n_indicators: int, max_depth: int) -> List[GPTree]:
    return [GPTree(_random_bool_node(n_indicators, max_depth, 0)) for _ in range(pop_size)]


def _all_nodes(node: GPNode) -> List[GPNode]:
    result = [node]
    if isinstance(node, (CompareNode, LogicNode)):
        result += _all_nodes(node.left) + _all_nodes(node.right)
    return result


def _replace_node_at(root: GPNode, target: GPNode, replacement: GPNode) -> GPNode:
    if root is target:
        return copy.deepcopy(replacement)
    root = copy.deepcopy(root)
    if isinstance(root, (CompareNode, LogicNode)):
        root.left  = _replace_node_at(root.left,  target, replacement)
        root.right = _replace_node_at(root.right, target, replacement)
    return root


def _replace_random_subtree(root: GPNode, new_subtree: GPNode) -> GPNode:
    nodes = _all_nodes(root)
    if len(nodes) <= 1:
        return copy.deepcopy(new_subtree)
    target = nodes[random.randint(1, len(nodes) - 1)]
    return _replace_node_at(root, target, new_subtree)


def _crossover(p1: GPTree, p2: GPTree, n_indicators: int, max_depth: int) -> Tuple[GPTree, GPTree]:
    c1, c2 = p1.clone(), p2.clone()
    nodes1, nodes2 = _all_nodes(c1.condition), _all_nodes(c2.condition)
    if len(nodes1) > 1 and len(nodes2) > 1:
        sub1 = copy.deepcopy(random.choice(nodes1[1:]))
        sub2 = copy.deepcopy(random.choice(nodes2[1:]))
        c1.condition = _replace_random_subtree(c1.condition, sub2)
        c2.condition = _replace_random_subtree(c2.condition, sub1)
    for c in (c1, c2):
        if c.depth() > max_depth:
            c.condition = _random_bool_node(n_indicators, max_depth, 0)
    return c1, c2


def _point_mutate_node(node: GPNode, n_indicators: int) -> GPNode:
    """Mutate a single node in-place (terminal tweak or operator flip)."""
    node = copy.deepcopy(node)
    if isinstance(node, TerminalNode):
        if node.indicator_idx is not None:
            # 50% chance: change indicator; 50%: flip to ERC or change ERC
            if random.random() < 0.5:
                node.indicator_idx = random.randint(0, n_indicators - 1)
            else:
                node.indicator_idx = None
                node.erc_value = random.random()
        else:
            # ERC: perturb value or switch back to an indicator
            if random.random() < 0.5:
                node.erc_value = min(1.0, max(0.0, node.erc_value + random.gauss(0, 0.1)))
            else:
                node.indicator_idx = random.randint(0, n_indicators - 1)
    elif isinstance(node, CompareNode):
        node.op = random.choice([">", "<"])
    elif isinstance(node, LogicNode):
        node.op = random.choice(["AND", "OR"])
    return node


def _point_mutate(root: GPNode, n_indicators: int, mutation_rate: float = 0.15) -> GPNode:
    """Walk every node; mutate each independently with `mutation_rate`."""
    root = copy.deepcopy(root)
    nodes = _all_nodes(root)
    for node in nodes:
        if random.random() < mutation_rate:
            mutated = _point_mutate_node(node, n_indicators)
            root = _replace_node_at(root, node, mutated)
    return root


def _hoist_mutate(root: GPNode) -> GPNode:
    """Hoist mutation: replace a subtree with one of its own children."""
    root = copy.deepcopy(root)
    nodes = _all_nodes(root)
    # Find interior nodes
    interior = [n for n in nodes if isinstance(n, (CompareNode, LogicNode))]
    if not interior:
        return root
    target = random.choice(interior)
    # Pick a child of target as replacement
    replacement = random.choice([target.left, target.right])
    return _replace_node_at(root, target, replacement)


def _mutate(
    tree: GPTree,
    n_indicators: int,
    max_depth: int,
    mutation_type: Optional[str] = None,
) -> GPTree:
    """
    Apply one of three mutation operators chosen at random:
      - 'subtree' (40%): replace a random subtree with a new random one
      - 'point'   (40%): perturb individual nodes in-place
      - 'hoist'   (20%): replace an interior node with one of its children
    """
    child = tree.clone()
    if mutation_type is None:
        r = random.random()
        if r < 0.40:
            mutation_type = "subtree"
        elif r < 0.80:
            mutation_type = "point"
        else:
            mutation_type = "hoist"

    if mutation_type == "subtree":
        depth = random.randint(1, max(1, max_depth - 1))
        new_sub = _random_bool_node(n_indicators, depth, 0)
        child.condition = _replace_random_subtree(child.condition, new_sub)
    elif mutation_type == "point":
        child.condition = _point_mutate(child.condition, n_indicators)
    elif mutation_type == "hoist":
        child.condition = _hoist_mutate(child.condition)

    if child.depth() > max_depth:
        child.condition = _random_bool_node(n_indicators, max_depth, 0)
    return child


# ============================================================
# 6.  LABEL COMPUTATION
# ============================================================

def compute_labels(
    data: pd.DataFrame,
    horizon,
    theta: float = 0.01,
) -> pd.Series:
    """
    Compute directional labels at each bar.

    Parameters
    ----------
    horizon : int or 'OS'
        int N  → label[t] = sign(Close[t+N] − Close[t]):  +1 (Long), -1 (Short)
        'OS'   → label[t] = direction of the next DC-confirmed event from bar t:
                 DC_UP-coming event → +1,  DC_DOWN-coming event → -1

    Returns
    -------
    pd.Series of int8 (+1, -1), NaN where label is unknown (end of series).
    """
    prices = data["Close"].values.astype(float)
    n = len(prices)
    labels = np.full(n, np.nan)

    if isinstance(horizon, int):
        # N-bar ahead return
        for t in range(n - horizon):
            diff = prices[t + horizon] - prices[t]
            labels[t] = 1 if diff > 0 else (-1 if diff < 0 else np.nan)

    elif str(horizon).upper() == "OS":
        # Direction of the next DC event from bar t
        events = compute_dc_events(prices, theta=theta)
        # For each bar, find the first upcoming DC event
        next_dc_dir = np.full(n, np.nan)
        future_dc_dir = np.nan
        for t in range(n - 1, -1, -1):
            e = int(events[t])
            if e == DC_UP:
                future_dc_dir = 1.0
            elif e == DC_DOWN:
                future_dc_dir = -1.0
            next_dc_dir[t] = future_dc_dir
        labels = next_dc_dir
    else:
        raise ValueError(f"horizon must be an int or 'OS', got {horizon!r}")

    return pd.Series(labels, index=data.index)


# ============================================================
# 7.  OBJECTIVE METRICS  (HitRate / Return / MDD)
# ============================================================

def fitness_function(
    tree:     GPTree,
    features: np.ndarray,
    labels:   np.ndarray,
) -> float:
    """
    Single-objective IC: IC = 2×(HitRate − 0.5).
    Kept for backward-compat and single-objective fallback.
    """
    signals = tree.predict(features)
    total   = len(labels)
    if total == 0:
        return -1.0
    return 2.0 * ((signals == labels).sum() / total - 0.5)


def _metric_hitrate(
    tree:     GPTree,
    features: np.ndarray,
    labels:   np.ndarray,
) -> float:
    """IC = 2×(HitRate − 0.5), in [−1, 1].  Higher is better."""
    return fitness_function(tree, features, labels)


def _simulate_pnl(
    signals: np.ndarray,
    prices:  np.ndarray,
) -> np.ndarray:
    """
    Vectorised P&L simulation matching F4.portfolio_pnl_future logic.

    Position = signal (Long +1, Short -1).
    Returns cumulative P&L array (same length as prices).
    """
    n = len(prices)
    if n == 0:
        return np.array([])

    pos_long  = np.maximum(signals, 0).astype(float)   # 1 when long, else 0
    pos_short = np.maximum(-signals, 0).astype(float)  # 1 when short, else 0

    # Cash flows from position changes
    cash_long  = np.concatenate([[pos_long[0] * prices[0]],
                                  np.diff(pos_long) * prices[1:]])
    cash_short = np.concatenate([[pos_short[0] * prices[0]],
                                  np.diff(pos_short) * prices[1:]])

    pnl = ((pos_long * prices - cash_long.cumsum()) +
           (cash_short.cumsum() - pos_short * prices))
    return pnl


def _metric_return(
    tree:       GPTree,
    features:   np.ndarray,
    prices:     np.ndarray,
    n_days:     int,
) -> float:
    """
    Annualised return % from simulating the tree's ±1 signals.
    Higher is better.
    Returns 0.0 if n_days == 0 or cash_max == 0.
    """
    signals = tree.predict(features)
    pnl     = _simulate_pnl(signals, prices)
    if len(pnl) == 0 or n_days == 0:
        return 0.0
    cash_max = (np.abs(np.diff(signals, prepend=signals[0])) * prices).sum()
    if cash_max < 1e-8:
        return 0.0
    total_return = pnl[-1] / cash_max
    annual_return = total_return / (n_days / 365.0) * 100.0
    return float(annual_return)


def _metric_mdd(
    tree:     GPTree,
    features: np.ndarray,
    prices:   np.ndarray,
) -> float:
    """
    Maximum drawdown % (as a positive number). Lower is better.
    We negate it so that all objectives are 'maximise'.
    Returns neg_mdd in (−∞, 0].  Value of 0.0 means no drawdown.
    """
    signals = tree.predict(features)
    pnl     = _simulate_pnl(signals, prices)
    if len(pnl) == 0:
        return 0.0
    cash_max = (np.abs(np.diff(signals, prepend=signals[0])) * prices).sum()
    if cash_max < 1e-8:
        return 0.0
    cumulative = pnl
    running_max = np.maximum.accumulate(cumulative)
    drawdown    = running_max - cumulative
    mdd_pct     = drawdown.max() / cash_max * 100.0
    return float(-mdd_pct)    # negate: higher score = lower drawdown


def _metric_profit_after_fee(
    tree:     GPTree,
    features: np.ndarray,
    prices:   np.ndarray,
    fee:      float = 0.4,
) -> float:
    """
    Profit after fee — mirrors F4.BacktestInformation.Profit_after_fee.

    Logic (matches F4.py DumpCSV_and_MesToTele / Plot_PNL):
      1. Simulate PnL from ±1 signals via `_simulate_pnl`.
      2. At every bar where the position changes, subtract `fee/2 * |Δposition|`.
         (fee represents the one-way cost; dividing by 2 per leg matches F4).
      3. Return cumulative profit-after-fee at the last bar.

    Higher is better (returned as-is; no negation needed).
    Returns 0.0 if there are no trades or insufficient data.
    """
    signals = tree.predict(features)
    pnl     = _simulate_pnl(signals, prices)
    n       = len(signals)
    if n == 0:
        return 0.0

    # Position changes: prepend first bar so diff aligns with pnl
    pos_diff = np.abs(np.diff(signals, prepend=signals[0])).astype(float)

    # Fee deducted at every bar where position changes (half-fee per leg)
    fee_series = np.where(pos_diff != 0, fee / 2.0 * pos_diff, 0.0)
    cumulative_fee = np.cumsum(fee_series)

    pnl_after_fee = pnl - cumulative_fee
    return float(np.round(pnl_after_fee[-1] * 10) / 10)


def _evaluate_all(
    tree:       GPTree,
    features:   np.ndarray,
    labels:     np.ndarray,
    prices:     np.ndarray,
    n_days:     int,
    objectives: dict,
    fee:        float = 0.4,
) -> List[float]:
    """
    Evaluate a tree on all enabled objectives.
    Returns a list of scores (all 'higher is better').
    Objective order is preserved: [hit_rate?, return?, mdd?, profit_after_fee?]
    """
    scores: List[float] = []
    if objectives.get('hit_rate', True):
        scores.append(_metric_hitrate(tree, features, labels))
    if objectives.get('return', True):
        scores.append(_metric_return(tree, features, prices, n_days))
    if objectives.get('mdd', True):
        scores.append(_metric_mdd(tree, features, prices))
    if objectives.get('profit_after_fee', False):
        scores.append(_metric_profit_after_fee(tree, features, prices, fee=fee))
    return scores


# ============================================================
# 7b.  NSGA-II UTILITIES
# ============================================================

def _pareto_dominates(a: List[float], b: List[float]) -> bool:
    """True if a dominates b: a >= b on all objectives AND a > b on at least one."""
    at_least_one_better = False
    for ai, bi in zip(a, b):
        if ai < bi:
            return False
        if ai > bi:
            at_least_one_better = True
    return at_least_one_better


def _fast_non_dominated_sort(scores: List[List[float]]) -> List[List[int]]:
    """
    NSGA-II fast non-dominated sort.
    Returns a list of fronts; front[0] is the Pareto-optimal set.
    Each front is a list of individual indices.
    """
    n = len(scores)
    dominated_by_count = [0] * n          # how many solutions dominate i
    dominates_set      = [[] for _ in range(n)]  # set i dominates
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _pareto_dominates(scores[i], scores[j]):
                dominates_set[i].append(j)
            elif _pareto_dominates(scores[j], scores[i]):
                dominated_by_count[i] += 1
        if dominated_by_count[i] == 0:
            fronts[0].append(i)

    current_front = 0
    while fronts[current_front]:
        next_front: List[int] = []
        for i in fronts[current_front]:
            for j in dominates_set[i]:
                dominated_by_count[j] -= 1
                if dominated_by_count[j] == 0:
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)

    return [f for f in fronts if f]   # drop empty last front


def _crowding_distance(
    scores: List[List[float]],
    front:  List[int],
) -> List[float]:
    """
    Compute crowding distance for a single Pareto front.
    Returns a list of distances aligned with `front`.
    """
    n_obj = len(scores[0]) if scores else 0
    m     = len(front)
    if m == 0:
        return []
    dist = [0.0] * m
    if m <= 2:
        return [float('inf')] * m

    for obj_idx in range(n_obj):
        obj_vals = [(scores[front[k]][obj_idx], k) for k in range(m)]
        obj_vals.sort(key=lambda x: x[0])
        dist[obj_vals[0][1]]  = float('inf')
        dist[obj_vals[-1][1]] = float('inf')
        obj_range = obj_vals[-1][0] - obj_vals[0][0]
        if obj_range < 1e-12:
            continue
        for rank in range(1, m - 1):
            dist[obj_vals[rank][1]] += (
                (obj_vals[rank + 1][0] - obj_vals[rank - 1][0]) / obj_range
            )
    return dist


# ============================================================
# 8.  GENETIC ALGORITHMS
#     8a. Single-objective (IC only)  — gp_evolve  (kept for compat)
#     8b. Multi-objective NSGA-II     — gp_evolve_mo
# ============================================================

def _tournament_select(
    pop: List[GPTree],
    fits: List[float],
    tournament_size: int = 3,
    select_prob: float = 0.8,
) -> GPTree:
    """Probabilistic tournament selection on a scalar fitness."""
    k = min(tournament_size, len(pop))
    indices = random.sample(range(len(pop)), k)
    indices.sort(key=lambda idx: -fits[idx])
    for rank, idx in enumerate(indices):
        if random.random() < select_prob or rank == len(indices) - 1:
            return pop[idx]
    return pop[indices[0]]


def _nsga_select(
    pop:    List[GPTree],
    fronts: List[List[int]],
    crowd:  List[float],
    tournament_size: int = 3,
) -> GPTree:
    """
    Binary tournament selection based on Pareto rank + crowding distance.
    front_rank[i] = the index of the front that individual i belongs to.
    Lower front_rank is better; higher crowding distance breaks ties.
    """
    # build rank & distance lookup
    rank_of = [0] * len(pop)
    for fi, front in enumerate(fronts):
        for idx in front:
            rank_of[idx] = fi

    k = min(tournament_size, len(pop))
    indices = random.sample(range(len(pop)), k)

    def _better(a: int, b: int) -> int:
        if rank_of[a] < rank_of[b]:
            return a
        if rank_of[b] < rank_of[a]:
            return b
        return a if crowd[a] >= crowd[b] else b

    winner = indices[0]
    for idx in indices[1:]:
        winner = _better(winner, idx)
    return pop[winner]


def gp_evolve(
    features:     np.ndarray,
    labels:       np.ndarray,
    n_indicators: int,
    pop_size:     int   = 50,
    n_gen:        int   = 30,
    max_depth:    int   = 5,
    cx_prob:      float = 0.8,
    mut_prob:     float = 0.2,
    verbose:      bool  = True,
) -> Tuple[List[GPTree], List[float]]:
    """
    Single-objective evolution (IC only). Kept for backward-compatibility.
    Returns pop, fits sorted best → worst.
    """
    n_elite       = max(1, int(pop_size * 0.10))
    n_immigrants  = max(1, int(pop_size * 0.10))
    diversity_thr = 0.60
    tournament_k  = max(2, int(pop_size ** 0.5 // 2))

    pop  = init_population(pop_size, n_indicators, max_depth)
    fits = [fitness_function(ind, features, labels) for ind in pop]

    for gen in range(n_gen):
        offspring: List[GPTree] = []
        while len(offspring) < pop_size:
            p1 = _tournament_select(pop, fits, tournament_size=tournament_k)
            p2 = _tournament_select(pop, fits, tournament_size=tournament_k)
            if random.random() < cx_prob:
                c1, c2 = _crossover(p1, p2, n_indicators, max_depth)
            else:
                c1, c2 = p1.clone(), p2.clone()
            if random.random() < mut_prob:
                c1 = _mutate(c1, n_indicators, max_depth)
            if random.random() < mut_prob:
                c2 = _mutate(c2, n_indicators, max_depth)
            offspring.extend([c1, c2])

        offspring = offspring[:pop_size]
        off_fits  = [fitness_function(ind, features, labels) for ind in offspring]

        combined      = pop + offspring
        combined_fits = fits + off_fits
        ranked        = sorted(range(len(combined)), key=lambda k: -combined_fits[k])

        new_pop:  List[GPTree] = []
        new_fits: List[float]  = []
        seen_reprs = set()
        elite_count = 0

        for k in ranked:
            if len(new_pop) >= pop_size:
                break
            ind = combined[k]
            fit = combined_fits[k]
            key = repr(ind.condition)
            if key in seen_reprs:
                if elite_count >= n_elite:
                    continue
                elite_count += 1
            seen_reprs.add(key)
            new_pop.append(ind)
            new_fits.append(fit)

        while len(new_pop) < pop_size:
            fresh = GPTree(_random_bool_node(n_indicators, max_depth, 0))
            new_pop.append(fresh)
            new_fits.append(fitness_function(fresh, features, labels))

        pop, fits = new_pop, new_fits

        unique_ratio = len({repr(t.condition) for t in pop}) / pop_size
        if unique_ratio < diversity_thr:
            worst_idx = sorted(range(pop_size), key=lambda k: fits[k])[:n_immigrants]
            for idx in worst_idx:
                fresh     = GPTree(_random_bool_node(n_indicators, max_depth, 0))
                pop[idx]  = fresh
                fits[idx] = fitness_function(fresh, features, labels)

        if verbose and (gen + 1) % 5 == 0:
            unique_ratio = len({repr(t.condition) for t in pop}) / pop_size
            print(f"  Gen {gen+1:3d}/{n_gen}: best_IC={fits[0]:+.4f}  "
                  f"worst_IC={min(fits):+.4f}  "
                  f"mean_IC={float(np.mean(fits)):+.4f}  "
                  f"unique={unique_ratio:.0%}")

    ranked_final = sorted(range(pop_size), key=lambda k: -fits[k])
    return [pop[k] for k in ranked_final], [fits[k] for k in ranked_final]


def gp_evolve_mo(
    features:     np.ndarray,
    labels:       np.ndarray,
    prices:       np.ndarray,
    n_days:       int,
    n_indicators: int,
    objectives:   dict,
    pop_size:     int   = 50,
    n_gen:        int   = 30,
    max_depth:    int   = 5,
    cx_prob:      float = 0.8,
    mut_prob:     float = 0.2,
    verbose:      bool  = True,
    fee:          float = 0.4,
) -> Tuple[List[GPTree], List[List[float]]]:
    """
    NSGA-II multi-objective GP evolution.

    Parameters
    ----------
    features     : (n_bars, n_indicators) — training feature rows (valid labels only)
    labels       : (n_bars,) ±1 int — aligned with features
    prices       : (n_bars,) float — Close prices aligned with features
    n_days       : int — number of trading days in the training slice (for annualisation)
    n_indicators : int — number of feature columns
    objectives   : dict with boolean keys: 'hit_rate', 'return', 'mdd', 'profit_after_fee'
    fee          : float — one-way trading fee per contract (default 0.4, matches F4.py)

    Returns
    -------
    pareto_pop    : trees from the final Pareto front (front-0), sorted by crowding distance
    pareto_scores : corresponding list of score vectors (all 'higher is better')
    """
    n_immigrants  = max(1, int(pop_size * 0.10))
    diversity_thr = 0.60
    tournament_k  = max(2, int(pop_size ** 0.5 // 2))

    # ── Initial population ────────────────────────────────────────────
    pop    = init_population(pop_size, n_indicators, max_depth)
    scores = [
        _evaluate_all(ind, features, labels, prices, n_days, objectives, fee=fee)
        for ind in pop
    ]

    # Precompute fronts and crowding distances
    fronts = _fast_non_dominated_sort(scores)
    # Flat crowding array (indexed by individual position in pop)
    crowd  = [0.0] * pop_size
    for front in fronts:
        cd = _crowding_distance(scores, front)
        for local_rank, idx in enumerate(front):
            crowd[idx] = cd[local_rank]

    for gen in range(n_gen):
        # ── Produce offspring ─────────────────────────────────────────
        offspring: List[GPTree] = []
        while len(offspring) < pop_size:
            p1 = _nsga_select(pop, fronts, crowd, tournament_k)
            p2 = _nsga_select(pop, fronts, crowd, tournament_k)
            if random.random() < cx_prob:
                c1, c2 = _crossover(p1, p2, n_indicators, max_depth)
            else:
                c1, c2 = p1.clone(), p2.clone()
            if random.random() < mut_prob:
                c1 = _mutate(c1, n_indicators, max_depth)
            if random.random() < mut_prob:
                c2 = _mutate(c2, n_indicators, max_depth)
            offspring.extend([c1, c2])

        offspring = offspring[:pop_size]
        off_scores = [
            _evaluate_all(ind, features, labels, prices, n_days, objectives, fee=fee)
            for ind in offspring
        ]

        # ── NSGA-II replacement ───────────────────────────────────────
        combined        = pop + offspring
        combined_scores = scores + off_scores

        # Remove duplicates (same tree repr)
        seen_reprs: dict = {}
        dedup_combined: List[GPTree] = []
        dedup_scores:   List[List[float]] = []
        for ind, sc in zip(combined, combined_scores):
            key = repr(ind.condition)
            if key not in seen_reprs:
                seen_reprs[key] = True
                dedup_combined.append(ind)
                dedup_scores.append(sc)

        all_fronts = _fast_non_dominated_sort(dedup_scores)

        new_pop:    List[GPTree]       = []
        new_scores: List[List[float]]  = []

        for front in all_fronts:
            if len(new_pop) + len(front) <= pop_size:
                for idx in front:
                    new_pop.append(dedup_combined[idx])
                    new_scores.append(dedup_scores[idx])
            else:
                # Partial front — fill by crowding distance (descending)
                remaining = pop_size - len(new_pop)
                cd = _crowding_distance(dedup_scores, front)
                sorted_front = sorted(
                    range(len(front)), key=lambda k: -cd[k]
                )
                for k in sorted_front[:remaining]:
                    new_pop.append(dedup_combined[front[k]])
                    new_scores.append(dedup_scores[front[k]])
                break

        # Fill any remaining slots with random immigrants
        while len(new_pop) < pop_size:
            fresh  = GPTree(_random_bool_node(n_indicators, max_depth, 0))
            new_pop.append(fresh)
            new_scores.append(
                _evaluate_all(fresh, features, labels, prices, n_days, objectives, fee=fee)
            )

        pop    = new_pop
        scores = new_scores

        # Recompute fronts + crowding for next generation's selection
        fronts = _fast_non_dominated_sort(scores)
        crowd  = [0.0] * len(pop)
        for front in fronts:
            cd = _crowding_distance(scores, front)
            for local_rank, idx in enumerate(front):
                crowd[idx] = cd[local_rank]

        # Diversity injection
        unique_ratio = len({repr(t.condition) for t in pop}) / len(pop)
        if unique_ratio < diversity_thr:
            worst_fronts = fronts[::-1]
            replaced = 0
            for front in worst_fronts:
                for idx in front:
                    if replaced >= n_immigrants:
                        break
                    fresh      = GPTree(_random_bool_node(n_indicators, max_depth, 0))
                    pop[idx]   = fresh
                    scores[idx] = _evaluate_all(
                        fresh, features, labels, prices, n_days, objectives, fee=fee
                    )
                    replaced += 1
                if replaced >= n_immigrants:
                    break

        if verbose and (gen + 1) % 5 == 0:
            n_objs   = len(scores[0])
            front0   = fronts[0] if fronts else []
            obj_lbls = []
            if objectives.get('hit_rate', True):
                obj_lbls.append('HR')
            if objectives.get('return', True):
                obj_lbls.append('Ret%')
            if objectives.get('mdd', True):
                obj_lbls.append('negMDD%')
            if objectives.get('profit_after_fee', False):
                obj_lbls.append('PAF')
            best_scores = [scores[i] for i in front0] if front0 else []
            best_str = ""
            if best_scores:
                means = [float(np.mean([s[o] for s in best_scores]))
                         for o in range(n_objs)]
                best_str = "  ".join(
                    f"{lbl}={m:+.3f}" for lbl, m in zip(obj_lbls, means)
                )
            print(f"  Gen {gen+1:3d}/{n_gen}: "
                  f"pareto_size={len(front0):3d}  "
                  f"unique={unique_ratio:.0%}  "
                  f"{best_str}")

    # ── Extract final Pareto front ─────────────────────────────────────
    final_fronts = _fast_non_dominated_sort(scores)
    pareto_idx   = final_fronts[0] if final_fronts else list(range(len(pop)))
    cd           = _crowding_distance(scores, pareto_idx)
    sorted_pareto = sorted(range(len(pareto_idx)), key=lambda k: -cd[k])

    pareto_pop    = [pop[pareto_idx[k]]    for k in sorted_pareto]
    pareto_scores = [scores[pareto_idx[k]] for k in sorted_pareto]
    return pareto_pop, pareto_scores


# ============================================================
# 9.  MAIN ENTRY POINT
# ============================================================

def dc_gp_alpha(
    data:   pd.DataFrame,
    params: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Multi-objective GP-based directional alpha signal generator (NSGA-II).

    Returns a Pareto-front DataFrame where **each row is one non-dominated
    trading rule** (GP tree).  Columns:

        hit_rate   : IC = 2*(HitRate - 0.5)  in [-1, 1]  (train)
        return_pct : annualised return %                  (train)
        mdd_pct    : max drawdown % (positive number)     (train)
        tree_repr  : string representation of the GP tree
        alpha      : list of ±1 signals for the full data

    Only objectives that are enabled appear in the Pareto computation;
    disabled objectives are still computed and reported but do NOT
    influence selection.

    Parameters (via params dict)
    ----------------------------
    theta        : float  DC threshold (default 0.01)
    horizon      : int or 'OS'  Prediction horizon (default 1)
    direction    : str  'long', 'short', or 'both' (default 'both')
    pop_size     : int   GP population size (default 50)
    n_gen        : int   generations (default 30)
    max_depth    : int   max tree depth (default 5)
    cx_prob      : float crossover probability (default 0.8)
    mut_prob     : float mutation probability (default 0.2)
    train_frac   : float in-sample fraction (default 0.7)
    seed         : int   random seed (default 42)
    verbose      : bool  print progress (default True)
    obj_hit_rate        : bool  include HitRate objective (default True)
    obj_return          : bool  include Return objective (default True)
    obj_mdd             : bool  include MDD (risk) objective (default True)
    obj_profit_after_fee: bool  include Profit-after-fee objective (default False)
    fee                 : float one-way trading fee per contract (default 0.4, matches F4.py)
    """
    if params is None:
        params = {}

    seed       = int(params.get("seed",       42))
    random.seed(seed); np.random.seed(seed)

    theta      = float(params.get("theta",      0.01))
    horizon    = params.get("horizon",          1)
    direction  = str(params.get("direction",    "both")).lower()
    pop_size   = int(params.get("pop_size",     50))
    n_gen      = int(params.get("n_gen",        30))
    max_depth  = int(params.get("max_depth",    5))
    cx_prob    = float(params.get("cx_prob",    0.8))
    mut_prob   = float(params.get("mut_prob",   0.2))
    train_frac = float(params.get("train_frac", 0.7))
    verbose    = bool(params.get("verbose",     True))
    fee        = float(params.get("fee",        0.4))

    objectives = {
        'hit_rate':         bool(params.get('obj_hit_rate',         True)),
        'return':           bool(params.get('obj_return',           True)),
        'mdd':              bool(params.get('obj_mdd',              True)),
        'profit_after_fee': bool(params.get('obj_profit_after_fee', False)),
    }
    n_active_obj = sum(objectives.values())
    if n_active_obj == 0:
        raise ValueError("At least one objective must be enabled "
                         "(obj_hit_rate, obj_return, obj_mdd, or obj_profit_after_fee).")

    df = data.copy()

    # ── Features ──────────────────────────────────────────────────────
    if verbose:
        print(f"[DC-GP Alpha MO] Computing indicators (θ={theta})...")
    dc_df = compute_dc_indicators(df, theta=theta)
    ta_df = compute_ta_indicators(df)

    for col in dc_df.columns:
        df[f"dc_{col}"] = dc_df[col].values
    for col in ta_df.columns:
        df[f"ta_{col}"] = ta_df[col].values

    feature_cols = [c for c in df.columns if c.startswith("dc_") or c.startswith("ta_")]
    feat_all     = df[feature_cols].values.astype(float)
    n_indicators = feat_all.shape[1]

    # ── Labels ────────────────────────────────────────────────────────
    if verbose:
        print(f"[DC-GP Alpha MO] Computing labels (horizon={horizon!r})...")
    label_series = compute_labels(df, horizon=horizon, theta=theta)
    df["label"]  = label_series.values

    # ── Train / test split ────────────────────────────────────────────
    n       = len(df)
    n_train = max(50, int(n * train_frac))

    train_mask  = (~df["label"].isna()).values & (np.arange(n) < n_train)
    feat_train  = feat_all[train_mask]
    label_train = df["label"].values[train_mask].astype(int)

    # Close prices for the training mask rows (for Return / MDD simulation)
    close_all   = df["Close"].values.astype(float)
    prices_train = close_all[train_mask]
    n_days_train = int(train_mask.sum())   # approximate trading days

    if verbose:
        active_names = [k for k, v in objectives.items() if v]
        print(f"[DC-GP Alpha MO] Objectives: {active_names}")
        print(f"[DC-GP Alpha MO] Training: {train_mask.sum()} labelled bars "
              f"out of {n_train}.")

    # ── Evolve ────────────────────────────────────────────────────────
    if verbose:
        print(f"[DC-GP Alpha MO] Evolving GP via NSGA-II "
              f"(pop={pop_size}, gen={n_gen})...")

    if n_active_obj == 1:
        # ── Single-objective fallback ──────────────────────────────────
        pop, fits = gp_evolve(
            features     = feat_train,
            labels       = label_train,
            n_indicators = n_indicators,
            pop_size     = pop_size,
            n_gen        = n_gen,
            max_depth    = max_depth,
            cx_prob      = cx_prob,
            mut_prob     = mut_prob,
            verbose      = verbose,
        )
        # Wrap best tree into 1-row Pareto format
        pareto_pop    = [pop[0]]
        pareto_scores = [[fits[0]]]
    else:
        # ── Full NSGA-II multi-objective ──────────────────────────────
        pareto_pop, pareto_scores = gp_evolve_mo(
            features     = feat_train,
            labels       = label_train,
            prices       = prices_train,
            n_days       = n_days_train,
            n_indicators = n_indicators,
            objectives   = objectives,
            pop_size     = pop_size,
            n_gen        = n_gen,
            max_depth    = max_depth,
            cx_prob      = cx_prob,
            mut_prob     = mut_prob,
            verbose      = verbose,
            fee          = fee,
        )

    if verbose:
        print(f"[DC-GP Alpha MO] Pareto front size: {len(pareto_pop)} solutions.")

    # ── Build result DataFrame (one row per Pareto solution) ──────────
    rows = []
    for tree, sc in zip(pareto_pop, pareto_scores):
        # Apply direction filter to the *full* data
        raw_alpha = tree.predict(feat_all)
        if direction == "long":
            alpha_arr = np.where(raw_alpha == 1, 1, 0)
        elif direction == "short":
            alpha_arr = np.where(raw_alpha == -1, -1, 0)
        else:
            alpha_arr = raw_alpha

        # Compute all metrics for reporting (even disabled ones)
        hr_val  = _metric_hitrate(tree, feat_train, label_train)
        ret_val = _metric_return(tree, feat_train, prices_train, n_days_train)
        mdd_neg = _metric_mdd(tree, feat_train, prices_train)
        paf_val = _metric_profit_after_fee(tree, feat_train, prices_train, fee=fee)

        row = {
            'hit_rate':         float(hr_val),
            'return_pct':       float(ret_val),
            'mdd_pct':          float(-mdd_neg),   # positive: lower = better
            'profit_after_fee': float(paf_val),
            'tree_repr':        repr(tree),
            'alpha':            alpha_arr.tolist(),
        }
        rows.append(row)

    result = pd.DataFrame(rows)
    result.index.name = 'pareto_rank'

    if verbose:
        cols = ['hit_rate', 'return_pct', 'mdd_pct', 'profit_after_fee']
        print("[DC-GP Alpha MO] Pareto-front summary (training metrics):")
        print(result[cols].to_string(index=True))

    return result


def apply_alpha(
    pareto_df: pd.DataFrame,
    data:      pd.DataFrame,
    solution_idx: int = 0,
) -> pd.DataFrame:
    """
    Apply a chosen Pareto-front solution's alpha signals to the OHLCV DataFrame.

    Parameters
    ----------
    pareto_df    : DataFrame returned by dc_gp_alpha (multi-objective)
    data         : original OHLCV DataFrame (same length used in dc_gp_alpha)
    solution_idx : which Pareto row to use (0 = highest crowding distance)

    Returns
    -------
    data.copy() augmented with columns: 'alpha', 'hit_rate', 'return_pct', 'mdd_pct'
    """
    if solution_idx >= len(pareto_df):
        raise IndexError(f"solution_idx {solution_idx} is out of range; "
                         f"Pareto front has {len(pareto_df)} solutions.")
    row   = pareto_df.iloc[solution_idx]
    alpha = np.array(row['alpha'], dtype=int)
    if len(alpha) != len(data):
        raise ValueError(
            f"Alpha length {len(alpha)} != data length {len(data)}. "
            "Make sure you pass the same DataFrame used in dc_gp_alpha."
        )
    out = data.copy()
    out['alpha']            = alpha
    out['hit_rate']         = row['hit_rate']
    out['return_pct']       = row['return_pct']
    out['mdd_pct']          = row['mdd_pct']
    out['profit_after_fee'] = row['profit_after_fee']
    return out


# ============================================================
# 10.  CONVENIENCE UTILITIES
# ============================================================

def summarise_dc_events(data: pd.DataFrame, theta: float = 0.01) -> pd.DataFrame:
    """Return a compact DataFrame of each DC/OS event segment."""
    prices = data["Close"].values.astype(float)
    events = compute_dc_events(prices, theta=theta)
    rows   = []
    label_map = {DC_UP: "DC_UP", DC_DOWN: "DC_DOWN", OS_UP: "OS_UP", OS_DOWN: "OS_DOWN"}

    start = 0
    for i in range(1, len(events)):
        if events[i] != events[start]:
            rows.append({
                "start_idx":   start,
                "end_idx":     i - 1,
                "start_date":  data["Date"].iloc[start] if "Date" in data.columns else start,
                "end_date":    data["Date"].iloc[i - 1] if "Date" in data.columns else i - 1,
                "event_type":  label_map.get(int(events[start]), "UNDEFINED"),
                "duration":    i - start,
                "start_price": prices[start],
                "end_price":   prices[i - 1],
            })
            start = i

    rows.append({
        "start_idx":   start,
        "end_idx":     len(events) - 1,
        "start_date":  data["Date"].iloc[start] if "Date" in data.columns else start,
        "end_date":    data["Date"].iloc[-1]    if "Date" in data.columns else len(events) - 1,
        "event_type":  label_map.get(int(events[start]), "UNDEFINED"),
        "duration":    len(events) - start,
        "start_price": prices[start],
        "end_price":   prices[-1],
    })
    return pd.DataFrame(rows)
