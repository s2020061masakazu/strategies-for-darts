"""共通モジュール: ボード定義・得点判定・着弾分布・期待値計算。

元のNotebook「ダーツ.ipynb」から共通処理を切り出したもの。
2026-12-23改善版:
- 得点判定の境界条件とブル表記を全関数で統一した
  （半径 r が境界値ちょうどの場合は外側の帯に属する: r < R[i] で内側判定。
    ブルは内側 "D-BULL" / 外側 "S-BULL" とし、separate_bull は得点だけを変える）
- モンテカルロ期待値に共通乱数法（CRN）と標準誤差を追加した
- 極座標グリッド構築を公開関数 build_polar_grid として共通化した
"""
import math
import re
import unicodedata

import numpy as np

__all__ = [
    "UNIT_MM", "R_RATIO", "R", "BOARD_NUMBERS", "RATING_STATS_INPUTS",
    "center_of_area", "center_of_triple",
    "get_dart_score", "classify_area", "get_dart_score_vectorized",
    "calculate_simulation_scores",
    "make_common_random_numbers", "calculate_expected_score_mc",
    "evaluate_expected_scores_mc",
    "build_polar_grid", "expected_dart_score_aiming_bull",
    "expected_round_score_aiming_bull", "bull_rate_analytical",
    "solve_sigma_from_bull_01_stats", "sigma_list_from_rating_stats",
    "normalize_score_probabilities",
]


# ボード定数（1/4インチ格子による半径計算 [mm]）
# 注意: これはモデル値であり、実機寸法との対応は未検証（感度分析は今後の課題）。
UNIT_MM = 6.35
R_RATIO = np.array([1, 3, 17, 20, 28, 31], dtype=float)
R = R_RATIO * UNIT_MM  # [6.35, 19.05, 107.95, 127.0, 177.8, 196.85]
# ナンバー配列（12時方向の20から時計回り）
BOARD_NUMBERS = np.array([20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5])


# (フライト, 01スタッツ, CRICKETスタッツ, レーティング)
RATING_STATS_INPUTS = [
    ("C",  0.00,   0.00,   1.000),
    ("C",  40.00,  1.30,   2.000),
    ("C",  45.00,  1.50,   3.000),
    ("CC", 50.00,  1.70,   4.000),
    ("CC", 55.00,  1.90,   5.000),
    ("B",  60.00,  2.10,   6.000),
    ("B",  65.00,  2.30,   7.000),
    ("BB", 70.00,  2.50,   8.000),
    ("BB", 75.00,  2.70,   9.000),
    ("A",  80.00,  2.90,  10.000),
    ("A",  85.00,  3.10,  11.000),
    ("A",  90.00,  3.30,  12.000),
    ("AA", 95.00,  3.50,  13.000),
    ("AA", 102.00, 3.75,  14.000),
    ("AA", 109.00, 4.00,  15.000),
    ("SA", 116.00, 4.25,  16.000),
    ("SA", 123.00, 4.50,  17.000),
    ("SA", 130.00, 4.75,  18.000),
]


_AREA_PATTERN = re.compile(r"^([STD])(\d{1,2})(_IN|_OUT)?$")


def center_of_area(area: str) -> tuple[float, float]:
    """エリア名から、そのエリア中心の座標 (x, y) [mm] を返す。

    受け付ける形式: "BULL", "S17_IN", "S18_OUT", "T20", "D19" など。
    シングルは内側/外側の区別（_IN / _OUT）が必須。
    不正なエリア名の場合は ValueError を出す。
    """
    if area == "BULL":
        return (0.0, 0.0)

    m = _AREA_PATTERN.match(area) if isinstance(area, str) else None
    if m is None:
        raise ValueError(
            f"不正なエリア名: {area!r}（例: 'BULL', 'S17_IN', 'S18_OUT', 'T20', 'D19'）"
        )
    kind, num_str, suffix = m.groups()
    n = int(num_str)
    if n not in BOARD_NUMBERS:
        raise ValueError(f"不正なエリア名: {area!r}（ナンバーは1〜20）")

    if kind == "S":
        if suffix == "_IN":
            r = (R[1] + R[2]) / 2
        elif suffix == "_OUT":
            r = (R[3] + R[4]) / 2
        else:
            raise ValueError(
                f"不正なエリア名: {area!r}（シングルは 'S{n}_IN' か 'S{n}_OUT' の形式）"
            )
    elif kind == "T":
        if suffix is not None:
            raise ValueError(f"不正なエリア名: {area!r}（トリプルは 'T{n}' の形式）")
        r = (R[2] + R[3]) / 2
    else:  # kind == "D"
        if suffix is not None:
            raise ValueError(f"不正なエリア名: {area!r}（ダブルは 'D{n}' の形式）")
        r = (R[4] + R[5]) / 2

    # ナンバー n のセクター中心方向（12時方向=20から時計回りに18度ずつ）
    idx = int(np.where(BOARD_NUMBERS == n)[0][0])
    angle = math.radians(90.0 - idx * 18.0)
    return (r * math.cos(angle), r * math.sin(angle))


# 旧名（後方互換エイリアス）。新規コードでは center_of_area を使うこと。
center_of_triple = center_of_area


def get_dart_score(x: float, y: float, separate_bull: bool = False) -> tuple[int, str]:
    """単一座標 (x, y) [mm] から得点とエリア名を返す。

    境界条件: 半径が境界値ちょうどの場合は外側の帯に属する（r < R[i] で内側判定）。
    ブル表記: 内側 "D-BULL"（50点）、外側 "S-BULL"（separate_bull=False で50点、
    True で25点）。エリア名は separate_bull によらず同じ。
    """
    r = math.hypot(x, y)

    if r < R[0]:
        return 50, "D-BULL"
    if r < R[1]:
        return (25 if separate_bull else 50), "S-BULL"
    if r >= R[5]:
        return 0, "OUT"

    angle_deg = math.degrees(math.atan2(x, y)) % 360.0
    sector_index = int((angle_deg + 9.0) % 360.0 // 18.0)
    number = int(BOARD_NUMBERS[sector_index])

    if r < R[2]:
        return number, f"S{number}_IN"
    if r < R[3]:
        return number * 3, f"T{number}"
    if r < R[4]:
        return number, f"S{number}_OUT"
    return number * 2, f"D{number}"


def classify_area(x: float, y: float, separate_bull: bool = False) -> str:
    """座標 (x, y) [mm] のエリア名を返す。判定は get_dart_score と完全に一致する。"""
    return get_dart_score(x, y, separate_bull=separate_bull)[1]


def get_dart_score_vectorized(x: np.ndarray, y: np.ndarray, separate_bull: bool = False) -> np.ndarray:
    """座標配列の得点を一括計算する。境界条件は get_dart_score と同じ。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    scores = np.zeros_like(r, dtype=float)

    mask_inner_bull = r < R[0]
    mask_outer_bull = (r >= R[0]) & (r < R[1])
    mask_scoring_area = (r >= R[1]) & (r < R[5])
    # r >= R[5] は OUT で0点（初期値のまま）

    scores[mask_inner_bull] = 50.0
    scores[mask_outer_bull] = 25.0 if separate_bull else 50.0

    if np.any(mask_scoring_area):
        x_s = x[mask_scoring_area]
        y_s = y[mask_scoring_area]
        r_s = r[mask_scoring_area]

        angle_deg = np.degrees(np.arctan2(x_s, y_s)) % 360.0
        sector_index = ((angle_deg + 9.0) % 360.0 // 18.0).astype(int)
        numbers = BOARD_NUMBERS[sector_index].astype(float)

        multiplier = np.ones_like(r_s)
        multiplier[(r_s >= R[2]) & (r_s < R[3])] = 3.0
        multiplier[(r_s >= R[4]) & (r_s < R[5])] = 2.0
        scores[mask_scoring_area] = numbers * multiplier

    return scores


def calculate_simulation_scores(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    separate_bull: bool = False,
    sigma: float | None = None,
):
    """着弾座標の配列から得点配列・エリア名配列を計算し、集計を表示して返す。"""
    x_arr = np.asarray(x_arr, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)
    scores = get_dart_score_vectorized(x_arr, y_arr, separate_bull=separate_bull)
    areas = np.array(
        [classify_area(float(x), float(y), separate_bull=separate_bull)
         for x, y in zip(x_arr.ravel(), y_arr.ravel())]
    ).reshape(x_arr.shape)

    total_score = float(np.sum(scores))
    mean_score = float(np.mean(scores))
    round_stats = mean_score * 3  # 1ラウンド(3本)あたりのスタッツ

    print("=" * 45)
    print(f"【 {scores.size} 投 ダーツシミュレーション結果 】")
    print("=" * 45)
    print(f"試行回数 (N)       : {scores.size} 本")
    if sigma is not None:
        print(f"手ブレ (σ)         : {sigma} mm")
    print(f"合計獲得ポイント   : {total_score:g} 点")
    print(f"1本あたりの平均点  : {mean_score:.2f} 点/本")
    print(f"1R(3本)スタッツ    : {round_stats:.2f} 点/ラウンド")
    print("-" * 45)

    return scores, areas


def make_common_random_numbers(
    num_samples: int,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """共通乱数法（CRN）用の標準正規サンプル (z_dx, z_dy) を作る。

    同じ (z_dx, z_dy) を全ての狙い位置・σで共有すると、格子点ごとの
    モンテカルロ誤差が相関し、「偶然高く出た点を最大として選ぶ」
    勝者の呪いによる過大評価と、ヒートマップのざらつきが抑えられる。
    実際のブレは σ * z として使う。
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    z_dx = rng.standard_normal(num_samples)
    z_dy = rng.standard_normal(num_samples)
    return z_dx, z_dy


def calculate_expected_score_mc(
    target_x: float,
    target_y: float,
    sig: float,
    num_samples: int = 5000,
    rng: np.random.Generator | None = None,
    separate_bull: bool = False,
    common_random_numbers: tuple[np.ndarray, np.ndarray] | None = None,
    return_se: bool = False,
):
    """狙い位置 (target_x, target_y)、ブレ σ=sig のときの1投期待得点（MC推定）。

    common_random_numbers に make_common_random_numbers の戻り値を渡すと、
    その共通乱数で評価する（num_samples / rng は無視される）。
    return_se=True のときは (期待値, 標準誤差) を返す。
    標準誤差は得点の標本標準偏差 / sqrt(N)。CRN使用時も「その点単独の」
    推定誤差の目安であり、点同士の比較誤差はCRNによりこれより小さい。
    """
    if common_random_numbers is not None:
        z_dx, z_dy = common_random_numbers
        if len(z_dx) != len(z_dy):
            raise ValueError("common_random_numbers の2配列の長さが一致しません")
        dx = sig * np.asarray(z_dx, dtype=float)
        dy = sig * np.asarray(z_dy, dtype=float)
    else:
        if rng is None:
            rng = np.random.default_rng()
        dx = rng.normal(0.0, sig, num_samples)
        dy = rng.normal(0.0, sig, num_samples)

    scores = get_dart_score_vectorized(
        target_x + dx, target_y + dy, separate_bull=separate_bull
    )
    mean = float(np.mean(scores))
    if return_se:
        se = float(np.std(scores, ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0
        return mean, se
    return mean


def evaluate_expected_scores_mc(
    target_xs: np.ndarray,
    target_ys: np.ndarray,
    sig: float,
    common_random_numbers: tuple[np.ndarray, np.ndarray],
    separate_bull: bool = False,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """複数の狙い位置の期待得点を、共通乱数で一括評価する。

    戻り値は (期待値の配列, 標準誤差の配列) で、入力と同じ長さ。
    全ての狙い位置で同じ乱数を使うため、位置同士の比較が安定する。
    """
    target_xs = np.asarray(target_xs, dtype=float).ravel()
    target_ys = np.asarray(target_ys, dtype=float).ravel()
    z_dx, z_dy = common_random_numbers
    dx = sig * np.asarray(z_dx, dtype=float)
    dy = sig * np.asarray(z_dy, dtype=float)
    n = len(dx)

    means = np.empty(len(target_xs), dtype=float)
    ses = np.empty(len(target_xs), dtype=float)
    for start in range(0, len(target_xs), chunk):
        end = min(start + chunk, len(target_xs))
        scores = get_dart_score_vectorized(
            target_xs[start:end, None] + dx[None, :],
            target_ys[start:end, None] + dy[None, :],
            separate_bull=separate_bull,
        )
        means[start:end] = scores.mean(axis=1)
        ses[start:end] = scores.std(axis=1, ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return means, ses


def build_polar_grid(
    r_steps_per_band: int = 30,
    theta_steps: int = 360,
    separate_bull: bool = False,
):
    """ボード全面の極座標メッシュを構築し (XX, YY, dA, scores) を返す。

    各帯（ブル内側/外側、シングル内、トリプル、シングル外、ダブル）を
    r_steps_per_band 分割し、角度を theta_steps 分割した中点グリッド。
    dA は面積要素、scores は各中点の得点（get_dart_score_vectorized で判定し、
    境界条件はスカラー版と統一）。separate_bull=True では外側ブルが25点になる。
    """
    band_edges = np.concatenate(([0.0], R))
    r_mid_list, dr_list = [], []
    for i in range(len(band_edges) - 1):
        seg = np.linspace(band_edges[i], band_edges[i + 1], r_steps_per_band + 1)
        r_mid_list.append(0.5 * (seg[:-1] + seg[1:]))
        dr_list.append(np.full(len(seg) - 1, seg[1] - seg[0], dtype=float))

    r_mid = np.concatenate(r_mid_list)
    dr_1d = np.concatenate(dr_list)

    theta_edges = np.linspace(0.0, 2.0 * np.pi, theta_steps + 1)
    theta_mid = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    dtheta = theta_edges[1] - theta_edges[0]

    RR, TT = np.meshgrid(r_mid, theta_mid, indexing="ij")
    dr_2d = np.repeat(dr_1d[:, None], theta_steps, axis=1)
    dA = RR * dr_2d * dtheta

    XX = RR * np.sin(TT)
    YY = RR * np.cos(TT)
    scores = get_dart_score_vectorized(XX, YY, separate_bull=separate_bull).astype(int)
    return XX, YY, dA, scores


# 旧名（後方互換エイリアス）
_build_polar_grid = build_polar_grid

_POLAR_GRID_CACHE: dict[bool, tuple] = {}


def _polar_grid(separate_bull: bool):
    if separate_bull not in _POLAR_GRID_CACHE:
        _POLAR_GRID_CACHE[separate_bull] = build_polar_grid(separate_bull=separate_bull)
    return _POLAR_GRID_CACHE[separate_bull]


def expected_dart_score_aiming_bull(sigma: float, separate_bull: bool = False) -> float:
    """中心 (0, 0) [BULL] を狙い、着弾誤差が N(0, sigma^2 I_2) に従うときの
    1投あたり期待得点 [点/本] を極座標グリッドの数値積分で算出する。
    separate_bull=True では外側ブル25点として計算する。
    """
    sigma = float(sigma)
    if sigma <= 1e-9:
        return 50.0
    XX, YY, dA, scores = _polar_grid(separate_bull)
    dist_sq = XX ** 2 + YY ** 2
    pdf = (1.0 / (2.0 * np.pi * sigma ** 2)) * np.exp(-dist_sq / (2.0 * sigma ** 2))
    return float(np.sum(pdf * dA * scores))


def expected_round_score_aiming_bull(sigma: float, separate_bull: bool = False) -> float:
    """1ラウンド（3本）すべて BULL を狙ったときの期待スコア [点/ラウンド]
    （＝01スタッツ仮定値）"""
    return 3.0 * expected_dart_score_aiming_bull(sigma, separate_bull=separate_bull)


def bull_rate_analytical(sigma: float, bull_radius: float = R[1]) -> float:
    """BULL (r < R[1]) を狙ったときの理論BULL率 [%]"""
    prob = 1.0 - math.exp(-(bull_radius ** 2) / (2.0 * (sigma ** 2)))
    return float(prob * 100.0)


def solve_sigma_from_bull_01_stats(
    target_01_stats: float,
    sigma_min: float = 1.0,
    sigma_max: float = 400.0,
    tol: float = 1e-7,
    max_iter: int = 100,
    separate_bull: bool = False,
) -> float | None:
    """「全投 BULL を狙ったときの 1ラウンド(3本)期待スコア = target_01_stats」
    となる標準偏差 σ [mm] を二分法で逆算する。解がなければ None。
    """
    target = float(target_01_stats)
    if target <= 0.0:
        return None

    max_possible = expected_round_score_aiming_bull(sigma_min, separate_bull=separate_bull)
    min_possible = expected_round_score_aiming_bull(sigma_max, separate_bull=separate_bull)

    while min_possible > target and sigma_max < 2000.0:
        sigma_max *= 1.5
        min_possible = expected_round_score_aiming_bull(sigma_max, separate_bull=separate_bull)

    if target > max_possible or target < min_possible:
        return None

    low, high = sigma_min, sigma_max
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        val_mid = expected_round_score_aiming_bull(mid, separate_bull=separate_bull)
        if abs(val_mid - target) < tol or (high - low) < tol:
            return float(mid)
        if val_mid > target:
            low = mid
        else:
            high = mid

    return float(0.5 * (low + high))


def sigma_list_from_rating_stats(
    min_rating: float = 2.0,
    max_rating: float = 18.0,
    separate_bull: bool = False,
) -> list[float]:
    """RATING_STATS_INPUTS の01スタッツから、レーティングごとの σ を自動生成する。

    手書きの丸めた σ リストの代わりに使う。レーティング1（01スタッツ0）は
    逆算できないため、既定ではレーティング2〜18を返す。
    """
    sigmas = []
    for _flight, s01, _scr, rating in RATING_STATS_INPUTS:
        if not (min_rating <= rating <= max_rating):
            continue
        sigma = solve_sigma_from_bull_01_stats(s01, separate_bull=separate_bull)
        if sigma is None:
            raise ValueError(f"レーティング{rating:g}（01スタッツ{s01}）のσを逆算できません")
        sigmas.append(sigma)
    return sigmas


def normalize_score_probabilities(row_probs: np.ndarray) -> np.ndarray:
    """得点確率の行（index=得点、0〜60）を合計1に正規化して返す。

    数値積分では盤内の確率合計が1未満（盤外分）にも、積分誤差で
    1超にもなりうる。
    - 合計 < 1: 残差は盤外＝0点に寄せる
    - 合計 > 1: まず0点分から超過分を差し引く。0点分で足りなければ
      全体を比例縮小する（負の確率を作らない）
    """
    row = np.array(row_probs, dtype=float, copy=True)
    row[row < 0] = 0.0
    total = float(np.sum(row))
    if total <= 0.0:
        raise ValueError("確率の合計が0以下です")
    if total < 1.0:
        row[0] += 1.0 - total
    elif total > 1.0:
        excess = total - 1.0
        if row[0] >= excess:
            row[0] -= excess
        else:
            row /= total
    return row


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("F", "W", "A") else 1 for ch in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    pad_len = max(0, width - _display_width(text))
    if align == "right":
        return " " * pad_len + text
    if align == "center":
        left = pad_len // 2
        right = pad_len - left
        return " " * left + text + " " * right
    return text + " " * pad_len
