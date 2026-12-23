"""共通モジュール: ボード定義・得点判定・着弾分布・期待値計算。

元のNotebook「ダーツ.ipynb」から共通処理を切り出したもの。
計算ロジック・パラメータは元のコードのまま。
"""
import math
import unicodedata
import numpy as np


# ボード定数（1/4インチ格子による半径計算 [mm]）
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


def center_of_triple(area):
    # area =, for example, BULL, S17_IN, T20, S18_OUT, D19
    
    BOARD_NUMBERS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

    if area == 'BULL':
        return (0.0, 0.0)
    elif area[0] == 'S' and area[-1] == 'N':
        r = (R[1] + R[2]) / 2
        n = int(area[1:].split('_')[0])
    elif area[0] == 'T':
        r = (R[2] + R[3]) / 2
        n = int(area[1:])
    elif area[0] == 'S' and area[-1] == 'T':
        r = (R[3] + R[4]) / 2
        n = int(area[1:].split('_')[0])
    elif area[0] == 'D':
        r = (R[4] + R[5]) / 2    
        n = int(area[1:])
        
    t = BOARD_NUMBERS.index(n) + 5
    target_x = -r * math.cos(t*math.pi/10)
    target_y = r * math.sin(t*math.pi/10)
    
    return target_x, target_y


def get_dart_score(x: float, y: float, separate_bull: bool = False) -> tuple[int, str]:
    """単一座標 (x, y) [mm] から得点とエリア名を返す"""
    r = math.hypot(x, y)

    if r < R[0]:
        return 50, "D-BULL"
    if r < R[1]:
        bull_score = 25 if separate_bull else 50
        return bull_score, "S-BULL"
    if r >= R[5]:
        return 0, "OUT"

    angle_rad = math.atan2(x, y)
    angle_deg = math.degrees(angle_rad) % 360.0
    sector_index = int((angle_deg + 9.0) % 360.0 // 18.0)
    number = BOARD_NUMBERS[sector_index]

    if r < R[2]:
        return number, f"S{number}_IN"
    elif r < R[3]:
        return number * 3, f"T{number}"
    elif r < R[4]:
        return number, f"S{number}_OUT"
    else:
        return number * 2, f"D{number}"


def calculate_simulation_scores(x_arr: np.ndarray, y_arr: np.ndarray, separate_bull: bool = False, sigma: float | None = None):
    """着弾座標の配列 (x_arr, y_arr) から全投分の得点配列、合計点、平均点を計算して出力する関数"""
    # get_dart_score の「スコア（第1戻り値）のみ」を取り出すベクトル化関数を作成
    score_func = np.vectorize(lambda x, y: get_dart_score(x, y, separate_bull)[0])
    area_func = np.vectorize(lambda x, y: get_dart_score(x, y, separate_bull)[1])

    # 1000個の座標に対して一括で得点とエリア名を取得
    scores = score_func(x_arr, y_arr)
    areas = area_func(x_arr, y_arr)

    # 統計量の計算
    total_score = np.sum(scores)
    mean_score = np.mean(scores)
    round_stats = mean_score * 3  # 1ラウンド(3本)あたりのスタッツ

    print("=" * 45)
    print(f"【 {len(scores)} 投 ダーツシミュレーション結果 】")
    print("=" * 45)
    print(f"試行回数 (N)       : {len(scores)} 本")
    if sigma is not None:
        print(f"手ブレ (σ)         : {sigma} mm")
    print(f"合計獲得ポイント   : {total_score} 点")
    print(f"1本あたりの平均点  : {mean_score:.2f} 点/本")
    print(f"1R(3本)スタッツ    : {round_stats:.2f} 点/ラウンド")
    print("-" * 45)
    #print("最初の 10 投のサンプル:")
    #for i in range(min(10, len(scores))):
    #    print(f"  {i+1:2d}本目: ({x_arr[i]:6.1f}, {y_arr[i]:6.1f}) [mm] -> {scores[i]:2d}点 ({areas[i]})")
    #print("=" * 45)

    return scores, areas


def get_dart_score_vectorized(x: np.ndarray, y: np.ndarray, separate_bull: bool = False) -> np.ndarray:
    r = np.hypot(x, y)
    scores = np.zeros_like(r, dtype=float)

    # 1. 各エリアのマスク（条件配列）を作成
    mask_inner_bull = r < R[0]
    mask_outer_bull = (r >= R[0]) & (r < R[1])
    mask_out_of_board = r >= R[5]
    mask_scoring_area = (r >= R[1]) & (r < R[5])

    # 2. ブルとアウトボードの得点設定
    scores[mask_inner_bull] = 50.0
    scores[mask_outer_bull] = 25.0 if separate_bull else 50.0
    scores[mask_out_of_board] = 0.0

    # 3. ナンバーエリア（シングル・ダブル・トリプル）の計算
    if np.any(mask_scoring_area):
        x_s = x[mask_scoring_area]
        y_s = y[mask_scoring_area]
        r_s = r[mask_scoring_area]

        # 角度計算（0〜360度）
        angle_rad = np.arctan2(x_s, y_s)
        angle_deg = np.degrees(angle_rad) % 360.0

        # セクターインデックスの計算（ナンバー配列に対応）
        sector_index = ((angle_deg + 9.0) % 360.0 // 18.0).astype(int)
        numbers = BOARD_NUMBERS[sector_index]

        # 各リング（シングル内・トリプル・シングル外・ダブル）の倍率判定
        is_single_inner = r_s < R[2]
        is_triple = (r_s >= R[2]) & (r_s < R[3])
        is_single_outer = (r_s >= R[3]) & (r_s < R[4])
        is_double = (r_s >= R[4]) & (r_s < R[5])

        # 倍率を適用してスコア配列に格納
        scores_s = np.zeros_like(r_s, dtype=float)
        scores_s[is_single_inner] = numbers[is_single_inner]
        scores_s[is_triple] = numbers[is_triple] * 3.0
        scores_s[is_single_outer] = numbers[is_single_outer]
        scores_s[is_double] = numbers[is_double] * 2.0

        scores[mask_scoring_area] = scores_s

    return scores


def classify_area(x: float, y: float, separate_bull: bool = False) -> str:
    r = math.hypot(x, y)
    if r < R[0]:
        return "D-BULL"
    if r < R[1]:
        return "S-BULL" if separate_bull else "BULL"
    if r >= R[5]:
        return "OUT"

    angle_deg = math.degrees(math.atan2(x, y)) % 360.0
    sector_index = int(((angle_deg + 9.0) % 360.0) // 18.0)
    num = int(BOARD_NUMBERS[sector_index])

    if r < R[2]:
        return f"S{num}_IN"
    if r < R[3]:
        return f"T{num}"
    if r < R[4]:
        return f"S{num}_OUT"
    return f"D{num}"


def calculate_expected_score_mc(
    target_x: float,
    target_y: float,
    sig: float,
    num_samples: int = 5000, ##### num_samples
    rng: np.random.Generator | None = None,
    separate_bull: bool = False,
) -> float:
    if rng is None:
        rng = np.random.default_rng()

    dx = rng.normal(0.0, sig, num_samples)
    dy = rng.normal(0.0, sig, num_samples)
    scores = get_dart_score_vectorized(target_x + dx, target_y + dy, separate_bull=separate_bull)
    return float(np.mean(scores))


def _build_polar_grid(r_steps_per_band: int = 30, theta_steps: int = 360):
    """ボード全面の極座標メッシュと面積要素・スコア配列を構築"""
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

    scores = np.zeros_like(RR, dtype=int)
    shifted_theta = (TT + np.pi / 20.0) % (2.0 * np.pi)
    sector_idx = (shifted_theta // (2.0 * np.pi / 20.0)).astype(int)
    base_num = np.array(BOARD_NUMBERS)[sector_idx]

    scores[RR <= R[1]] = 50
    m1 = (RR > R[1]) & (RR <= R[2])
    m2 = (RR > R[2]) & (RR <= R[3])
    m3 = (RR > R[3]) & (RR <= R[4])
    m4 = (RR > R[4]) & (RR <= R[5])

    scores[m1] = base_num[m1]
    scores[m2] = base_num[m2] * 3
    scores[m3] = base_num[m3]
    scores[m4] = base_num[m4] * 2

    return XX, YY, dA, scores


_XX, _YY, _DA, _SCORES = _build_polar_grid()


def expected_dart_score_aiming_bull(sigma: float) -> float:
    """
    中心 (0, 0) [BULL] を狙い、着弾誤差が N(0, sigma^2 I_2) に従うときの
    1投あたり期待得点 [点/本] を数値積分で算出する。
    """
    sigma = float(sigma)
    if sigma <= 1e-9:
        return 50.0
    dist_sq = _XX ** 2 + _YY ** 2
    pdf = (1.0 / (2.0 * np.pi * sigma ** 2)) * np.exp(-dist_sq / (2.0 * sigma ** 2))
    prob_grid = pdf * _DA
    return float(np.sum(prob_grid * _SCORES))


def expected_round_score_aiming_bull(sigma: float) -> float:
    """
    1ラウンド（3本）すべて BULL を狙ったときの期待スコア [点/ラウンド]
    （＝01スタッツ仮定値）
    """
    return 3.0 * expected_dart_score_aiming_bull(sigma)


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
) -> float | None:
    """
    「全投 BULL を狙ったときの 1ラウンド(3本)期待スコア = target_01_stats」
    となる標準偏差 σ [mm] を二分法で逆算する。
    """
    target = float(target_01_stats)
    if target <= 0.0:
        return None

    max_possible = expected_round_score_aiming_bull(sigma_min)
    min_possible = expected_round_score_aiming_bull(sigma_max)

    while min_possible > target and sigma_max < 2000.0:
        sigma_max *= 1.5
        min_possible = expected_round_score_aiming_bull(sigma_max)

    if target > max_possible or target < min_possible:
        return None

    low, high = sigma_min, sigma_max
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        val_mid = expected_round_score_aiming_bull(mid)
        if abs(val_mid - target) < tol or (high - low) < tol:
            return float(mid)
        if val_mid > target:
            low = mid
        else:
            high = mid

    return float(0.5 * (low + high))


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
