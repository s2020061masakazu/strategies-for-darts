"""darts.py とNotebook内ソルバーの回帰テスト。

pytest でも `python test_darts.py` でも実行できる。
"""
import ast
import json
import math
import pathlib

import numpy as np

import darts
from darts import (
    R,
    bull_rate_analytical,
    calculate_expected_score_mc,
    center_of_area,
    classify_area,
    evaluate_expected_scores_mc,
    expected_round_score_aiming_bull,
    get_dart_score,
    get_dart_score_vectorized,
    make_common_random_numbers,
    normalize_score_probabilities,
    sigma_list_from_rating_stats,
    solve_sigma_from_bull_01_stats,
)

HERE = pathlib.Path(__file__).parent


def test_scalar_vector_classify_consistency():
    rng = np.random.default_rng(0)
    xs = rng.uniform(-230, 230, 3000)
    ys = rng.uniform(-230, 230, 3000)
    # 境界上の点も混ぜる
    for r in R:
        xs = np.append(xs, [r, 0.0, -r, r / math.sqrt(2)])
        ys = np.append(ys, [0.0, r, 0.0, r / math.sqrt(2)])
    for separate in (False, True):
        vec = get_dart_score_vectorized(xs, ys, separate_bull=separate)
        for x, y, v in zip(xs, ys, vec):
            score, area = get_dart_score(float(x), float(y), separate_bull=separate)
            assert score == v, (x, y, separate, score, v)
            assert area == classify_area(float(x), float(y), separate_bull=separate)


def test_boundary_and_bull_naming():
    # 半径が境界値ちょうどなら外側の帯
    assert get_dart_score(R[0], 0) == (50, "S-BULL")
    assert get_dart_score(R[0], 0, separate_bull=True) == (25, "S-BULL")
    assert get_dart_score(0, 0) == (50, "D-BULL")
    assert get_dart_score(0, R[5]) == (0, "OUT")
    assert get_dart_score(0, R[2])[1] == "T20"      # トリプル内側境界
    assert get_dart_score(0, R[3])[1] == "S20_OUT"  # トリプル外側境界
    assert get_dart_score(0, R[4])[1] == "D20"
    # classify_area と表記が一致（旧版は separate_bull=False で "BULL" だった）
    assert classify_area(10.0, 0.0) == "S-BULL"
    assert classify_area(10.0, 0.0, separate_bull=True) == "S-BULL"


def test_center_of_area():
    assert center_of_area("BULL") == (0.0, 0.0)
    x, y = center_of_area("T20")
    assert abs(x) < 1e-9 and abs(y - (R[2] + R[3]) / 2) < 1e-9
    x, y = center_of_area("D3")  # 3は6時方向
    assert abs(x) < 1e-9 and abs(y + (R[4] + R[5]) / 2) < 1e-9
    for area in ["S17_IN", "S18_OUT", "T19", "D16"]:
        x, y = center_of_area(area)
        assert classify_area(x, y) == area
    # 旧名エイリアス
    assert darts.center_of_triple("T20") == center_of_area("T20")
    for bad in ["S20", "T20_IN", "X20", "T21", "BULL2", "", "20"]:
        try:
            center_of_area(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad!r} で ValueError が出なかった")


def test_known_values_bull():
    # σ=23.37mm（レーティング7相当）でブル狙い期待値は約65点/ラウンド
    assert abs(expected_round_score_aiming_bull(23.37) - 65.0) < 0.1
    # ブル率解析式: 1-exp(-R1^2/(2σ^2))
    expected = (1 - math.exp(-(R[1] ** 2) / (2 * 23.37 ** 2))) * 100
    assert abs(bull_rate_analytical(23.37) - expected) < 1e-12
    assert abs(bull_rate_analytical(23.37) - 28.3) < 0.1
    # σ逆算の往復
    sigma = solve_sigma_from_bull_01_stats(65.0)
    assert abs(sigma - 23.37) < 0.01
    assert abs(expected_round_score_aiming_bull(sigma) - 65.0) < 1e-4
    # separate_bull では外側ブル25点分だけ期待値が下がる
    assert expected_round_score_aiming_bull(23.37, separate_bull=True) < 65.0 - 10


def test_sigma_list_auto_generation():
    old_rounded = [91.26, 41.24, 32.95, 28.69, 25.69, 23.37, 21.49, 19.92,
                   18.57, 17.38, 16.33, 15.37, 14.17, 13.07, 12.05, 11.07, 10.09]
    sigmas = sigma_list_from_rating_stats()
    assert len(sigmas) == len(old_rounded) == 17  # レーティング2〜18
    for new, old in zip(sigmas, old_rounded):
        assert abs(new - old) < 0.01, (new, old)


def test_common_random_numbers_and_se():
    z = make_common_random_numbers(20000, seed=42)
    # 同じ共通乱数なら再現する
    a = calculate_expected_score_mc(0, 0, 23.37, common_random_numbers=z, return_se=True)
    b = calculate_expected_score_mc(0, 0, 23.37, common_random_numbers=z, return_se=True)
    assert a == b
    mean, se = a
    # 数値積分の理論値 65/3≈21.67 と標準誤差の数倍以内で一致
    assert abs(mean - expected_round_score_aiming_bull(23.37) / 3) < 4 * se
    assert 0 < se < 0.5
    # 一括評価と単点評価が一致する
    means, ses = evaluate_expected_scores_mc(
        np.array([0.0, 0.0]), np.array([0.0, 117.475]), 23.37,
        common_random_numbers=z,
    )
    assert abs(means[0] - mean) < 1e-12 and abs(ses[0] - se) < 1e-12
    # 従来の呼び出し（rng指定・戻り値float）も互換
    v = calculate_expected_score_mc(0, 0, 23.37, num_samples=1000,
                                    rng=np.random.default_rng(1))
    assert isinstance(v, float)


def test_normalize_score_probabilities():
    row = np.zeros(61); row[50] = 0.3; row[20] = 0.2  # 合計0.5 → 残差は0点へ
    out = normalize_score_probabilities(row)
    assert abs(out.sum() - 1) < 1e-12 and abs(out[0] - 0.5) < 1e-12
    row = np.zeros(61); row[0] = 0.1; row[50] = 0.95  # 合計1.05 → 0点から差し引く
    out = normalize_score_probabilities(row)
    assert abs(out.sum() - 1) < 1e-12 and abs(out[0] - 0.05) < 1e-12 and out[50] == 0.95
    row = np.zeros(61); row[50] = 1.0005  # 合計>1で0点分なし → 比例縮小
    out = normalize_score_probabilities(row)
    assert abs(out.sum() - 1) < 1e-12 and abs(out[50] - 1.0) < 1e-12
    assert np.all(out >= 0)


def _load_heatmap_class():
    """03 Notebook から DartsNotebookHeatmap クラスだけを取り出して実行する。"""
    nb = json.loads((HERE / "03_zero_one.ipynb").read_text())
    code = "".join(nb["cells"][2]["source"])
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DartsNotebookHeatmap":
            segment = ast.get_source_segment(code, node)
            namespace = {
                "np": np, "R": R,
                "build_polar_grid": darts.build_polar_grid,
                "normalize_score_probabilities": normalize_score_probabilities,
            }
            exec(segment, namespace)
            return namespace["DartsNotebookHeatmap"]
    raise AssertionError("DartsNotebookHeatmap が見つからない")


def test_zero_one_dp_small():
    cls = _load_heatmap_class()
    solver = cls(sigma=22.0, heatmap_step_mm=10.0)
    # 確率行は全格子点で合計1・非負
    sums = solver.prob_cube.sum(axis=2)
    assert np.allclose(sums, 1.0, atol=1e-9)
    assert np.all(solver.prob_cube >= 0)
    V, heatmaps = solver.compute_all_heatmaps(max_score=60)
    assert V[0] == 0
    # Vは単調ではない（50点はブルで上がれるため49点より小さい等）
    assert V[50] < V[49]
    assert 1.0 < V[1] < 3.0
    assert 2.5 < V[50] < 4.0  # 残り50点・σ=22 で約3.2投（従来値）
    # ヒートマップの最小値が V と一致（1投目も盤内制限）
    for s in (1, 20, 50, 60):
        assert abs(np.nanmin(heatmaps[s]) - V[s]) < 1e-6


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"全{len(tests)}件合格")
