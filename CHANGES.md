# 変更内容（2026-12-23改善版）

対象: `darts.py` / `01_expected_score.ipynb` / `02_count_up.ipynb` /
`03_zero_one.ipynb`。新規: `test_darts.py`, `requirements.txt`, `README.md`。
数値積分の一般化は過去に実行時間で断念した経緯があるため採用せず、
共通乱数法（CRN）を全体に広げる方向で改善した。

## darts.py

- 得点判定の統一: `get_dart_score` / `classify_area` /
  `get_dart_score_vectorized` / 極座標グリッドで境界条件を統一
  （半径が境界値ちょうどなら外側の帯）。ブル表記は内側 `D-BULL` /
  外側 `S-BULL` に統一（旧 `classify_area` は separate_bull=False で
  外側を `BULL` と返していた）。`classify_area` は `get_dart_score` に委譲。
- `separate_bull` を全経路で有効化: 極座標グリッド、
  `expected_dart_score_aiming_bull`、`solve_sigma_from_bull_01_stats`、
  03のソルバーでも外側ブル25点として計算できる（既定は従来どおり50点）。
- `center_of_triple` → `center_of_area` に改名（旧名は後方互換エイリアス）。
  不正なエリア名（`S20`、`T21` など）は分かりやすい `ValueError`。
  内部の重複したナンバー配列定義も除去。
- 共通乱数法: `make_common_random_numbers` と
  `evaluate_expected_scores_mc`（複数狙い位置の一括評価、標準誤差付き）を追加。
  `calculate_expected_score_mc` は `common_random_numbers` と
  `return_se=True` を受け付ける（従来の呼び出しは互換）。
- 極座標グリッド構築を公開関数 `build_polar_grid` として共通化
  （03 Notebook内の重複実装を削除。得点はベクトル化判定で統一）。
  グリッドは必要時に構築・キャッシュし、import時の構築をやめた。
- `sigma_list_from_rating_stats()` を追加（レーティング2〜18のσ自動生成）。
- `normalize_score_probabilities()` を追加（確率行の合計を1に正規化。
  不足分は0点へ、超過分は0点から差し引き、足りなければ比例縮小）。
- `calculate_simulation_scores` はベクトル化判定を使う形に整理。

## 01_expected_score.ipynb

- importを各セルで必要なものだけに整理。乱数は `default_rng(1)` で固定。
  古いコメント（100個なのに「1000個」）を修正。
- 対応表セルのクリップボードコピーを既定オフ化（明示引数でのみ実行）。
- ヒートマップ: 全格子点を共通乱数（seed=42）で評価し、最大値に
  標準誤差を併記。格子間隔の計算式も実際の間隔に修正。
- σ別精密探索（第1・第2段階）も共通のCRNヘルパーを使う形に整理
  （seedは従来どおり42 / 1000）。

## 02_count_up.ipynb

- `SIGMA_LIST` の手書き丸め値を廃止し、`RATING_STATS_INPUTS` の
  01スタッツから `sigma_list_from_rating_stats()` で自動生成
  （レーティング2〜18。従来の丸め値との差は最大0.005mm未満）。
- 最適位置探索を全格子点・全σ共通の乱数（seed=42）で評価し、
  表とTSVに標準誤差の列を追加。クリップボードコピーは既定オフ。
- 格子間隔の計算式を修正。

## 03_zero_one.ipynb

- 極座標グリッド構築と得点判定を `darts.build_polar_grid` と共通化
  （Notebook内の重複実装 `_build_score_grid` 等を削除）。
  `separate_bull` 引数も追加。
- 確率行を `normalize_score_probabilities` で合計1に正規化
  （従来は合計>1の場合に未処理だった）。
- 2・3投目の最小化も1投目と同じく盤内（board_mask）に制限し、
  探索範囲の不一致を解消。
- 最適座標インデックスの変数名（x/y逆転）を修正（座標自体は従来も正しい）。

## 再現性・運用

- Notebookの出力を全てクリア（01: 約619KB→約33KB、02: 約214KB→約10KB）。
  方針は README.md に明記。
- `requirements.txt` を追加（numpy / matplotlib / ipywidgets、pyperclipは任意）。
- `test_darts.py` を追加（8件: スカラー/ベクトル/分類の一致、境界・ブル表記、
  エリア中心座標と不正入力、既知値、σ自動生成、CRNと標準誤差、
  確率正規化、03のDP小規模ケース）。pytestなしでも実行可能。

## 数値への影響

- 理論値（数値積分・解析式）は不変: σ=23.37mmでブル狙い65.01点/ラウンド、
  ブル率28.27%、σ逆算・対応表も従来どおり。
- 03のDP: σ=22mm・5mm格子で残り50点の最小期待投数は3.195投
  （従来の検証値3.202投とほぼ一致。差は確率正規化と探索範囲統一による
  0.01投未満）。残り1点1.801投、20点1.806投も従来どおり。
- モンテカルロ最大値は乱数の使い方変更で変わる。例:
  σ=91.26mmヒートマップ最大は13.63±0.13点（従来の保存出力13.736点）、
  σ=23.37mm・5000サンプルの最適はT19付近22.32±0.26点。
  ただし最大値の絶対値には標準誤差程度の上方バイアス（勝者の呪い）が
  残る。参考: 数値積分ではσ=23.37mmでブル中心21.67点、T19中心21.66点と
  ほぼ同点であり、MC最大値22.32点は過大評価を含む。
  CRNは点同士の比較を安定させるが、このバイアス自体は消さないため、
  Notebook内にも注意書きを入れた。

## 残課題

- ボード寸法の出典確定と、半径を引数化した感度分析（今回は未着手）。
- σ逆算の「全投ブル狙い」仮定の妥当性検証（研究上の論点）。
- 02の最適値に対する独立サンプルでの再評価（01第2段階方式）の導入検討。
- 03のDP結果をシミュレーションで検証するセルの追加検討。
