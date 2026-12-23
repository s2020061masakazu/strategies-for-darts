# Strategies for Darts（改善版 2026-12-23）

ソフトダーツの狙い位置戦略を、着弾誤差の2次元正規分布モデルで解析する
卒業研究用コード。共通処理は `darts.py`、テーマ別Notebookが3本ある。

- `01_expected_score.ipynb` — 着弾シミュレーション、レーティングとσの対応表、
  期待得点ヒートマップ、σ別最適狙い位置の精密探索
- `02_count_up.ipynb` — COUNT-UP戦略（レーティング別σの最適狙い位置）
- `03_zero_one.ipynb` — 01 GAMES戦略（期待投数最小化の動的計画法ヒートマップ）
- `test_darts.py` — 回帰テスト（`python test_darts.py` または pytest）
- `CHANGES.md` — 2026-12-23改善版の変更内容

## 実行環境

```bash
pip install -r requirements.txt
python test_darts.py
```

## 方針

- **Notebookの出力は保存しない**（実行結果・画像はコミット対象に含めない）。
  出力を埋め込むとファイルが数百KBに膨らみ、差分レビューができなくなるため。
  図は実行時にPNGとして保存される。発表用に図を残す場合はPNG側を管理する。
- **乱数はシード固定**し、モンテカルロ評価は共通乱数法（CRN）で全格子点を
  同じ乱数で評価する。期待値には標準誤差を併記する。
- **クリップボードへのコピーは既定オフ**。Excel貼り付け用TSVが欲しい場合は
  `copy_to_clipboard=True` を明示する（pyperclipが必要）。
- ボード半径は1/4インチ格子によるモデル値で、実機寸法との対応は未検証。
  寸法の出典確定と感度分析は今後の課題（`darts.py` の `R` 参照）。
