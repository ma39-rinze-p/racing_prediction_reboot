"""文字化けで取得できなかった・文字化けしたまま保存されたレースの取り直し.

以前の取得処理 (scrape_shutuba.polite_get) は, ページの文字コードを中身から推定していたため, まれに推定が外れ
(UTF-8 のページを mac_latin2 などと推定), 日本語が文字化けした. その結果,
    - 競走成績ページの見出し (「日付」など) が読めずにエラーになり, そのレースは保存されなかった
    - 血統ページは文字化けした馬名のまま保存された (例: 父「アメリカンファラオ」が "гӮўгғЎгғӘгӮ«…")
今は宣言された文字コードで読むので起きない. この モジュールで, 影響を受けたレースだけを見つけて取り直す.

使用例 (notebooks/extract_racing_data.ipynb):
    >>> from racing_prediction.data.repair import find_broken_races, repair_races
    >>> broken = find_broken_races(venues, "2024-01-01", "2026-11-28", range(1, 13))   # 調べるだけ (アクセスしない)
    >>> report = repair_races(venues, "2024-01-01", "2026-11-28", range(1, 13))       # 取り直す

対象のレース:
    - 未保存: レース一覧にあるのに CSV がないレース (文字化けで取得に失敗したもの. 中止などで取得できないレースも含まれる)
    - 文字化け: 保存済みの CSV に文字化けした文字列があるレース (馬名・騎手・血統など)
    取り直す前に, 文字化けした戦績・血統の保存データ (data/raw/horse_results, data/raw/horse_pedigree) を消す
    (消さないと, 取り直しても保存データの文字化けを使ってしまう).
"""

from __future__ import annotations

import json
import re
import traceback
from pathlib import Path

import pandas as pd

from racing_prediction.data import scrape_horse_pedigree
from racing_prediction.data.cache import cache_dir
from racing_prediction.data.make_dataset import build_race_table, race_csv_path, save_csv
from racing_prediction.data.race_list import find_race_ids, venue_name_from_race_id

_JAPANESE = re.compile("[぀-ヿ一-鿿]")
# 日本語・ASCII・全角以外の文字 (文字化けの候補. これを含まない文字列は調べない)
_SUSPICIOUS = re.compile("[^\x00-\x7f\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]")
# 文字コードの推定は外れ方が決まっていない (mac_latin2, ptcp154 (カザフ語) など) ため,
# Python にある 1 バイトの文字コードを全部試す
_WRONG_ENCODINGS = [
    "latin_1", *[f"iso8859_{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16)],
    *[f"cp{i}" for i in (1250, 1251, 1252, 1253, 1254, 1255, 1256, 1257, 1258, 437, 720, 737, 775, 850, 852, 855, 856,
                         857, 858, 860, 861, 862, 863, 864, 865, 866, 869, 874, 1006, 1125)],
    "koi8_r", "koi8_u", "koi8_t", "kz1048", "ptcp154", "tis_620", "hp_roman8",
    "mac_roman", "mac_latin2", "mac_cyrillic", "mac_greek", "mac_iceland", "mac_turkish", "mac_croatian",
    "mac_romanian", "mac_arabic", "mac_farsi",
]


def unmojibake(text) -> str | None:
    """text が文字化け (UTF-8 の日本語を別の文字コードで読んだもの) なら, 元の日本語を返す. そうでなければ None.

    文字コードを戻して UTF-8 として読み直すと日本語になるものだけを文字化けとみなす
    (外国の馬名の "é" や記号の "×" などは文字化けにしない).
    """
    if not isinstance(text, str) or not _SUSPICIOUS.search(text) or _JAPANESE.search(text):
        return None
    for enc in _WRONG_ENCODINGS:
        try:
            fixed = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if _JAPANESE.search(fixed):
            return fixed
    return None


def _has_mojibake(values) -> bool:
    return any(unmojibake(v) is not None for v in values)


def _csv_has_mojibake(path: Path) -> bool:
    """CSV のどこかのセルが文字化けしているか (日本語・ASCII 以外の文字を含むセルだけ調べる)."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    if not _SUSPICIOUS.search(text):
        return False
    return _has_mojibake(cell for line in text.splitlines() for cell in line.split(",") if _SUSPICIOUS.search(cell))


def find_broken_caches() -> dict[str, list[Path]]:
    """文字化けした戦績・血統の保存データ (data/raw/horse_results/*.csv, data/raw/horse_pedigree/*.json)."""
    broken = {"horse_results": [], "horse_pedigree": []}
    for path in sorted(cache_dir("horse_results").glob("*.csv")):
        if _csv_has_mojibake(path):
            broken["horse_results"].append(path)
    for path in sorted(cache_dir("horse_pedigree").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and _has_mojibake(v for v in data.values() if isinstance(v, str)):
            broken["horse_pedigree"].append(path)
    return broken


def find_broken_races(
    venues,
    start_date,
    end_date,
    race_numbers=range(1, 13),
    output_dir: str | Path = "data/processed/races",
) -> pd.DataFrame:
    """取り直しが必要なレースを調べる (保存済みのレース一覧を使うので, 一覧が保存済みならアクセスしない).

    Returns:
        date, race_id, path, reason ("未保存" / "文字化け") の DataFrame
    """
    rows = []
    for date, race_id in find_race_ids(venues, start_date, end_date, race_numbers):
        path = race_csv_path(output_dir, venue_name_from_race_id(race_id), date, race_id)
        if not path.exists():
            rows.append({"date": date, "race_id": race_id, "path": path, "reason": "未保存"})
        elif _csv_has_mojibake(path):
            rows.append({"date": date, "race_id": race_id, "path": path, "reason": "文字化け"})
    return pd.DataFrame(rows, columns=["date", "race_id", "path", "reason"])


def repair_races(
    venues,
    start_date,
    end_date,
    race_numbers=range(1, 13),
    output_dir: str | Path = "data/processed/races",
    dry_run: bool = False,
) -> pd.DataFrame:
    """文字化けで取得できなかった (未保存) ・文字化けしたまま保存されたレースだけを取り直して保存する.

    1. 文字化けした戦績・血統の保存データを消す (次の取得で取り直される)
    2. find_broken_races のレースを build_race_table で取り直し, CSV に保存する (文字化けした CSV は上書き)
    dry_run=True なら, 対象を表示するだけで何も消さず, 取得もしない.

    Returns:
        date, race_id, reason, result ("保存しました" / "取得できませんでした: エラー") の DataFrame
    """
    caches = find_broken_caches()
    print(f"文字化けした保存データ: 戦績 {len(caches['horse_results'])} 頭 / 血統 {len(caches['horse_pedigree'])} 頭")
    broken = find_broken_races(venues, start_date, end_date, race_numbers, output_dir)
    print(f"取り直すレース: {len(broken)} 件 ({broken['reason'].value_counts().to_dict() if len(broken) else {}})")
    if dry_run:
        return broken.assign(result="(dry_run)")

    for paths in caches.values():
        for path in paths:
            path.unlink(missing_ok=True)
    scrape_horse_pedigree._memory.clear()  # 実行中に読み込んだ血統 (文字化けしたものも含む) を捨てる

    results = []
    for i, r in enumerate(broken.itertuples(), start=1):
        label = f"[{i}/{len(broken)}] {pd.Timestamp(r.date).date()} race_id={r.race_id} ({r.reason})"
        try:
            table = build_race_table(r.race_id)
            if _has_mojibake(pd.unique(table.astype(str).to_numpy().ravel())):
                raise ValueError("取り直しても文字化けした文字列があります")
            save_csv(table, r.path)
            print(f"{label}: {len(table)} 頭分を保存 -> {r.path}")
            results.append("保存しました")
        except Exception as e:  # noqa: BLE001 - 1 レース失敗しても次へ進む
            print(f"{label}: 取得できませんでした ({type(e).__name__}: {e})")
            traceback.print_exc()
            results.append(f"取得できませんでした: {type(e).__name__}: {e}")
    report = broken.assign(result=results)
    ok = report["result"].eq("保存しました").sum()
    print(f"保存 {ok} 件 / 取得できなかった {len(report) - ok} 件")
    return report
