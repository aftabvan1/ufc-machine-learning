import csv
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

BASE_DIR = "data"


def read_csv(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    rows: List[Dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            cleaned = {}
            for key, value in raw.items():
                if isinstance(value, str):
                    cleaned[key] = value.strip()
                else:
                    cleaned[key] = value
            rows.append(cleaned)
        fieldnames = reader.fieldnames or []
    return rows, fieldnames


def normalize_text(value: Optional[str]) -> str:
    if not value:
        return ""
    return " ".join(value.strip().split()).lower()


def find_col(columns: Iterable[str], aliases: Iterable[str]) -> Optional[str]:
    lookup = {c.lower(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lookup:
            return lookup[alias.lower()]
    return None


def require_col(columns: Iterable[str], aliases: Iterable[str], where: str) -> str:
    result = find_col(columns, aliases)
    if not result:
        raise KeyError(f"Missing required column {aliases} in {where}. Found: {list(columns)[:20]}")
    return result


def parse_int(value: Optional[str]) -> int:
    if value is None:
        return 0
    text = value.strip().replace(",", "")
    if not text or text in {"", "---", "--", "—", "-", "NULL"}:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def parse_landed_attempted(value: Optional[str]) -> Tuple[int, int]:
    if value is None:
        return (0, 0)
    text = value.replace(",", "").lower().strip()
    if not text or text in {"---", "--", "-", "—"}:
        return (0, 0)
    if "of" in text:
        parts = [p.strip() for p in text.split("of", 1)]
        if len(parts) == 2:
            return parse_int(parts[0]), parse_int(parts[1])
    return parse_int(text), 0


def to_seconds(value: Optional[str]) -> int:
    if value is None:
        return 0
    text = value.strip()
    if not text or text in {"---", "--", "-", "—"}:
        return 0
    if ":" in text:
        minute, second = text.split(":", 1)
        return parse_int(minute) * 60 + parse_int(second)
    return parse_int(text)


def pct(landed: int, attempted: int) -> float:
    if attempted == 0:
        return 0.0
    return round((landed / attempted) * 100.0, 2)


def split_bout(bout: str) -> Tuple[str, str]:
    if not bout:
        return ("", "")
    parts = re.split(r"\s+vs\.\s+", bout.strip(), flags=re.IGNORECASE)
    if len(parts) >= 2:
        return parts[0].strip(), parts[1].strip()
    return bout.strip(), ""


def parse_outcome(raw: str) -> Tuple[str, str]:
    if not raw:
        return ("", "")
    tokens = [token.strip().upper() for token in raw.replace("\\", "/").split("/") if token.strip()]
    if len(tokens) >= 2:
        return normalize_result(tokens[0]), normalize_result(tokens[1])
    if tokens:
        status = normalize_result(tokens[0])
        return (status, "")
    return ("", "")


def normalize_result(token: str) -> str:
    mapping = {
        "W": "W",
        "WIN": "W",
        "L": "L",
        "LOSS": "L",
        "D": "D",
        "DRAW": "D",
        "NC": "NC",
        "NO CONTEST": "NC",
    }
    return mapping.get(token.upper(), token.upper())


def choose_winner(fighter_one: str, fighter_two: str, result_one: str, result_two: str) -> str:
    if result_one == "W" and result_two in {"L", "", "NC"}:
        return fighter_one
    if result_two == "W" and result_one in {"L", "", "NC"}:
        return fighter_two
    return ""


def new_stat_bucket() -> Dict[str, float]:
    return {
        "fighter_name": "",
        "kd": 0,
        "sig_str_landed": 0,
        "sig_str_attempted": 0,
        "total_str_landed": 0,
        "total_str_attempted": 0,
        "td_landed": 0,
        "td_attempted": 0,
        "sub_att": 0,
        "reversals": 0,
        "ctrl_seconds": 0,
        "head_landed": 0,
        "head_attempted": 0,
        "body_landed": 0,
        "body_attempted": 0,
        "leg_landed": 0,
        "leg_attempted": 0,
        "distance_landed": 0,
        "distance_attempted": 0,
        "clinch_landed": 0,
        "clinch_attempted": 0,
        "ground_landed": 0,
        "ground_attempted": 0,
    }


def aggregate_stats(
    rows: Iterable[Dict[str, str]],
    event_col: str,
    bout_col: str,
    fighter_col: str,
    fight_lookup: Dict[Tuple[str, str], str],
    kd_col: Optional[str],
    sig_col: Optional[str],
    total_col: Optional[str],
    td_col: Optional[str],
    sub_col: Optional[str],
    rev_col: Optional[str],
    ctrl_col: Optional[str],
    head_col: Optional[str],
    body_col: Optional[str],
    leg_col: Optional[str],
    distance_col: Optional[str],
    clinch_col: Optional[str],
    ground_col: Optional[str],
) -> Dict[Tuple[str, str], Dict[str, float]]:
    buckets: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(new_stat_bucket)
    for row in rows:
        event_key = normalize_text(row.get(event_col, ""))
        bout_key = normalize_text(row.get(bout_col, ""))
        fighter_name = row.get(fighter_col, "").strip()
        if not fighter_name:
            continue
        fight_url = fight_lookup.get((event_key, bout_key))
        if not fight_url:
            continue
        key = (fight_url, normalize_text(fighter_name))
        bucket = buckets[key]
        if not bucket["fighter_name"]:
            bucket["fighter_name"] = fighter_name
        if kd_col:
            bucket["kd"] += parse_int(row.get(kd_col))
        if sig_col:
            landed, attempted = parse_landed_attempted(row.get(sig_col))
            bucket["sig_str_landed"] += landed
            bucket["sig_str_attempted"] += attempted
        if total_col:
            landed, attempted = parse_landed_attempted(row.get(total_col))
            bucket["total_str_landed"] += landed
            bucket["total_str_attempted"] += attempted
        if td_col:
            landed, attempted = parse_landed_attempted(row.get(td_col))
            bucket["td_landed"] += landed
            bucket["td_attempted"] += attempted
        if sub_col:
            bucket["sub_att"] += parse_int(row.get(sub_col))
        if rev_col:
            bucket["reversals"] += parse_int(row.get(rev_col))
        if ctrl_col:
            bucket["ctrl_seconds"] += to_seconds(row.get(ctrl_col))
        if head_col:
            landed, attempted = parse_landed_attempted(row.get(head_col))
            bucket["head_landed"] += landed
            bucket["head_attempted"] += attempted
        if body_col:
            landed, attempted = parse_landed_attempted(row.get(body_col))
            bucket["body_landed"] += landed
            bucket["body_attempted"] += attempted
        if leg_col:
            landed, attempted = parse_landed_attempted(row.get(leg_col))
            bucket["leg_landed"] += landed
            bucket["leg_attempted"] += attempted
        if distance_col:
            landed, attempted = parse_landed_attempted(row.get(distance_col))
            bucket["distance_landed"] += landed
            bucket["distance_attempted"] += attempted
        if clinch_col:
            landed, attempted = parse_landed_attempted(row.get(clinch_col))
            bucket["clinch_landed"] += landed
            bucket["clinch_attempted"] += attempted
        if ground_col:
            landed, attempted = parse_landed_attempted(row.get(ground_col))
            bucket["ground_landed"] += landed
            bucket["ground_attempted"] += attempted
    return buckets


FIGHTER_COLUMNS = [
    "name",
    "result",
    "url",
    "kd",
    "sig_str_landed",
    "sig_str_attempted",
    "sig_str_pct",
    "total_str_landed",
    "total_str_attempted",
    "total_str_pct",
    "td_landed",
    "td_attempted",
    "td_pct",
    "sub_att",
    "reversals",
    "ctrl_seconds",
    "head_landed",
    "head_attempted",
    "body_landed",
    "body_attempted",
    "leg_landed",
    "leg_attempted",
    "distance_landed",
    "distance_attempted",
    "clinch_landed",
    "clinch_attempted",
    "ground_landed",
    "ground_attempted",
    "height",
    "weight",
    "reach",
    "stance",
    "dob",
    "first_name",
    "last_name",
    "nickname",
]

FIGHTER_NUMERIC = {
    "kd",
    "sig_str_landed",
    "sig_str_attempted",
    "sig_str_pct",
    "total_str_landed",
    "total_str_attempted",
    "total_str_pct",
    "td_landed",
    "td_attempted",
    "td_pct",
    "sub_att",
    "reversals",
    "ctrl_seconds",
    "head_landed",
    "head_attempted",
    "body_landed",
    "body_attempted",
    "leg_landed",
    "leg_attempted",
    "distance_landed",
    "distance_attempted",
    "clinch_landed",
    "clinch_attempted",
    "ground_landed",
    "ground_attempted",
}


def format_fighter_record(
    prefix: str,
    name: str,
    result: str,
    stats: Optional[Dict[str, float]],
    tott_row: Optional[Dict[str, str]],
    detail_row: Optional[Dict[str, str]],
    tott_cols: Dict[str, Optional[str]],
    detail_cols: Dict[str, Optional[str]],
) -> Dict[str, object]:
    record: Dict[str, object] = {}
    for col in FIGHTER_COLUMNS:
        default: object = 0 if col in FIGHTER_NUMERIC else ""
        record[f"{prefix}_{col}"] = default
    record[f"{prefix}_name"] = name
    record[f"{prefix}_result"] = result
    if stats:
        record[f"{prefix}_kd"] = int(stats["kd"])
        record[f"{prefix}_sig_str_landed"] = int(stats["sig_str_landed"])
        record[f"{prefix}_sig_str_attempted"] = int(stats["sig_str_attempted"])
        record[f"{prefix}_sig_str_pct"] = pct(int(stats["sig_str_landed"]), int(stats["sig_str_attempted"]))
        record[f"{prefix}_total_str_landed"] = int(stats["total_str_landed"])
        record[f"{prefix}_total_str_attempted"] = int(stats["total_str_attempted"])
        record[f"{prefix}_total_str_pct"] = pct(int(stats["total_str_landed"]), int(stats["total_str_attempted"]))
        record[f"{prefix}_td_landed"] = int(stats["td_landed"])
        record[f"{prefix}_td_attempted"] = int(stats["td_attempted"])
        record[f"{prefix}_td_pct"] = pct(int(stats["td_landed"]), int(stats["td_attempted"]))
        record[f"{prefix}_sub_att"] = int(stats["sub_att"])
        record[f"{prefix}_reversals"] = int(stats["reversals"])
        record[f"{prefix}_ctrl_seconds"] = int(stats["ctrl_seconds"])
        record[f"{prefix}_head_landed"] = int(stats["head_landed"])
        record[f"{prefix}_head_attempted"] = int(stats["head_attempted"])
        record[f"{prefix}_body_landed"] = int(stats["body_landed"])
        record[f"{prefix}_body_attempted"] = int(stats["body_attempted"])
        record[f"{prefix}_leg_landed"] = int(stats["leg_landed"])
        record[f"{prefix}_leg_attempted"] = int(stats["leg_attempted"])
        record[f"{prefix}_distance_landed"] = int(stats["distance_landed"])
        record[f"{prefix}_distance_attempted"] = int(stats["distance_attempted"])
        record[f"{prefix}_clinch_landed"] = int(stats["clinch_landed"])
        record[f"{prefix}_clinch_attempted"] = int(stats["clinch_attempted"])
        record[f"{prefix}_ground_landed"] = int(stats["ground_landed"])
        record[f"{prefix}_ground_attempted"] = int(stats["ground_attempted"])
    fighter_url = ""
    if tott_row:
        fighter_url = tott_row.get(tott_cols["url"], "").strip() if tott_cols["url"] else ""
        if tott_cols["height"]:
            record[f"{prefix}_height"] = tott_row.get(tott_cols["height"], "")
        if tott_cols["weight"]:
            record[f"{prefix}_weight"] = tott_row.get(tott_cols["weight"], "")
        if tott_cols["reach"]:
            record[f"{prefix}_reach"] = tott_row.get(tott_cols["reach"], "")
        if tott_cols["stance"]:
            record[f"{prefix}_stance"] = tott_row.get(tott_cols["stance"], "")
        if tott_cols["dob"]:
            record[f"{prefix}_dob"] = tott_row.get(tott_cols["dob"], "")
    record[f"{prefix}_url"] = fighter_url
    if detail_row:
        if detail_cols["first"]:
            record[f"{prefix}_first_name"] = detail_row.get(detail_cols["first"], "")
        if detail_cols["last"]:
            record[f"{prefix}_last_name"] = detail_row.get(detail_cols["last"], "")
        if detail_cols["nickname"]:
            record[f"{prefix}_nickname"] = detail_row.get(detail_cols["nickname"], "")
    return record


def main() -> None:
    fight_stats_path = os.path.join(BASE_DIR, "ufc_fight_stats.csv")
    fight_results_path = os.path.join(BASE_DIR, "ufc_fight_results.csv")
    fight_details_path = os.path.join(BASE_DIR, "ufc_fight_details.csv")
    fighter_tott_path = os.path.join(BASE_DIR, "ufc_fighter_tott.csv")
    fighter_details_path = os.path.join(BASE_DIR, "ufc_fighter_details.csv")
    output_path = os.path.join(BASE_DIR, "ufc_combined.csv")

    fight_stats_rows, fight_stats_cols = read_csv(fight_stats_path)
    fight_results_rows, fight_results_cols = read_csv(fight_results_path)
    fight_details_rows, fight_details_cols = read_csv(fight_details_path)
    fighter_tott_rows, fighter_tott_cols = read_csv(fighter_tott_path)
    fighter_details_rows, fighter_details_cols = read_csv(fighter_details_path)

    fs_event_col = require_col(fight_stats_cols, ["event"], "fight_stats")
    fs_bout_col = require_col(fight_stats_cols, ["bout", "fight"], "fight_stats")
    fs_fighter_col = require_col(fight_stats_cols, ["fighter"], "fight_stats")
    fs_kd_col = find_col(fight_stats_cols, ["kd"])
    fs_sig_col = find_col(fight_stats_cols, ["sig.str.", "significant strikes"])
    fs_total_col = find_col(fight_stats_cols, ["total str.", "total strikes"])
    fs_td_col = find_col(fight_stats_cols, ["td", "takedowns"])
    fs_sub_col = find_col(fight_stats_cols, ["sub.att", "submission attempts"])
    fs_rev_col = find_col(fight_stats_cols, ["rev.", "reversals"])
    fs_ctrl_col = find_col(fight_stats_cols, ["ctrl", "control"])
    fs_head_col = find_col(fight_stats_cols, ["head"])
    fs_body_col = find_col(fight_stats_cols, ["body"])
    fs_leg_col = find_col(fight_stats_cols, ["leg"])
    fs_distance_col = find_col(fight_stats_cols, ["distance"])
    fs_clinch_col = find_col(fight_stats_cols, ["clinch"])
    fs_ground_col = find_col(fight_stats_cols, ["ground"])

    fd_event_col = require_col(fight_details_cols, ["event"], "fight_details")
    fd_bout_col = require_col(fight_details_cols, ["bout"], "fight_details")
    fd_url_col = require_col(fight_details_cols, ["url", "fight_url"], "fight_details")

    fr_url_col = require_col(fight_results_cols, ["url", "source_url", "fight_url"], "fight_results")
    fr_event_col = require_col(fight_results_cols, ["event"], "fight_results")
    fr_bout_col = require_col(fight_results_cols, ["bout"], "fight_results")
    fr_outcome_col = find_col(fight_results_cols, ["outcome", "result"])
    fr_weight_col = find_col(fight_results_cols, ["weightclass", "weight class"])
    fr_method_col = find_col(fight_results_cols, ["method", "win_method"])
    fr_round_col = find_col(fight_results_cols, ["round"])
    fr_time_col = find_col(fight_results_cols, ["time"])
    fr_time_format_col = find_col(fight_results_cols, ["time format", "timeformat"])
    fr_ref_col = find_col(fight_results_cols, ["referee"])
    fr_details_col = find_col(fight_results_cols, ["details", "judges"])

    tott_fighter_col = require_col(fighter_tott_cols, ["fighter", "name"], "fighter_tott")
    tott_height_col = find_col(fighter_tott_cols, ["height"])
    tott_weight_col = find_col(fighter_tott_cols, ["weight"])
    tott_reach_col = find_col(fighter_tott_cols, ["reach"])
    tott_stance_col = find_col(fighter_tott_cols, ["stance"])
    tott_dob_col = find_col(fighter_tott_cols, ["dob", "date of birth"])
    tott_url_col = find_col(fighter_tott_cols, ["url"])

    detail_first_col = find_col(fighter_details_cols, ["first", "first_name"])
    detail_last_col = find_col(fighter_details_cols, ["last", "last_name"])
    detail_nick_col = find_col(fighter_details_cols, ["nickname"])
    detail_url_col = find_col(fighter_details_cols, ["url"])

    detail_lookup = {
        row.get(detail_url_col, "").strip(): row for row in fighter_details_rows if detail_url_col
    }

    fight_lookup = {
        (normalize_text(row.get(fd_event_col, "")), normalize_text(row.get(fd_bout_col, ""))): row.get(fd_url_col, "").strip()
        for row in fight_details_rows
        if row.get(fd_url_col, "").strip()
    }

    stats_lookup = aggregate_stats(
        rows=fight_stats_rows,
        event_col=fs_event_col,
        bout_col=fs_bout_col,
        fighter_col=fs_fighter_col,
        fight_lookup=fight_lookup,
        kd_col=fs_kd_col,
        sig_col=fs_sig_col,
        total_col=fs_total_col,
        td_col=fs_td_col,
        sub_col=fs_sub_col,
        rev_col=fs_rev_col,
        ctrl_col=fs_ctrl_col,
        head_col=fs_head_col,
        body_col=fs_body_col,
        leg_col=fs_leg_col,
        distance_col=fs_distance_col,
        clinch_col=fs_clinch_col,
        ground_col=fs_ground_col,
    )

    tott_lookup = {
        normalize_text(row.get(tott_fighter_col, "")): row for row in fighter_tott_rows if row.get(tott_fighter_col)
    }

    tott_cols = {
        "height": tott_height_col,
        "weight": tott_weight_col,
        "reach": tott_reach_col,
        "stance": tott_stance_col,
        "dob": tott_dob_col,
        "url": tott_url_col,
    }
    detail_cols = {
        "first": detail_first_col,
        "last": detail_last_col,
        "nickname": detail_nick_col,
        "url": detail_url_col,
    }

    base_columns = [
        "fight_url",
        "event",
        "bout",
        "weightclass",
        "method",
        "ending_round",
        "ending_time",
        "time_format",
        "referee",
        "details",
        "winner",
    ]

    fieldnames = list(base_columns)
    fieldnames += [f"fighter1_{col}" for col in FIGHTER_COLUMNS]
    fieldnames += [f"fighter2_{col}" for col in FIGHTER_COLUMNS]

    combined_rows: List[Dict[str, object]] = []
    for fight in fight_results_rows:
        fight_url = fight.get(fr_url_col, "").strip()
        if not fight_url:
            continue
        bout = fight.get(fr_bout_col, "").strip()
        fighter_one, fighter_two = split_bout(bout)
        key_one = (fight_url, normalize_text(fighter_one))
        key_two = (fight_url, normalize_text(fighter_two))
        stats_one = stats_lookup.get(key_one)
        stats_two = stats_lookup.get(key_two)
        tott_one = tott_lookup.get(normalize_text(fighter_one))
        tott_two = tott_lookup.get(normalize_text(fighter_two))
        detail_one = None
        detail_two = None
        if tott_one and tott_cols["url"]:
            detail_one = detail_lookup.get(tott_one.get(tott_cols["url"], "").strip())
        if tott_two and tott_cols["url"]:
            detail_two = detail_lookup.get(tott_two.get(tott_cols["url"], "").strip())
        result_one, result_two = parse_outcome(fight.get(fr_outcome_col, "") if fr_outcome_col else "")
        winner = choose_winner(fighter_one, fighter_two, result_one, result_two)
        record: Dict[str, object] = {
            "fight_url": fight_url,
            "event": fight.get(fr_event_col, "").strip(),
            "bout": bout,
            "weightclass": fight.get(fr_weight_col, "").strip() if fr_weight_col else "",
            "method": fight.get(fr_method_col, "").strip() if fr_method_col else "",
            "ending_round": fight.get(fr_round_col, "").strip() if fr_round_col else "",
            "ending_time": fight.get(fr_time_col, "").strip() if fr_time_col else "",
            "time_format": fight.get(fr_time_format_col, "").strip() if fr_time_format_col else "",
            "referee": fight.get(fr_ref_col, "").strip() if fr_ref_col else "",
            "details": fight.get(fr_details_col, "").strip() if fr_details_col else "",
            "winner": winner,
        }
        record.update(
            format_fighter_record(
                prefix="fighter1",
                name=fighter_one,
                result=result_one,
                stats=stats_one,
                tott_row=tott_one,
                detail_row=detail_one,
                tott_cols=tott_cols,
                detail_cols=detail_cols,
            )
        )
        record.update(
            format_fighter_record(
                prefix="fighter2",
                name=fighter_two,
                result=result_two,
                stats=stats_two,
                tott_row=tott_two,
                detail_row=detail_two,
                tott_cols=tott_cols,
                detail_cols=detail_cols,
            )
        )
        combined_rows.append(record)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in combined_rows:
            writer.writerow(row)

    print(f"✅ Saved {output_path} (rows={len(combined_rows)})")


if __name__ == "__main__":
    main()
