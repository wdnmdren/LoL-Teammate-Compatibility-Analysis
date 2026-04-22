import os
import json
import time
import random
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Set

import requests
import pandas as pd
from requests.exceptions import ConnectionError, Timeout, ChunkedEncodingError

from config import *

HEADERS = {"X-Riot-Token": "RGAPI-0a84fd53-541d-48b0-b526-836ce069deab"}


# =========================
# Utils
# =========================
def unix_days_ago(days: int) -> int:
    return int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())


def sleep_jitter(mult: float = 1.0):
    time.sleep(max(0.0, BASE_SLEEP * mult + random.random() * JITTER))


class RetryableHTTP(RuntimeError):
    pass


def robust_get_json(session: requests.Session, url: str, params=None, max_retries: int = 10):
    backoff = 0.6
    for attempt in range(max_retries):
        try:
            r = session.get(url, headers=HEADERS, params=params, timeout=30)

            if r.status_code == 200:
                sleep_jitter()
                return r.json()

            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                wait_sec = float(retry_after) if retry_after else 1.5
                print(f"[429] sleep {wait_sec:.2f}s")
                time.sleep(wait_sec)
                continue

            if 500 <= r.status_code < 600:
                time.sleep(backoff)
                backoff = min(12, backoff * 1.6)
                continue

            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")

        except (ConnectionError, Timeout, ChunkedEncodingError) as e:
            time.sleep(backoff)
            backoff = min(15, backoff * 1.7)
            if attempt == max_retries - 1:
                raise RetryableHTTP(str(e))
            session = requests.Session()

    raise RetryableHTTP("max retries exceeded")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def append_csv(rows: List[Dict[str, Any]], path: str):
    if not rows:
        return
    df = pd.DataFrame(rows)
    write_header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=write_header, index=False)


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def load_text_set(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return set(x.strip() for x in f if x.strip())


def append_text_lines(path: str, items: List[str]):
    if not items:
        return
    with open(path, "a", encoding="utf-8") as f:
        for x in items:
            f.write(str(x) + "\n")


# =========================
# Riot API: Match
# =========================
def recent_ranked_match_ids(
    session: requests.Session,
    puuid: str,
    start_time_unix: int,
    max_matches: int = 200,
    page_size: int = 100,
) -> List[str]:
    """
    只抓排位（通常 Solo/Duo = 420）
    """
    all_ids = []
    start = 0

    while start < max_matches:
        count = min(page_size, max_matches - start)
        url = f"https://{REGION_ROUTING}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids"
        params = {
            "queue": RANKED_QUEUE_ID,       # 420
            "startTime": start_time_unix,   # 近60天
            "start": start,
            "count": count,
        }

        mids = robust_get_json(session, url, params=params) or []
        if not mids:
            break

        all_ids.extend(mids)

        if len(mids) < count:
            break

        start += count

    return all_ids


def fetch_match_detail(session: requests.Session, match_id: str) -> Dict[str, Any]:
    url = f"https://{REGION_ROUTING}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    return robust_get_json(session, url)


# =========================
# Riot API: Player Profile / Rank
# =========================
def fetch_summoner_by_puuid(session: requests.Session, puuid: str) -> Dict[str, Any]:
    """
    返回 summoner-v4 数据，主要用到：
    - id (encryptedSummonerId)
    - summonerLevel
    """
    url = f"https://{PLATFORM_ROUTING}.api.riotgames.com/lol/summoner/v4/summoners/by-puuid/{puuid}"
    return robust_get_json(session, url)


def fetch_league_entries_by_summoner(session: requests.Session, summoner_id: str) -> List[Dict[str, Any]]:
    """
    返回 league-v4 entries
    """
    url = f"https://{PLATFORM_ROUTING}.api.riotgames.com/lol/league/v4/entries/by-summoner/{summoner_id}"
    return robust_get_json(session, url) or []


def choose_ranked_entry(entries: List[Dict[str, Any]], preferred_queue="RANKED_SOLO_5x5") -> Dict[str, Any]:
    """
    优先取单排数据；如果没有，再退回第一条；如果没有排位，返回空字典
    """
    if not entries:
        return {}

    for e in entries:
        if e.get("queueType") == preferred_queue:
            return e

    return entries[0]


def fetch_player_profile_and_rank(session: requests.Session, puuid: str) -> Dict[str, Any]:
    """
    获取玩家等级 + 当前段位
    """
    summ = fetch_summoner_by_puuid(session, puuid)
    summoner_id = summ.get("id")
    summoner_level = summ.get("summonerLevel")

    tier = None
    rank = None
    league_points = None
    wins = None
    losses = None
    winrate_ranked = None
    queue_type = None

    if summoner_id:
        entries = fetch_league_entries_by_summoner(session, summoner_id)
        best = choose_ranked_entry(entries, preferred_queue="RANKED_SOLO_5x5")

        if best:
            tier = best.get("tier")
            rank = best.get("rank")
            league_points = best.get("leaguePoints")
            wins = best.get("wins")
            losses = best.get("losses")
            queue_type = best.get("queueType")

            total = (wins or 0) + (losses or 0)
            if total > 0:
                winrate_ranked = (wins or 0) / total

    return {
        "puuid": puuid,
        "summonerId": summoner_id,
        "summonerLevel": summoner_level,
        "queueType": queue_type,
        "tier": tier,
        "rank": rank,
        "leaguePoints": league_points,
        "wins": wins,
        "losses": losses,
        "winrate_ranked": winrate_ranked,
    }


# =========================
# Match cache
# =========================
def match_cache_dir() -> str:
    return os.path.join(OUT_DIR, "match_cache")


def match_cache_path(match_id: str) -> str:
    return os.path.join(match_cache_dir(), match_id.replace("/", "_") + ".json")


def has_match_cache(match_id: str) -> bool:
    return os.path.exists(match_cache_path(match_id))


def load_match_cache(match_id: str) -> Dict[str, Any]:
    with open(match_cache_path(match_id), "r", encoding="utf-8") as f:
        return json.load(f)


def save_match_cache(match_id: str, md: Dict[str, Any]):
    ensure_dir(match_cache_dir())
    path = match_cache_path(match_id)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(md, f)
    os.replace(tmp, path)


# =========================
# Profile cache
# =========================
def profile_cache_dir() -> str:
    return os.path.join(OUT_DIR, "player_profile_cache")


def profile_cache_path(puuid: str) -> str:
    return os.path.join(profile_cache_dir(), puuid + ".json")


def has_profile_cache(puuid: str) -> bool:
    return os.path.exists(profile_cache_path(puuid))


def load_profile_cache(puuid: str) -> Dict[str, Any]:
    with open(profile_cache_path(puuid), "r", encoding="utf-8") as f:
        return json.load(f)


def save_profile_cache(puuid: str, data: Dict[str, Any]):
    ensure_dir(profile_cache_dir())
    path = profile_cache_path(puuid)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def get_profile_cached(session: requests.Session, puuid: str) -> Dict[str, Any]:
    if has_profile_cache(puuid):
        return load_profile_cache(puuid)
    data = fetch_player_profile_and_rank(session, puuid)
    save_profile_cache(puuid, data)
    return data


# =========================
# Parse one match for one target player
# =========================
def parse_match_for_target_player(md: Dict[str, Any], target_puuid: str) -> List[Dict[str, Any]]:
    info = md.get("info", {})
    meta = md.get("metadata", {})

    match_id = meta.get("matchId")
    queue_id = info.get("queueId", -1)
    game_start_ts = info.get("gameStartTimestamp", 0)

    participants = info.get("participants", [])
    if not participants:
        return []

    target_row = None
    for p in participants:
        if p.get("puuid") == target_puuid:
            target_row = p
            break

    if target_row is None:
        return []

    target_team = int(target_row["teamId"])
    target_win = bool(target_row.get("win", False))

    teammates = []
    for p in participants:
        pu = p.get("puuid")
        if pu == target_puuid:
            continue
        if int(p.get("teamId", -1)) == target_team:
            teammates.append(pu)

    rows = []
    for mate in sorted(set(teammates)):
        rows.append({
            "u_puuid": target_puuid,
            "v_puuid": mate,
            "matchId": match_id,
            "queueId": queue_id,
            "gameStartTimestamp": game_start_ts,
            "teamId": target_team,
            "team_win": target_win,
        })

    return rows


# =========================
# Paths
# =========================
def state_path() -> str:
    return os.path.join(OUT_DIR, "crawl_state_ranked.json")


def processed_players_path() -> str:
    return os.path.join(OUT_DIR, "processed_players_ranked.txt")


def dedup_keys_path() -> str:
    return os.path.join(OUT_DIR, "saved_edge_keys_ranked.txt")


def output_edges_csv_path() -> str:
    return os.path.join(OUT_DIR, "ranked_teammate_edges_2months_200games.csv")


def output_profiles_csv_path() -> str:
    return os.path.join(OUT_DIR, "player_ranked_profile_snapshot.csv")


# =========================
# Main
# =========================
def main():
    ensure_dir(OUT_DIR)
    ensure_dir(match_cache_dir())
    ensure_dir(profile_cache_dir())

    input_csv = os.path.join("crawl_parts2", "players.csv")
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Cannot find {input_csv}")

    start_time_unix = unix_days_ago(60)
    session = requests.Session()

    players_df = pd.read_csv(input_csv)
    if "puuid" not in players_df.columns:
        raise ValueError("players.csv must contain column 'puuid'")

    puuids = players_df["puuid"].dropna().astype(str).drop_duplicates().tolist()
    total_players = len(puuids)

    state = load_json(state_path(), {"last_index": 0})
    processed_players = load_text_set(processed_players_path())
    saved_edge_keys = load_text_set(dedup_keys_path())

    print(f"[info] players total: {total_players}")
    print(f"[info] resume from index: {state['last_index']}")
    print(f"[info] processed players loaded: {len(processed_players)}")
    print(f"[info] saved edge keys loaded: {len(saved_edge_keys)}")

    batch_edges = []
    batch_profiles = []
    batch_processed_players = []
    batch_edge_keys = []

    batch_counter = 0
    api_match_calls = 0
    api_profile_calls = 0
    match_cache_hits = 0
    profile_cache_hits = 0

    for idx in range(state["last_index"], total_players):
        puuid = puuids[idx]

        if puuid in processed_players:
            state["last_index"] = idx + 1
            save_json(state, state_path())
            continue

        try:
            # ---------- 1) 抓玩家当前等级和段位快照 ----------
            if has_profile_cache(puuid):
                profile = load_profile_cache(puuid)
                profile_cache_hits += 1
            else:
                profile = fetch_player_profile_and_rank(session, puuid)
                save_profile_cache(puuid, profile)
                api_profile_calls += 1

            batch_profiles.append(profile)

            # ---------- 2) 抓该玩家近60天最多200局排位 ----------
            mids = recent_ranked_match_ids(
                session=session,
                puuid=puuid,
                start_time_unix=start_time_unix,
                max_matches=200,
                page_size=100,
            )

            player_new_rows = 0

            for mid in mids:
                try:
                    if has_match_cache(mid):
                        md = load_match_cache(mid)
                        match_cache_hits += 1
                    else:
                        md = fetch_match_detail(session, mid)
                        save_match_cache(mid, md)
                        api_match_calls += 1

                    rows = parse_match_for_target_player(md, puuid)

                    for row in rows:
                        key = f"{row['u_puuid']}|{row['v_puuid']}|{row['matchId']}"
                        if key not in saved_edge_keys:
                            saved_edge_keys.add(key)
                            batch_edge_keys.append(key)
                            batch_edges.append(row)
                            player_new_rows += 1

                except Exception as e:
                    print(f"[warn] match failed: player={puuid} match={mid} err={e}")

            processed_players.add(puuid)
            batch_processed_players.append(puuid)

            state["last_index"] = idx + 1
            batch_counter += 1

            print(
                f"[ok] {idx+1}/{total_players} "
                f"player={puuid[:16]}... "
                f"matches={len(mids)} "
                f"new_edges={player_new_rows} "
                f"tier={profile.get('tier')} rank={profile.get('rank')} "
                f"level={profile.get('summonerLevel')}"
            )

            if batch_counter >= BATCH_SAVE_EVERY:
                append_csv(batch_edges, output_edges_csv_path())
                append_csv(batch_profiles, output_profiles_csv_path())
                append_text_lines(processed_players_path(), batch_processed_players)
                append_text_lines(dedup_keys_path(), batch_edge_keys)
                save_json(state, state_path())

                print(
                    f"[flush] edges={len(batch_edges)} profiles={len(batch_profiles)} "
                    f"api_match_calls={api_match_calls} api_profile_calls={api_profile_calls} "
                    f"match_cache_hits={match_cache_hits} profile_cache_hits={profile_cache_hits}"
                )

                batch_edges.clear()
                batch_profiles.clear()
                batch_processed_players.clear()
                batch_edge_keys.clear()
                batch_counter = 0

        except Exception as e:
            print(f"[warn] player failed: player={puuid} err={e}")
            save_json(state, state_path())

    if batch_edges or batch_profiles or batch_processed_players or batch_edge_keys:
        append_csv(batch_edges, output_edges_csv_path())
        append_csv(batch_profiles, output_profiles_csv_path())
        append_text_lines(processed_players_path(), batch_processed_players)
        append_text_lines(dedup_keys_path(), batch_edge_keys)
        save_json(state, state_path())

        print(
            f"[final flush] edges={len(batch_edges)} profiles={len(batch_profiles)} "
            f"api_match_calls={api_match_calls} api_profile_calls={api_profile_calls} "
            f"match_cache_hits={match_cache_hits} profile_cache_hits={profile_cache_hits}"
        )

    print("[done] finished all players")


if __name__ == "__main__":
    main()
