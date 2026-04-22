import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 基本设置
# =========================
MATCH_DIR = "match_cache"
SAVE_DIR = ""
os.makedirs(SAVE_DIR, exist_ok=True)

VALID_ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]


# =========================
# 2. 工具函数
# =========================
def safe_div(a, b):
    if b is None or b == 0 or pd.isna(b):
        return np.nan
    return a / b


def get_team_position(p):
    role = p.get("teamPosition", None)
    if role is None or role == "" or role == "INVALID":
        role = p.get("individualPosition", None)
    return role


def parse_match_file(fp):
    try:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to read {fp}: {e}")
        return []

    if "info" not in data:
        print(f"[WARN] Missing 'info' in {fp}")
        return []

    info = data["info"]

    # 只保留 ranked solo/duo
    if info.get("queueId") != 420:
        return []

    participants = info.get("participants", [])
    if len(participants) != 10:
        return []

    team_groups = {}
    for p in participants:
        tid = p.get("teamId")
        team_groups.setdefault(tid, []).append(p)

    records = []

    for team_id, plist in team_groups.items():
        team_gold = sum(x.get("goldEarned", 0) for x in plist)
        team_damage = sum(x.get("totalDamageDealtToChampions", 0) for x in plist)
        team_taken = sum(x.get("totalDamageTaken", 0) for x in plist)
        team_vision = sum(x.get("visionScore", 0) for x in plist)
        team_cs = sum((x.get("totalMinionsKilled", 0) + x.get("neutralMinionsKilled", 0)) for x in plist)
        team_kills = sum(x.get("kills", 0) for x in plist)

        for p in plist:
            role = get_team_position(p)
            if role not in VALID_ROLES:
                continue

            kills = p.get("kills", 0)
            deaths = p.get("deaths", 0)
            assists = p.get("assists", 0)
            gold = p.get("goldEarned", 0)
            dmg = p.get("totalDamageDealtToChampions", 0)
            dmg_taken = p.get("totalDamageTaken", 0)
            vision = p.get("visionScore", 0)
            total_minions = p.get("totalMinionsKilled", 0)
            neutral_minions = p.get("neutralMinionsKilled", 0)
            cs = total_minions + neutral_minions
            champ_level = p.get("champLevel", np.nan)

            kp = safe_div(kills + assists, team_kills)

            game_duration_sec = info.get("gameDuration", np.nan)
            game_duration_min = safe_div(game_duration_sec, 60)

            gold_per_min = safe_div(gold, game_duration_min)
            dmg_per_min = safe_div(dmg, game_duration_min)
            cs_per_min = safe_div(cs, game_duration_min)
            vision_per_min = safe_div(vision, game_duration_min)

            gold_share = safe_div(gold, team_gold)
            dmg_share = safe_div(dmg, team_damage)
            taken_share = safe_div(dmg_taken, team_taken)
            vision_share = safe_div(vision, team_vision)
            cs_share = safe_div(cs, team_cs)

            kda = (kills + assists) / max(1, deaths)

            record = {
                "matchId": data.get("metadata", {}).get("matchId", os.path.basename(fp)),
                "role": role,
                "win": int(bool(p.get("win", False))),

                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "kda": kda,

                "goldEarned": gold,
                "goldPerMin": gold_per_min,
                "goldShare": gold_share,

                "cs": cs,
                "csPerMin": cs_per_min,
                "csShare": cs_share,

                "damageToChamps": dmg,
                "damagePerMin": dmg_per_min,
                "damageShare": dmg_share,

                "damageTaken": dmg_taken,
                "damageTakenShare": taken_share,

                "visionScore": vision,
                "visionPerMin": vision_per_min,
                "visionShare": vision_share,

                "killParticipation": kp,
                "champLevel": champ_level,

                "damageToTurrets": p.get("damageDealtToTurrets", np.nan),
                "timeCCingOthers": p.get("timeCCingOthers", np.nan),
                "wardsPlaced": p.get("wardsPlaced", np.nan),
                "wardsKilled": p.get("wardsKilled", np.nan),
                "totalHeal": p.get("totalHeal", np.nan),
                "totalTimeSpentDead": p.get("totalTimeSpentDead", np.nan),
            }
            records.append(record)

    return records


def load_all_matches(match_dir):
    files = glob.glob(os.path.join(match_dir, "*.json"))
    if not files:
        print(f"[WARN] No json files found in {match_dir}")
        return pd.DataFrame()

    all_records = []
    for i, fp in enumerate(files, 1):
        all_records.extend(parse_match_file(fp))
        if i % 500 == 0:
            print(f"Processed {i}/{len(files)} files")

    return pd.DataFrame(all_records)


def correlation_with_win_by_role(df, metrics, min_n=100):
    """
    对每个 role，使用同一套完整 metrics，
    分别计算 metric 与 win 的 Pearson 相关
    """
    rows = []

    for role in VALID_ROLES:
        sub = df[df["role"] == role].copy()
        if len(sub) < min_n:
            continue

        for metric in metrics:
            tmp = sub[[metric, "win"]].dropna()

            if len(tmp) < min_n or tmp[metric].nunique() <= 1:
                corr = np.nan
            else:
                corr = tmp[metric].corr(tmp["win"])

            rows.append({
                "role": role,
                "metric": metric,
                "corr_with_win": corr,
                "n": len(tmp)
            })

    return pd.DataFrame(rows)


# =========================
# 3. 作图函数
# =========================
def plot_global_heatmap(corr_df, save_path):
    pivot = corr_df.pivot(index="role", columns="metric", values="corr_with_win")

    # 固定行顺序
    pivot = pivot.reindex(VALID_ROLES)

    # 列按平均绝对相关性排序，方便看
    col_order = pivot.abs().mean(axis=0).sort_values(ascending=False).index
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(18, 5.5))
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=60, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    ax.set_title("Correlation of All Metrics with Win Across Roles")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Pearson correlation with win")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_role_barplots(corr_df, save_path):
    """
    每个位置一张子图，画出该位置下全部指标与胜率的相关性
    """
    fig, axes = plt.subplots(len(VALID_ROLES), 1, figsize=(12, 4 * len(VALID_ROLES)))
    if len(VALID_ROLES) == 1:
        axes = [axes]

    for ax, role in zip(axes, VALID_ROLES):
        sub = corr_df[corr_df["role"] == role].copy()

        # 按相关性排序，便于读图
        sub = sub.sort_values("corr_with_win", ascending=True)

        ax.barh(sub["metric"], sub["corr_with_win"])
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_title(f"{role}: Correlation of All Metrics with Win")
        ax.set_xlabel("Correlation with win")
        ax.set_ylabel("")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_single_role_barplots(corr_df, save_dir):

    os.makedirs(save_dir, exist_ok=True)

    for role in VALID_ROLES:
        sub = corr_df[corr_df["role"] == role].copy()
        if sub.empty:
            continue

        sub = sub.sort_values("corr_with_win", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(sub["metric"], sub["corr_with_win"])
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_title(f"{role}: Correlation of All Metrics with Win")
        ax.set_xlabel("Correlation with win")
        ax.set_ylabel("Metric")

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{role.lower()}_all_metrics_corr.png"),
                    dpi=300, bbox_inches="tight")
        plt.close()


# =========================
# 4. 主程序
# =========================
def main():
    df = load_all_matches(MATCH_DIR)
    if df.empty:
        print("No usable data loaded.")
        return

    print(f"Loaded participant rows: {len(df):,}")
    print(df["role"].value_counts())

    # 所有位置共享的完整指标
    metrics = [
        "kills", "deaths", "assists", "kda",
        "goldEarned", "goldPerMin", "goldShare",
        "cs", "csPerMin", "csShare",
        "damageToChamps", "damagePerMin", "damageShare",
        "damageTaken", "damageTakenShare",
        "visionScore", "visionPerMin", "visionShare",
        "killParticipation",
        "champLevel",
        "damageToTurrets",
        "timeCCingOthers",
        "wardsPlaced", "wardsKilled",
        "totalHeal",
        "totalTimeSpentDead"
    ]

    corr_df = correlation_with_win_by_role(df, metrics, min_n=100)
    corr_df.to_csv(os.path.join(SAVE_DIR, "role_all_metrics_correlations.csv"), index=False)

    # 总热力图
    plot_global_heatmap(
        corr_df,
        os.path.join(SAVE_DIR, "global_role_metric_heatmap.png")
    )

    # 一个总面板，五个位置分别画
    plot_role_barplots(
        corr_df,
        os.path.join(SAVE_DIR, "all_roles_barplots.png")
    )

    # 每个位置单独一张
    plot_single_role_barplots(
        corr_df,
        os.path.join(SAVE_DIR, "single_role_plots")
    )

    print("Saved outputs:")
    print(os.path.join(SAVE_DIR, "role_all_metrics_correlations.csv"))
    print(os.path.join(SAVE_DIR, "global_role_metric_heatmap.png"))
    print(os.path.join(SAVE_DIR, "all_roles_barplots.png"))
    print(os.path.join(SAVE_DIR, "single_role_plots"))


if __name__ == "__main__":
    main()