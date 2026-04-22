import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================================================
# 1. 路径
# =========================================================
PARTICIPANT_PATH = "output_cross_role_effects/participant_metrics_long.csv"   # 这里替换成你的玩家级csv
EFFECTS_PATH = "output_cross_role_effects/cross_role_effects.csv"
WEIGHTS_PATH = "output_cross_role_effects/role_metric_weights.csv"

SAVE_DIR = "output_archetype_from_csv"
os.makedirs(SAVE_DIR, exist_ok=True)

VALID_ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]

SELECTED_METRICS = {
    "TOP": ["goldPerMin", "damageToTurrets", "deaths", "assists", "kills"],
    "JUNGLE": ["goldPerMin", "damageToTurrets", "deaths", "csPerMin", "assists"],
    "MIDDLE": ["goldPerMin", "damageToTurrets", "deaths", "assists", "kills"],
    "BOTTOM": ["damageToTurrets", "goldPerMin", "kills", "deaths", "assists"],
    "UTILITY": ["assists", "goldPerMin", "damageToTurrets", "deaths", "visionScore"],
}

ROLE_K = {
    "TOP": 3,
    "JUNGLE": 3,
    "MIDDLE": 3,
    "BOTTOM": 3,
    "UTILITY": 3,
}

RANDOM_STATE = 42
MIN_TEAMS_PER_PAIR = 50


# =========================================================
# 2. 工具函数
# =========================================================
def zscore_series(s):
    std = s.std(ddof=0)
    if std == 0 or pd.isna(std):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


def load_participant_df(path):
    df = pd.read_csv(path)

    required_base = {"matchId", "teamId", "role", "win", "gameDurationMin"}
    missing = required_base - set(df.columns)
    if missing:
        raise ValueError(f"participant csv 缺少必要列: {missing}")

    for role, metrics in SELECTED_METRICS.items():
        for m in metrics:
            if m not in df.columns:
                raise ValueError(f"participant csv 缺少聚类所需列: {m}")

    return df


def load_weights(path):
    w = pd.read_csv(path)
    required = {"role", "metric", "weight"}
    missing = required - set(w.columns)
    if missing:
        raise ValueError(f"role_metric_weights.csv 缺少列: {missing}")
    return w


def load_effects(path):
    e = pd.read_csv(path)
    required = {"source_role", "source_metric", "target_role", "target_metric", "beta_source"}
    missing = required - set(e.columns)
    if missing:
        raise ValueError(f"cross_role_effects.csv 缺少列: {missing}")
    return e


# =========================================================
# 3. 按位置聚类 archetype
# =========================================================
def cluster_role_archetypes(df, role, metrics, k=3, random_state=42):
    sub = df[df["role"] == role].copy()
    X = sub[metrics].dropna().copy()
    kept_index = X.index

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    labels = km.fit_predict(X_scaled)

    labeled = sub.loc[kept_index].copy()
    labeled["archetype_id"] = labels
    labeled["archetype_node"] = role + "_A" + labeled["archetype_id"].astype(str)

    centers = pd.DataFrame(
        scaler.inverse_transform(km.cluster_centers_),
        columns=metrics
    )
    centers["role"] = role
    centers["archetype_id"] = range(k)
    centers["archetype_node"] = role + "_A" + centers["archetype_id"].astype(str)

    return labeled, centers, scaler, km


def build_all_archetypes(df):
    labeled_parts = []
    center_parts = []
    model_dict = {}

    for role in VALID_ROLES:
        labeled, centers, scaler, km = cluster_role_archetypes(
            df=df,
            role=role,
            metrics=SELECTED_METRICS[role],
            k=ROLE_K[role],
            random_state=RANDOM_STATE
        )
        labeled_parts.append(labeled)
        center_parts.append(centers)
        model_dict[role] = {
            "scaler": scaler,
            "kmeans": km,
            "metrics": SELECTED_METRICS[role]
        }

    labeled_all = pd.concat(labeled_parts, ignore_index=False).sort_index()
    centers_all = pd.concat(center_parts, ignore_index=True)

    return labeled_all, centers_all, model_dict


# =========================================================
# 4. 自动生成 archetype 标签
# =========================================================
def label_archetypes(centers_all):
    rows = []

    for role in VALID_ROLES:
        sub = centers_all[centers_all["role"] == role].copy()
        metrics = SELECTED_METRICS[role]

        for m in metrics:
            sub[f"z_{m}"] = zscore_series(sub[m])

        for _, row in sub.iterrows():
            metric_z = [(m, row[f"z_{m}"]) for m in metrics]
            metric_z = sorted(metric_z, key=lambda x: abs(x[1]), reverse=True)

            tags = []
            for m, z in metric_z[:2]:
                if z > 0.6:
                    tags.append(f"high_{m}")
                elif z < -0.6:
                    tags.append(f"low_{m}")

            if not tags:
                tags = ["balanced"]

            rows.append({
                "role": role,
                "archetype_id": row["archetype_id"],
                "archetype_node": row["archetype_node"],
                "archetype_label": role + "|" + "|".join(tags)
            })

    return pd.DataFrame(rows)


# =========================================================
# 5. 构造 team-level 宽表
# =========================================================
def build_team_role_wide_df(df):
    all_metrics = sorted(set(m for metrics in SELECTED_METRICS.values() for m in metrics))
    use_cols = ["matchId", "teamId", "win", "gameDurationMin", "role"] + all_metrics

    wide = df[use_cols].pivot_table(
        index=["matchId", "teamId", "win", "gameDurationMin"],
        columns="role",
        values=all_metrics,
        aggfunc="first"
    )

    wide.columns = [f"{role}__{metric}" for metric, role in wide.columns]
    wide = wide.reset_index()

    must_have = [f"{r}__{SELECTED_METRICS[r][0]}" for r in VALID_ROLES]
    wide = wide.dropna(subset=must_have)

    return wide


def attach_archetypes_to_teams(df_labeled, team_wide):
    small = df_labeled[["matchId", "teamId", "role", "archetype_id", "archetype_node"]].copy()

    wide_arc = small.pivot_table(
        index=["matchId", "teamId"],
        columns="role",
        values=["archetype_id", "archetype_node"],
        aggfunc="first"
    )

    wide_arc.columns = [f"{role}__{val}" for val, role in wide_arc.columns]
    wide_arc = wide_arc.reset_index()

    merged = team_wide.merge(wide_arc, on=["matchId", "teamId"], how="left")
    return merged


# =========================================================
# 6. archetype -> target metric effect
# =========================================================
def build_target_metric_zscores(team_df):
    out = team_df.copy()

    for role in VALID_ROLES:
        for metric in SELECTED_METRICS[role]:
            col = f"{role}__{metric}"
            if col in out.columns:
                out[f"{col}__z"] = zscore_series(out[col])

    out["win__z"] = zscore_series(out["win"])
    out["gameDurationMin__z"] = zscore_series(out["gameDurationMin"])
    return out


def compute_archetype_to_role_metric_effects(team_df, min_n=50):
    from sklearn.linear_model import LinearRegression

    team_df = build_target_metric_zscores(team_df)
    rows = []

    for src_role in VALID_ROLES:
        source_col = f"{src_role}__archetype_node"
        source_nodes = team_df[source_col].dropna().unique().tolist()

        for src_node in source_nodes:
            indicator = (team_df[source_col] == src_node).astype(int)

            for tgt_role in VALID_ROLES:
                if tgt_role == src_role:
                    continue

                for tgt_metric in SELECTED_METRICS[tgt_role]:
                    target_col = f"{tgt_role}__{tgt_metric}__z"

                    tmp = pd.DataFrame({
                        "src_ind": indicator,
                        "target_z": team_df[target_col],
                        "win_z": team_df["win__z"],
                        "dur_z": team_df["gameDurationMin__z"],
                    }).dropna()

                    if len(tmp) < min_n:
                        continue
                    if tmp["src_ind"].sum() < min_n:
                        continue
                    if (tmp["src_ind"] == 0).sum() < min_n:
                        continue

                    X = tmp[["src_ind", "win_z", "dur_z"]]
                    y = tmp["target_z"]

                    model = LinearRegression()
                    model.fit(X, y)

                    rows.append({
                        "source_role": src_role,
                        "source_node": src_node,
                        "target_role": tgt_role,
                        "target_metric": tgt_metric,
                        "beta_source": model.coef_[0],
                        "n": len(tmp),
                        "n_src": int(tmp["src_ind"].sum())
                    })

    return pd.DataFrame(rows)


# =========================================================
# 7. archetype 兼容性
# =========================================================
def compute_archetype_directed_compatibility(archetype_effects_df, weights_df):
    weight_lookup = weights_df.set_index(["role", "metric"])["weight"].to_dict()
    rows = []

    for src_node in archetype_effects_df["source_node"].dropna().unique():
        sub_src = archetype_effects_df[archetype_effects_df["source_node"] == src_node].copy()
        src_role = sub_src["source_role"].iloc[0]

        for tgt_role in sorted(sub_src["target_role"].dropna().unique()):
            sub = sub_src[sub_src["target_role"] == tgt_role].copy()
            if sub.empty:
                continue

            total = 0.0
            for _, r in sub.iterrows():
                tgt_metric = r["target_metric"]
                beta = r["beta_source"]
                wt = weight_lookup.get((tgt_role, tgt_metric), 0.0)
                total += wt * beta

            rows.append({
                "source_node": src_node,
                "source_role": src_role,
                "target_role": tgt_role,
                "compatibility": total,
                "n_links": len(sub),
                "mean_abs_beta": sub["beta_source"].abs().mean()
            })

    return pd.DataFrame(rows)


def count_archetype_pair_cooccurrence(team_df):
    pair_count = {}
    arc_cols = [f"{r}__archetype_node" for r in VALID_ROLES]
    tmp = team_df[arc_cols].dropna()

    for _, row in tmp.iterrows():
        nodes = row.tolist()
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a, b = sorted([nodes[i], nodes[j]])
                pair_count[(a, b)] = pair_count.get((a, b), 0) + 1

    return pair_count


def compute_archetype_pair_symmetric_compatibility(team_df, arc_directed, min_teams_per_pair=50):
    rows = []
    all_nodes = sorted(arc_directed["source_node"].dropna().unique().tolist())

    node_role_map = (
        arc_directed[["source_node", "source_role"]]
        .drop_duplicates()
        .set_index("source_node")["source_role"]
        .to_dict()
    )

    lookup = {}
    for _, r in arc_directed.iterrows():
        lookup[(r["source_node"], r["target_role"])] = r["compatibility"]

    pair_count = count_archetype_pair_cooccurrence(team_df)

    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            a, b = all_nodes[i], all_nodes[j]
            ra, rb = node_role_map[a], node_role_map[b]

            if ra == rb:
                continue

            c_ab = lookup.get((a, rb), np.nan)
            c_ba = lookup.get((b, ra), np.nan)

            if pd.isna(c_ab) and pd.isna(c_ba):
                continue
            elif pd.isna(c_ab):
                sym = c_ba
            elif pd.isna(c_ba):
                sym = c_ab
            else:
                sym = 0.5 * (c_ab + c_ba)

            key = tuple(sorted([a, b]))
            n_pair = pair_count.get(key, 0)

            if n_pair < min_teams_per_pair:
                continue

            rows.append({
                "u": a,
                "v": b,
                "u_role": ra,
                "v_role": rb,
                "weight": sym,
                "abs_weight": abs(sym),
                "sign": "positive" if sym >= 0 else "negative",
                "n_pair_teams": n_pair
            })

    return pd.DataFrame(rows)


# =========================================================
# 8. 可视化
# =========================================================
def plot_role_pca(df_labeled, centers_all, labels_df, role, save_path):
    metrics = SELECTED_METRICS[role]
    sub = df_labeled[df_labeled["role"] == role].copy()
    X = sub[metrics].dropna()
    sub = sub.loc[X.index].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    sub["pc1"] = coords[:, 0]
    sub["pc2"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(6, 5))

    for aid, g in sub.groupby("archetype_id"):
        ax.scatter(g["pc1"], g["pc2"], s=10, alpha=0.35, label=f"A{aid}")

    centers_role = centers_all[centers_all["role"] == role].copy()
    centers_X = centers_role[metrics].copy()
    centers_scaled = scaler.transform(centers_X)
    centers_coords = pca.transform(centers_scaled)

    centers_role["pc1"] = centers_coords[:, 0]
    centers_role["pc2"] = centers_coords[:, 1]

    label_map = labels_df.set_index("archetype_node")["archetype_label"].to_dict()

    ax.scatter(centers_role["pc1"], centers_role["pc2"], s=180, marker="X")
    for _, r in centers_role.iterrows():
        ax.text(r["pc1"], r["pc2"], label_map[r["archetype_node"]], fontsize=8)

    ax.set_title(f"{role} archetypes (PCA)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_archetype_network(edge_df, labels_df, save_path):
    G = nx.Graph()

    label_map = labels_df.set_index("archetype_node")["archetype_label"].to_dict()
    role_map = labels_df.set_index("archetype_node")["role"].to_dict()

    nodes = sorted(set(edge_df["u"]).union(set(edge_df["v"])))
    for n in nodes:
        G.add_node(n, role=role_map.get(n, "UNK"))

    for _, r in edge_df.iterrows():
        G.add_edge(
            r["u"], r["v"],
            weight=r["weight"],
            abs_weight=r["abs_weight"],
            sign=r["sign"]
        )

    pos = nx.spring_layout(G, seed=42, weight="weight")

    fig, ax = plt.subplots(figsize=(12, 10))

    nx.draw_networkx_nodes(G, pos, node_size=1500, ax=ax)

    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] >= 0]
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] < 0]

    pos_widths = [1 + 6 * G[u][v]["abs_weight"] for u, v in pos_edges]
    neg_widths = [1 + 6 * G[u][v]["abs_weight"] for u, v in neg_edges]

    if pos_edges:
        nx.draw_networkx_edges(G, pos, edgelist=pos_edges, width=pos_widths, ax=ax)
    if neg_edges:
        nx.draw_networkx_edges(G, pos, edgelist=neg_edges, width=neg_widths, style="dashed", ax=ax)

    nx.draw_networkx_labels(G, pos, labels={n: label_map.get(n, n) for n in G.nodes()}, font_size=8, ax=ax)

    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, ax=ax)

    ax.set_title("Archetype Compatibility Network")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 9. 主程序
# =========================================================
def main():
    participant_df = load_participant_df(PARTICIPANT_PATH)
    weights_df = load_weights(WEIGHTS_PATH)
    effects_df = load_effects(EFFECTS_PATH)  # 这里先读取，主要用于后续一致性检查或扩展

    # 1. archetype clustering
    labeled_df, centers_all, _ = build_all_archetypes(participant_df)
    labels_df = label_archetypes(centers_all)

    labeled_df = labeled_df.merge(
        labels_df[["role", "archetype_id", "archetype_label"]],
        on=["role", "archetype_id"],
        how="left"
    )

    centers_all = centers_all.merge(
        labels_df[["role", "archetype_id", "archetype_label"]],
        on=["role", "archetype_id"],
        how="left"
    )

    # 2. 输出 archetype 结果
    labeled_df.to_csv(os.path.join(SAVE_DIR, "participant_with_archetypes.csv"), index=False)
    centers_all.to_csv(os.path.join(SAVE_DIR, "archetype_centers.csv"), index=False)
    labels_df.to_csv(os.path.join(SAVE_DIR, "archetype_labels.csv"), index=False)

    # 3. 构建 team-level 宽表并加 archetype
    team_wide = build_team_role_wide_df(participant_df)
    team_with_arc = attach_archetypes_to_teams(labeled_df, team_wide)
    team_with_arc.to_csv(os.path.join(SAVE_DIR, "team_role_with_archetypes.csv"), index=False)

    # 4. archetype -> target metric effects
    arc_effects = compute_archetype_to_role_metric_effects(team_with_arc, min_n=MIN_TEAMS_PER_PAIR)
    arc_effects.to_csv(os.path.join(SAVE_DIR, "archetype_to_role_metric_effects.csv"), index=False)

    # 5. directed compatibility
    arc_directed = compute_archetype_directed_compatibility(arc_effects, weights_df)
    arc_directed.to_csv(os.path.join(SAVE_DIR, "archetype_directed_compatibility.csv"), index=False)

    # 6. symmetric network edges
    edge_df = compute_archetype_pair_symmetric_compatibility(
        team_with_arc,
        arc_directed,
        min_teams_per_pair=MIN_TEAMS_PER_PAIR
    )
    edge_df.to_csv(os.path.join(SAVE_DIR, "archetype_compatibility_edges.csv"), index=False)

    # 7. pca plots
    for role in VALID_ROLES:
        plot_role_pca(
            labeled_df,
            centers_all,
            labels_df,
            role,
            os.path.join(SAVE_DIR, f"{role.lower()}_archetype_pca.png")
        )

    # 8. network plot
    if not edge_df.empty:
        plot_archetype_network(
            edge_df,
            labels_df,
            os.path.join(SAVE_DIR, "archetype_compatibility_network.png")
        )

    print("\n=== Archetype labels ===")
    print(labels_df)

    print("\n=== Top archetype edges ===")
    if not edge_df.empty:
        print(edge_df.sort_values("abs_weight", ascending=False).head(20))
    else:
        print("No archetype edges passed the threshold.")

    print(f"\nSaved outputs to: {SAVE_DIR}")


if __name__ == "__main__":
    main()