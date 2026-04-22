import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

# =========================================================
# 1. 路径设置
# =========================================================
EFFECTS_PATH = "output_cross_role_effects/cross_role_effects.csv"
WEIGHTS_PATH = "output_cross_role_effects/role_metric_weights.csv"

SAVE_DIR = "output_metric_level_compatibility"
os.makedirs(SAVE_DIR, exist_ok=True)

VALID_ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]


# =========================================================
# 2. 读取数据
# =========================================================
def load_data(effects_path, weights_path):
    effects_df = pd.read_csv(effects_path)
    weights_df = pd.read_csv(weights_path)

    required_effect_cols = {
        "source_role", "source_metric",
        "target_role", "target_metric",
        "beta_source"
    }
    required_weight_cols = {
        "role", "metric", "weight"
    }

    if not required_effect_cols.issubset(effects_df.columns):
        raise ValueError(
            f"cross_role_effects.csv 缺少列: {required_effect_cols - set(effects_df.columns)}"
        )

    if not required_weight_cols.issubset(weights_df.columns):
        raise ValueError(
            f"role_metric_weights.csv 缺少列: {required_weight_cols - set(weights_df.columns)}"
        )

    return effects_df, weights_df


# =========================================================
# 3. 构造 target 指标方向符号
#    deaths 取负，其余取正
# =========================================================
def add_target_sign(effects_df):
    effects_df = effects_df.copy()
    effects_df["target_sign"] = np.where(
        effects_df["target_metric"] == "deaths", -1.0, 1.0
    )
    return effects_df


# =========================================================
# 4. 计算有向的指标层面协同
#
# Comp(A -> B)
# = sum_k weight(B,k) * sign(k) * beta(A -> B,k)
#
# 这里 A 是 source_role
# B 是 target_role
# =========================================================
def compute_directed_role_compatibility(effects_df, weights_df):
    effects_df = add_target_sign(effects_df)

    # 把 target role 的指标权重 merge 进来
    weights_tmp = weights_df.rename(columns={
        "role": "target_role",
        "metric": "target_metric",
        "weight": "target_weight"
    })

    merged = effects_df.merge(
        weights_tmp,
        on=["target_role", "target_metric"],
        how="left"
    )

    # 如果没匹配到权重，设为0
    merged["target_weight"] = merged["target_weight"].fillna(0.0)

    # 单条记录贡献
    merged["compat_contribution"] = (
        merged["target_sign"] *
        merged["target_weight"] *
        merged["beta_source"]
    )

    # 聚合成 source_role -> target_role 的有向协同
    directed = (
        merged.groupby(["source_role", "target_role"], as_index=False)
        .agg(
            compatibility=("compat_contribution", "sum"),
            n_links=("compat_contribution", "size"),
            mean_abs_beta=("beta_source", lambda x: np.mean(np.abs(x)))
        )
    )

    return directed, merged


# =========================================================
# 5. 转为有向矩阵
# =========================================================
def directed_table_to_matrix(directed_df, value_col="compatibility"):
    mat = directed_df.pivot(
        index="source_role",
        columns="target_role",
        values=value_col
    )
    mat = mat.reindex(index=VALID_ROLES, columns=VALID_ROLES)
    return mat


# =========================================================
# 6. 构造对称矩阵
#
# sym(A,B) = (A->B + B->A)/2
# diagonal 设为 NaN
# =========================================================
def make_symmetric_matrix(directed_mat):
    sym = directed_mat.copy()

    for i in VALID_ROLES:
        for j in VALID_ROLES:
            if i == j:
                sym.loc[i, j] = np.nan
            else:
                a = directed_mat.loc[i, j]
                b = directed_mat.loc[j, i]

                if pd.isna(a) and pd.isna(b):
                    sym.loc[i, j] = np.nan
                elif pd.isna(a):
                    sym.loc[i, j] = b
                elif pd.isna(b):
                    sym.loc[i, j] = a
                else:
                    sym.loc[i, j] = (a + b) / 2.0

    # 保证对称
    for i in VALID_ROLES:
        for j in VALID_ROLES:
            if i != j:
                sym.loc[j, i] = sym.loc[i, j]

    return sym


# =========================================================
# 7. 导出 edge list
# =========================================================
def symmetric_matrix_to_edge_list(sym_mat, threshold=0.0):
    edges = []
    for i, role_i in enumerate(VALID_ROLES):
        for j, role_j in enumerate(VALID_ROLES):
            if j <= i:
                continue
            w = sym_mat.loc[role_i, role_j]
            if pd.notna(w) and abs(w) > threshold:
                edges.append({
                    "u": role_i,
                    "v": role_j,
                    "weight": w,
                    "abs_weight": abs(w),
                    "sign": "positive" if w > 0 else "negative"
                })
    return pd.DataFrame(edges)


# =========================================================
# 8. 画热力图
# =========================================================
def plot_heatmap(mat, title, save_path, annotate=True):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat.values, aspect="auto")

    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_title(title)

    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.iloc[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Compatibility")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 9. 画网络图
# =========================================================
def plot_network(edge_df, save_path):
    G = nx.Graph()

    for role in VALID_ROLES:
        G.add_node(role)

    for _, row in edge_df.iterrows():
        G.add_edge(row["u"], row["v"], weight=row["weight"])

    pos = nx.spring_layout(G, seed=42, weight="weight")

    fig, ax = plt.subplots(figsize=(7, 6))

    nx.draw_networkx_nodes(
        G, pos,
        node_size=2500,
        ax=ax
    )

    positive_edges = []
    negative_edges = []

    positive_widths = []
    negative_widths = []

    for u, v, d in G.edges(data=True):
        w = d["weight"]
        if w >= 0:
            positive_edges.append((u, v))
            positive_widths.append(1 + 6 * abs(w))
        else:
            negative_edges.append((u, v))
            negative_widths.append(1 + 6 * abs(w))

    nx.draw_networkx_labels(
        G, pos,
        font_size=10,
        font_weight="bold",
        ax=ax
    )

    if positive_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=positive_edges,
            width=positive_widths,
            ax=ax
        )

    if negative_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=negative_edges,
            width=negative_widths,
            style="dashed",
            ax=ax
        )

    edge_labels = {}
    for u, v, d in G.edges(data=True):
        edge_labels[(u, v)] = f"{d['weight']:.2f}"

    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=edge_labels,
        font_size=8,
        ax=ax
    )

    ax.set_title("Role Compatibility Network")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 10. 输出每个有向 role pair 的贡献明细
#
# 用于解释：
# 为什么 JUNGLE -> BOTTOM 高？
# 是哪些 target 指标贡献的？
# =========================================================
def summarize_pair_contributions(merged_df, source_role, target_role, top_n=10):
    sub = merged_df[
        (merged_df["source_role"] == source_role) &
        (merged_df["target_role"] == target_role)
    ].copy()

    if sub.empty:
        return pd.DataFrame()

    # 聚合到 target_metric 层面
    out = (
        sub.groupby(["target_role", "target_metric"], as_index=False)
        .agg(
            total_contribution=("compat_contribution", "sum"),
            mean_beta=("beta_source", "mean"),
            target_weight=("target_weight", "mean")
        )
    )

    out["abs_contribution"] = out["total_contribution"].abs()
    out = out.sort_values("abs_contribution", ascending=False)

    return out.head(top_n)


# =========================================================
# 11. 主程序
# =========================================================
def main():
    effects_df, weights_df = load_data(EFFECTS_PATH, WEIGHTS_PATH)

    # 1) 计算有向协同
    directed_df, merged_detail_df = compute_directed_role_compatibility(
        effects_df, weights_df
    )

    directed_df.to_csv(
        os.path.join(SAVE_DIR, "directed_role_compatibility.csv"),
        index=False
    )

    merged_detail_df.to_csv(
        os.path.join(SAVE_DIR, "metric_level_contributions_detail.csv"),
        index=False
    )

    # 2) 有向矩阵
    directed_mat = directed_table_to_matrix(directed_df, value_col="compatibility")
    directed_mat.to_csv(
        os.path.join(SAVE_DIR, "directed_role_compatibility_matrix.csv")
    )

    # 3) 对称矩阵
    sym_mat = make_symmetric_matrix(directed_mat)
    sym_mat.to_csv(
        os.path.join(SAVE_DIR, "symmetric_role_compatibility_matrix.csv")
    )

    # 4) 边表
    edge_df = symmetric_matrix_to_edge_list(sym_mat, threshold=0.0)
    edge_df.to_csv(
        os.path.join(SAVE_DIR, "role_compatibility_edges.csv"),
        index=False
    )

    # 5) 画图
    plot_heatmap(
        directed_mat,
        title="Directed Role Compatibility",
        save_path=os.path.join(SAVE_DIR, "directed_role_compatibility_heatmap.png")
    )

    plot_heatmap(
        sym_mat,
        title="Symmetric Role Compatibility",
        save_path=os.path.join(SAVE_DIR, "symmetric_role_compatibility_heatmap.png")
    )

    plot_network(
        edge_df,
        save_path=os.path.join(SAVE_DIR, "role_compatibility_network.png")
    )


    print(f"\nSaved all outputs to: {SAVE_DIR}")


if __name__ == "__main__":
    main()