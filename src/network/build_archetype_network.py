import os
import textwrap
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib import patheffects as pe

# =========================================================
# 1. File paths
# =========================================================
EDGE_FILE = "output_archetype_from_csv/archetype_compatibility_edges.csv"
LABEL_FILE = "output_archetype_from_csv/archetype_labels.csv"
CENTER_FILE = "output_archetype_from_csv/archetype_centers.csv"  # optional

OUTDIR = "archetype_network_split_output"
os.makedirs(OUTDIR, exist_ok=True)

# =========================================================
# 2. Read data
# =========================================================
edges = pd.read_csv(EDGE_FILE)
labels = pd.read_csv(LABEL_FILE)

if os.path.exists(CENTER_FILE):
    centers = pd.read_csv(CENTER_FILE)
else:
    centers = None

# =========================================================
# 3. Check columns
# =========================================================
required_edge_cols = {"u", "v", "u_role", "v_role", "weight", "abs_weight", "sign", "n_pair_teams"}
required_label_cols = {"role", "archetype_node", "archetype_label"}

missing_edge = required_edge_cols - set(edges.columns)
missing_label = required_label_cols - set(labels.columns)

if missing_edge:
    raise ValueError(f"Missing columns in edge file: {missing_edge}")
if missing_label:
    raise ValueError(f"Missing columns in label file: {missing_label}")

# =========================================================
# 4. Constants
# =========================================================
ROLE_ORDER = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]

ROLE_COLORS = {
    "TOP": "#4C78A8",
    "JUNGLE": "#59A14F",
    "MIDDLE": "#F28E2B",
    "BOTTOM": "#E15759",
    "UTILITY": "#B07AA1",
}

POS_EDGE_COLOR = "#3A7FB0"
NEG_EDGE_COLOR = "#C44E52"

# =========================================================
# 5. Build node info and compact labels: TOP1, TOP2, ...
# =========================================================
node_info = labels[["role", "archetype_node", "archetype_label"]].drop_duplicates().copy()

# Sort nodes stably within role
node_info["role_order"] = node_info["role"].map({r: i for i, r in enumerate(ROLE_ORDER)})
node_info = node_info.sort_values(["role_order", "archetype_node"]).reset_index(drop=True)

# Create compact code labels: TOP1, TOP2, ...
compact_name_map = {}
archetype_key_rows = []

for role in ROLE_ORDER:
    sub = node_info[node_info["role"] == role].copy().reset_index(drop=True)
    for i, (_, row) in enumerate(sub.iterrows(), start=1):
        short_name = f"{role}{i}"
        compact_name_map[row["archetype_node"]] = short_name
        archetype_key_rows.append({
            "role": role,
            "short_name": short_name,
            "archetype_node": row["archetype_node"],
            "archetype_label": row["archetype_label"]
        })

archetype_key_df = pd.DataFrame(archetype_key_rows)

# =========================================================
# 6. Build full graph with ALL nodes
# =========================================================
G_full = nx.Graph()

for _, row in node_info.iterrows():
    G_full.add_node(
        row["archetype_node"],
        role=row["role"],
        archetype_label=row["archetype_label"],
        short_label=compact_name_map[row["archetype_node"]]
    )

for _, row in edges.iterrows():
    u = row["u"]
    v = row["v"]

    # keep nodes even if not in labels
    if u not in G_full:
        G_full.add_node(u, role=str(u).split("_")[0], archetype_label=u, short_label=u)
    if v not in G_full:
        G_full.add_node(v, role=str(v).split("_")[0], archetype_label=v, short_label=v)

    G_full.add_edge(
        u, v,
        weight=row["weight"],
        abs_weight=row["abs_weight"],
        sign=row["sign"],
        n_pair_teams=row["n_pair_teams"]
    )

# =========================================================
# 7. Helper functions
# =========================================================
def minmax_scale(x, out_min, out_max):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.array([])
    if np.allclose(x.max(), x.min()):
        return np.full_like(x, (out_min + out_max) / 2.0, dtype=float)
    return out_min + (x - x.min()) * (out_max - out_min) / (x.max() - x.min())

def wrap_text(text, width=24):
    return "\n".join(textwrap.wrap(str(text), width=width))

def compute_grouped_circular_layout(G, role_order, radius=11.5, inner_radius=2.6):
    """
    All nodes are always placed, even if isolated in subgraphs.
    """
    pos = {}
    role_centers = {}

    angles = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, len(role_order), endpoint=False)
    for role, ang in zip(role_order, angles):
        role_centers[role] = (radius * np.cos(ang), radius * np.sin(ang))

    for role in role_order:
        nodes = [n for n, d in G.nodes(data=True) if d.get("role") == role]
        nodes = sorted(nodes, key=lambda n: G.nodes[n].get("short_label", n))

        if len(nodes) == 1:
            pos[nodes[0]] = role_centers[role]
        elif len(nodes) > 1:
            cx, cy = role_centers[role]
            local_angles = np.linspace(0, 2*np.pi, len(nodes), endpoint=False)
            for node, a in zip(nodes, local_angles):
                pos[node] = (cx + inner_radius * np.cos(a), cy + inner_radius * np.sin(a))

    # fallback
    rng = np.random.RandomState(42)
    for node in G.nodes():
        if node not in pos:
            pos[node] = rng.randn(2)

    return pos, role_centers

def make_sign_subgraph(G_full, sign_keep):
    """
    Keep all nodes, but only keep edges of one sign.
    """
    H = nx.Graph()
    for n, d in G_full.nodes(data=True):
        H.add_node(n, **d)

    for u, v, d in G_full.edges(data=True):
        if d.get("sign") == sign_keep:
            H.add_edge(u, v, **d)
    return H

def draw_curved_edges(ax, G, pos, edge_color, width_map, alpha_map):
    edges_sorted = sorted(G.edges(data=True), key=lambda e: e[2].get("abs_weight", 0))
    for i, (u, v, d) in enumerate(edges_sorted):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        rad = 0.16 if i % 2 == 0 else -0.16

        patch = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-",
            linewidth=width_map[(u, v)],
            color=edge_color,
            alpha=alpha_map[(u, v)],
            zorder=1,
            capstyle="round",
            joinstyle="round"
        )
        ax.add_patch(patch)

def get_edge_maps(G, width_min=1.5, width_max=7.5, alpha_min=0.22, alpha_max=0.95):
    if G.number_of_edges() == 0:
        return {}, {}

    abs_vals = np.array([d.get("abs_weight", 0.0) for _, _, d in G.edges(data=True)])
    n_vals = np.array([d.get("n_pair_teams", 0.0) for _, _, d in G.edges(data=True)])

    widths = minmax_scale(abs_vals, width_min, width_max)
    alphas = minmax_scale(n_vals, alpha_min, alpha_max)

    width_map = {}
    alpha_map = {}
    for (u, v, _), w, a in zip(G.edges(data=True), widths, alphas):
        width_map[(u, v)] = w
        alpha_map[(u, v)] = a

    return width_map, alpha_map

def draw_role_titles_centered(ax, G, pos, role_order, role_colors):
    for role in role_order:
        nodes = [n for n, d in G.nodes(data=True) if d.get("role") == role]
        if not nodes:
            continue

        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        cx = np.mean(xs)
        cy = np.mean(ys)

        ax.text(
            cx, cy,
            role,
            fontsize=16,
            fontweight="bold",
            ha="center",
            va="center",
            color=role_colors[role],
            alpha=0.30,
            zorder=2
        )

def draw_network_panel(ax, G, pos, role_centers, title, edge_color):
    # centered role labels
    draw_role_titles_centered(ax, G, pos, ROLE_ORDER, ROLE_COLORS)

    width_map, alpha_map = get_edge_maps(G)

    if G.number_of_edges() > 0:
        draw_curved_edges(ax, G, pos, edge_color, width_map, alpha_map)

    deg_dict = dict(G.degree(weight="abs_weight"))
    node_degree_vals = np.array([deg_dict.get(n, 0.0) for n in G.nodes()])
    if np.allclose(node_degree_vals.max(), node_degree_vals.min()):
        node_sizes = np.full(len(node_degree_vals), 1700.0)
    else:
        node_sizes = minmax_scale(node_degree_vals, 1400, 3000)

    xs = [pos[n][0] for n in G.nodes()]
    ys = [pos[n][1] for n in G.nodes()]
    node_colors = [ROLE_COLORS.get(G.nodes[n].get("role", ""), "#999999") for n in G.nodes()]

    ax.scatter(
        xs, ys,
        s=node_sizes,
        c=node_colors,
        edgecolors="black",
        linewidths=1.3,
        zorder=3
    )

    # node labels without white outline
    for n in G.nodes():
        x, y = pos[n]
        ax.text(
            x, y,
            G.nodes[n].get("short_label", n),
            fontsize=7.5,
            ha="center",
            va="center",
            color="black",
            zorder=4
        )

    ax.set_title(title, fontsize=16, fontweight="bold", pad=18)
    ax.set_xlim(-18, 18)
    ax.set_ylim(-18, 18)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")

# =========================================================
# 8. Split into positive and negative graphs
# =========================================================
G_pos = make_sign_subgraph(G_full, "positive")
G_neg = make_sign_subgraph(G_full, "negative")

# same layout for both panels
pos, role_centers = compute_grouped_circular_layout(
    G_full,
    role_order=ROLE_ORDER,
    radius=11.5,
    inner_radius=2.6
)

# =========================================================
# 9. Plot
# =========================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(24, 13), dpi=300)

# Leave more room for title at top and key/legend at right
gs = fig.add_gridspec(
    1, 3,
    width_ratios=[1.05, 1.05, 0.95],
    left=0.04,
    right=0.98,
    top=0.82,
    bottom=0.06,
    wspace=0.12
)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax_key = fig.add_subplot(gs[0, 2])

draw_network_panel(ax1, G_pos, pos, role_centers, "Positive Compatibility Network", POS_EDGE_COLOR)
draw_network_panel(ax2, G_neg, pos, role_centers, "Negative Compatibility Network", NEG_EDGE_COLOR)

# =========================================================
# 10. Right-side archetype key
# =========================================================
ax_key.axis("off")
ax_key.set_title("Archetype Key", fontsize=16, fontweight="bold", pad=12)

# Role legend
role_handles = [
    Line2D([0], [0],
           marker='o', color='w',
           markerfacecolor=ROLE_COLORS[r],
           markeredgecolor='black',
           markersize=10,
           label=r)
    for r in ROLE_ORDER
]
leg_role = ax_key.legend(
    handles=role_handles,
    title="Role Color",
    loc="upper left",
    bbox_to_anchor=(0.00, 1.00),
    frameon=False,
    fontsize=11,
    title_fontsize=12
)
ax_key.add_artist(leg_role)

# Edge legends
edge_handles = [
    Line2D([0], [0], color=POS_EDGE_COLOR, lw=3, label="Positive edge"),
    Line2D([0], [0], color=NEG_EDGE_COLOR, lw=3, label="Negative edge")
]
leg_edge = ax_key.legend(
    handles=edge_handles,
    title="Edge Type",
    loc="upper left",
    bbox_to_anchor=(0.00, 0.84),
    frameon=False,
    fontsize=11,
    title_fontsize=12
)
ax_key.add_artist(leg_edge)

ax_key.text(
    0.00, 0.72,
    "Node size reflects weighted degree\nwithin each sign-specific network.\n\n"
    "Edge width ∝ |compatibility|\n"
    "Edge opacity ∝ number of paired teams",
    fontsize=11,
    ha="left",
    va="top",
    transform=ax_key.transAxes
)

# Archetype explanation table
display_rows = []
for role in ROLE_ORDER:
    sub = archetype_key_df[archetype_key_df["role"] == role].copy()
    for _, row in sub.iterrows():
        label_clean = str(row["archetype_label"])
        if "|" in label_clean:
            parts = label_clean.split("|")
            # remove repeated role prefix if present
            if len(parts) > 1:
                label_clean = ", ".join(parts[1:])
        display_rows.append((row["short_name"], label_clean, role))

y = 0.56
line_h = 0.032

for role in ROLE_ORDER:
    ax_key.text(
        0.00, y,
        role,
        fontsize=12.5,
        fontweight="bold",
        color=ROLE_COLORS[role],
        transform=ax_key.transAxes,
        ha="left", va="top"
    )
    y -= line_h * 0.9

    sub = [r for r in display_rows if r[2] == role]
    for short_name, full_desc, _ in sub:
        line = f"{short_name}: {full_desc}"
        wrapped = wrap_text(line, width=42)
        ax_key.text(
            0.02, y,
            wrapped,
            fontsize=10.2,
            color="black",
            transform=ax_key.transAxes,
            ha="left", va="top"
        )
        n_lines = wrapped.count("\n") + 1
        y -= line_h * n_lines * 1.02

    y -= line_h * 0.45

# =========================================================
# 11. Global title + subtitle
# =========================================================
fig.suptitle(
    "Archetype Compatibility Networks by Edge Sign",
    fontsize=22,
    fontweight="bold",
    y=0.965
)

fig.text(
    0.5, 0.925,
    "Nodes represent role-specific player archetypes. "
    "Positive and negative compatibilities are shown in separate panels, "
    "while all archetypes are retained in both networks for direct comparison.",
    ha="center",
    va="center",
    fontsize=12
)

# =========================================================
# 12. Save
# =========================================================
png_path = os.path.join(OUTDIR, "archetype_network_split_signs.png")
pdf_path = os.path.join(OUTDIR, "archetype_network_split_signs.pdf")
svg_path = os.path.join(OUTDIR, "archetype_network_split_signs.svg")

plt.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
plt.savefig(pdf_path, bbox_inches="tight", facecolor="white")
plt.savefig(svg_path, bbox_inches="tight", facecolor="white")
plt.show()

print(f"Saved to:\n- {png_path}\n- {pdf_path}\n- {svg_path}")