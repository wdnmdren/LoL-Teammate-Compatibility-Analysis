# LoL-Teammate-Compatibility-Analysis

This repository studies how teammate behavior shapes individual performance and team coordination in **League of Legends Ranked Solo/Duo** matches.

Using match telemetry data, the project builds:

- **role-level interaction models**
- **cross-role effect estimates**
- **directed role compatibility networks**
- **player archetypes within each role**
- **archetype compatibility networks**

The goal is to move beyond simple win prediction and quantify:

1. how teammates influence one another,
2. what kinds of behaviors make a “good teammate,” and
3. which types of players are most compatible with one another.

---

## Project Overview

Traditional role-based analyses in MOBA games often treat players as isolated contributors.  
This project instead models performance as **relationally produced**.

---

## Data

The analysis focuses on **League of Legends Ranked Solo/Duo** matches collected through the Riot API.

Typical dataset structure:

- `matchId`
- `teamId`
- `role`
- `win`
- `gameDurationMin`
- role-specific performance metrics such as:
  - `kills`
  - `assists`
  - `deaths`
  - `goldPerMin`
  - `damageToTurrets`
  - `csPerMin`
  - `visionScore`

Depending on workflow, the repository may use either:

- raw cached Riot match JSON files in `match_cache/`, or
- preprocessed participant-level CSV files.

---

## Methods

### 1. Correlation with Win

For each role, we compute Pearson correlations between performance metrics and match outcome to identify the most outcome-relevant variables.

### 2. Cross-role Effects

For source role $A$, source metric $m$, target role $B$, and target metric $k$, we estimate:

$$
Y_{B,k} = \alpha + \beta_{A,m} X_{A,m} + \gamma_1 \mathrm{Win} + \gamma_2 \mathrm{Duration} + \varepsilon
$$

where:

- $X_{A,m}$ is the source-role metric,
- $Y_{B,k}$ is the target-role metric,
- $\mathrm{Win}$ and $\mathrm{Duration}$ are control variables,
- $\beta_{A,m}$ is interpreted as the **cross-role effect**.

### 3. Directed Role Compatibility

Cross-role effects are aggregated into a directed compatibility score:

$$
\mathrm{Comp}(A \rightarrow B) = \sum_{k \in M_B} w_{B,k} \cdot s_k \cdot \beta(A \rightarrow B, k)
$$

where:

- $M_B$ is the set of key metrics for target role $B$,
- $w_{B,k}$ is the importance weight of metric $k$,
- $s_k = -1$ for harmful indicators such as deaths and $+1$ otherwise.

### 4. Archetype Construction

Within each role, players are clustered into behavioral archetypes using standardized role-specific metrics and K-means clustering.

For role $r$, each player observation is represented as:

$$
\mathbf{x}_{i,r} = (x_{i,r,1}, x_{i,r,2}, \dots, x_{i,r,5})
$$

After z-score normalization:

$$
z_{i,r,m} = \frac{x_{i,r,m} - \mu_{r,m}}{\sigma_{r,m}}
$$

K-means is then applied independently within each role.

### 5. Archetype Compatibility

After assigning archetypes, the same logic is extended to the archetype level to estimate compatibility between different playstyles.

---

## Notes on Rendering

GitHub may not render every LaTeX command consistently in all views. If equations do not display properly in your repository view, consider also adding a plain-text version below each formula.