import heapq
import itertools
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

# ---------------------------------------------------------
# 1. FINLAND GPS ROAD NETWORK (22 Cities, 44 Highways)
# ---------------------------------------------------------
# Real approximate (lat, lon) coordinates of Finnish cities
RAW_LATLON = {
    "Helsinki":     (60.17, 24.94),
    "Turku":        (60.45, 22.27),
    "Hameenlinna":  (61.00, 24.46),
    "Lahti":        (60.98, 25.66),
    "Kouvola":      (60.87, 26.70),
    "Lappeenranta": (61.06, 28.19),
    "Pori":         (61.48, 21.80),
    "Tampere":      (61.50, 23.76),
    "Mikkeli":      (61.69, 27.27),
    "Savonlinna":   (61.87, 28.88),
    "Jyvaskyla":    (62.24, 25.75),
    "Seinajoki":    (62.79, 22.84),
    "Vaasa":        (63.10, 21.62),
    "Kuopio":       (62.89, 27.68),
    "Joensuu":      (62.60, 29.76),
    "Aanekoski":    (62.60, 25.73),
    "Kokkola":      (63.84, 23.13),
    "Iisalmi":      (63.56, 27.19),
    "Ylivieska":    (64.07, 24.53),
    "Kajaani":      (64.23, 27.73),
    "Raahe":        (64.68, 24.48),
    "Oulu":         (65.01, 25.47),
}


def to_km_xy(lat: float, lon: float) -> tuple[float, float]:
    """Project (lat, lon) onto a 2D kilometer grid centered near SW Finland."""
    x = round((lon - 21.0) * 51.5, 1)
    y = round((lat - 60.0) * 111.3, 1)
    return (x, y)


COORDS = {city: to_km_xy(lat, lon) for city, (lat, lon) in RAW_LATLON.items()}

# Simplified coastline silhouette of Finland for GPS map context
FINLAND_COAST_LATLON = [
    (60.10, 24.95), (60.00, 23.00), (60.45, 21.50), (61.50, 21.45),
    (62.30, 21.30), (63.10, 21.35), (63.85, 22.80), (64.70, 24.30),
    (65.05, 25.30), (65.75, 24.50), (66.50, 25.70), (66.50, 29.20),
    (65.50, 29.60), (64.30, 30.10), (63.00, 31.30), (62.20, 30.60),
    (61.50, 29.50), (60.90, 28.50), (60.50, 27.50), (60.35, 26.20),
]
FINLAND_POLY = [to_km_xy(lat, lon) for lat, lon in FINLAND_COAST_LATLON]

# 44 Undirected Weighted Edges (Highway distances in km; all >= straight-line distance)
EDGES = [
    ("Helsinki", "Turku", 168),
    ("Helsinki", "Hameenlinna", 101),
    ("Helsinki", "Lahti", 105),
    ("Helsinki", "Kouvola", 135),
    ("Turku", "Pori", 140),
    ("Turku", "Tampere", 158),
    ("Hameenlinna", "Tampere", 78),
    ("Hameenlinna", "Lahti", 74),
    ("Lahti", "Kouvola", 62),
    ("Lahti", "Mikkeli", 128),
    ("Lahti", "Jyvaskyla", 169),
    ("Kouvola", "Lappeenranta", 87),
    ("Kouvola", "Mikkeli", 107),
    ("Lappeenranta", "Savonlinna", 155),
    ("Lappeenranta", "Mikkeli", 110),
    ("Pori", "Tampere", 113),
    ("Pori", "Vaasa", 195),
    ("Tampere", "Jyvaskyla", 149),
    ("Tampere", "Seinajoki", 178),
    ("Mikkeli", "Jyvaskyla", 115),
    ("Mikkeli", "Kuopio", 163),
    ("Mikkeli", "Savonlinna", 104),
    ("Savonlinna", "Joensuu", 134),
    ("Jyvaskyla", "Aanekoski", 44),
    ("Jyvaskyla", "Kuopio", 145),
    ("Jyvaskyla", "Seinajoki", 194),
    ("Seinajoki", "Vaasa", 78),
    ("Seinajoki", "Kokkola", 134),
    ("Vaasa", "Kokkola", 121),
    ("Kuopio", "Joensuu", 137),
    ("Kuopio", "Iisalmi", 84),
    ("Joensuu", "Kajaani", 232),
    ("Aanekoski", "Iisalmi", 142),
    ("Aanekoski", "Ylivieska", 198),
    ("Aanekoski", "Kokkola", 195),
    ("Kokkola", "Ylivieska", 79),
    ("Kokkola", "Raahe", 124),
    ("Iisalmi", "Kajaani", 91),
    ("Iisalmi", "Ylivieska", 154),
    ("Iisalmi", "Oulu", 198),
    ("Ylivieska", "Raahe", 74),
    ("Ylivieska", "Oulu", 131),
    ("Kajaani", "Oulu", 183),
    ("Raahe", "Oulu", 75),
]

# Adjacency list representation
GRAPH = {city: [] for city in COORDS}
for u, v, weight in EDGES:
    GRAPH[u].append((v, weight))
    GRAPH[v].append((u, weight))

# Custom label offsets so no two city names overlap on the map
LABEL_OFFSETS = {
    "Helsinki": (0, -16),
    "Turku": (-20, -10),
    "Hameenlinna": (-32, 6),
    "Lahti": (24, -6),
    "Kouvola": (26, -10),
    "Lappeenranta": (36, -6),
    "Pori": (-20, 4),
    "Tampere": (-28, 6),
    "Mikkeli": (26, 2),
    "Savonlinna": (34, 4),
    "Jyvaskyla": (-28, 6),
    "Seinajoki": (-28, 4),
    "Vaasa": (-22, 6),
    "Kuopio": (24, 4),
    "Joensuu": (28, 4),
    "Aanekoski": (-30, 8),
    "Kokkola": (-26, 6),
    "Iisalmi": (24, 4),
    "Ylivieska": (-28, 6),
    "Kajaani": (26, 4),
    "Raahe": (-24, 6),
    "Oulu": (0, 16),
}


# ---------------------------------------------------------
# 2. SHARED SHORTEST-PATH SOLVER (Dijkstra & A*)
# ---------------------------------------------------------
def heuristic(city: str, goal: str) -> float:
    """Straight-line Euclidean distance h(n) in km to the destination."""
    x1, y1 = COORDS[city]
    x2, y2 = COORDS[goal]
    return math.hypot(x2 - x1, y2 - y1)


def shortest_path(start: str, goal: str, use_astar: bool = False):
    """
    Shared binary min-heap search (heapq):
    - Dijkstra: priority = g(n)
    - A*:       priority = f(n) = g(n) + h(n)
    """
    pq = [(0.0, start)]
    g_score = {city: float("inf") for city in GRAPH}
    g_score[start] = 0.0
    came_from = {}
    popped_order = []
    step_details = []

    while pq:
        _, current = heapq.heappop(pq)
        if current in popped_order:
            continue

        popped_order.append(current)
        h_val = heuristic(current, goal) if use_astar else 0.0
        f_val = g_score[current] + h_val
        step_details.append((current, g_score[current], h_val, f_val))

        if current == goal:
            path = []
            node = goal
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start)
            return path[::-1], int(g_score[goal]), popped_order, step_details

        for neighbor, weight in GRAPH[current]:
            if neighbor in popped_order:
                continue
            tentative_g = g_score[current] + weight
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                h = heuristic(neighbor, goal) if use_astar else 0.0
                heapq.heappush(pq, (tentative_g + h, neighbor))

    return [], float("inf"), popped_order, step_details


# ---------------------------------------------------------
# 3. TERMINAL EXECUTION LOG (For Live Demo & Slide Reference)
# ---------------------------------------------------------
def print_navigation_report(start: str, goal: str, d_res, a_res):
    d_path, d_cost, d_pop, _ = d_res
    a_path, a_cost, a_pop, a_steps = a_res
    straight_km = heuristic(start, goal)
    saved_pct = round((1 - len(a_pop) / len(d_pop)) * 100)

    print("\n" + "=" * 68)
    print(f"FINLAND GPS NAVIGATION: {start.upper()} -> {goal.upper()}")
    print(f"Graph: {len(COORDS)} cities (vertices), {len(EDGES)} highways (edges), undirected & weighted")
    print(f"Straight-line distance h({start}) = {straight_km:.1f} km")
    print("=" * 68)

    print(f"\n[DIJKSTRA] Optimal Route: {' -> '.join(d_path)}")
    print(f"           Total Distance: {d_cost} km | Cities Evaluated: {len(d_pop)}/{len(COORDS)}")

    print(f"\n[A* SEARCH] Optimal Route: {' -> '.join(a_path)}")
    print(f"            Total Distance: {a_cost} km | Cities Evaluated: {len(a_pop)}/{len(COORDS)} (-{saved_pct}% search effort)")

    print("\nA* Priority-Queue Expansion Order:")
    print(f"{'Step':<6} {'City':<14} {'g(n) [km]':<12} {'h(n) [km]':<12} {'f(n) = g+h'}")
    for idx, (city, g_v, h_v, f_v) in enumerate(a_steps, 1):
        print(f"{idx:<6} {city:<14} {g_v:<12.1f} {h_v:<12.1f} {f_v:.1f} km")
    print("=" * 68 + "\n")


# ---------------------------------------------------------
# 4. SIDE-BY-SIDE FINLAND GPS MAP ANIMATION
# ---------------------------------------------------------
def draw_finland_base(ax, start: str, goal: str):
    ax.set_facecolor("#DCEBFA")  # Baltic Sea / Gulf of Bothnia water background

    # Finland landmass polygon
    land = mpatches.Polygon(
        FINLAND_POLY, closed=True, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.5, zorder=1
    )
    ax.add_patch(land)

    # Highway edges + km distance labels
    for u, v, weight in EDGES:
        x1, y1 = COORDS[u]
        x2, y2 = COORDS[v]
        ax.plot([x1, x2], [y1, y2], color="#CBD5E1", linewidth=1.6, zorder=2)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx, my, str(weight), fontsize=6.5, color="#64748B",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.1", facecolor="#F8FAFC", edgecolor="none", alpha=0.85),
            zorder=3,
        )

    # Unvisited city nodes + labels
    for city, (x, y) in COORDS.items():
        ax.scatter(x, y, s=68, facecolor="#E2E8F0", edgecolor="#475569", linewidth=1.1, zorder=4)
        dx, dy = LABEL_OFFSETS.get(city, (0, 12))
        is_endpoint = city in (start, goal)
        ax.text(
            x + dx, y + dy, city,
            fontsize=8.5 if is_endpoint else 7.3,
            fontweight="bold" if is_endpoint else "normal",
            color="#0F172A", ha="center", va="center", zorder=8,
        )

    # Start (green) & Goal (red) GPS pins
    ax.scatter(*COORDS[start], s=170, facecolor="#16A34A", edgecolor="#0F172A", linewidth=1.6, zorder=9)
    ax.scatter(*COORDS[goal], s=170, facecolor="#DC2626", edgecolor="#0F172A", linewidth=1.6, zorder=9)

    ax.set_xlim(-25, 495)
    ax.set_ylim(-28, 625)
    ax.set_aspect("equal")
    ax.axis("off")


def visualize_finland_gps(start: str, goal: str, d_res, a_res, interval_ms: int = 550):
    d_path, d_cost, d_pop, d_steps = d_res
    a_path, a_cost, a_pop, a_steps = a_res

    fig, (ax_dij, ax_ast) = plt.subplots(1, 2, figsize=(14.0, 8.2))
    fig.patch.set_facecolor("#EEF2F6")

    fig.suptitle(
        f"GPS Route Navigation in Finland: {start} → {goal}  (Straight-line: {heuristic(start, goal):.1f} km)",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.965,
    )

    draw_finland_base(ax_dij, start, goal)
    draw_finland_base(ax_ast, start, goal)

    # Explored city markers (amber)
    dij_vis_sc = ax_dij.scatter([], [], s=105, facecolor="#F59E0B", edgecolor="#1E293B", linewidth=1.1, zorder=5)
    ast_vis_sc = ax_ast.scatter([], [], s=105, facecolor="#F59E0B", edgecolor="#1E293B", linewidth=1.1, zorder=5)

    # Active city currently being popped (bright cyan)
    dij_curr_sc = ax_dij.scatter([], [], s=185, facecolor="#38BDF8", edgecolor="#0F172A", linewidth=1.8, zorder=7)
    ast_curr_sc = ax_ast.scatter([], [], s=185, facecolor="#38BDF8", edgecolor="#0F172A", linewidth=1.8, zorder=7)

    # Final optimal route lines & nodes
    (dij_route_line,) = ax_dij.plot([], [], color="#1D4ED8", linewidth=4.0, zorder=6)
    (ast_route_line,) = ax_ast.plot([], [], color="#059669", linewidth=4.0, zorder=6)
    dij_route_sc = ax_dij.scatter([], [], s=125, facecolor="#1D4ED8", edgecolor="#0F172A", linewidth=1.4, zorder=7)
    ast_route_sc = ax_ast.scatter([], [], s=125, facecolor="#059669", edgecolor="#0F172A", linewidth=1.4, zorder=7)

    # Live GPS status readouts under each map
    dij_status = ax_dij.text(
        0.5, -0.025, "", transform=ax_dij.transAxes, ha="center", va="top",
        fontsize=9.5, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#DBEAFE", edgecolor="#93C5FD"),
    )
    ast_status = ax_ast.text(
        0.5, -0.025, "", transform=ax_ast.transAxes, ha="center", va="top",
        fontsize=9.5, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#D1FAE5", edgecolor="#6EE7B7"),
    )

    final_frame = max(len(d_pop), len(a_pop))
    state = {"frame": 0, "paused": False}

    def render_frame(frame: int):
        if frame < final_frame:
            dij_route_line.set_data([], [])
            ast_route_line.set_data([], [])
            dij_route_sc.set_offsets([(-50, -50)])
            ast_route_sc.set_offsets([(-50, -50)])

        # Dijkstra panel
        if frame < len(d_pop):
            city, g_v, _, _ = d_steps[frame]
            dij_vis_sc.set_offsets([COORDS[c] for c in d_pop[: frame + 1]])
            dij_curr_sc.set_offsets([COORDS[city]])
            ax_dij.set_title(
                f"DIJKSTRA (Uninformed)\nCities Evaluated: {frame + 1} / {len(COORDS)}",
                fontsize=11.5, fontweight="bold", color="#1E3A8A", pad=8,
            )
            dij_status.set_text(f"Evaluating: {city}  |  g(n) = {g_v:.0f} km (no direction sense)")
        else:
            dij_curr_sc.set_offsets([(-50, -50)])
            rem = [COORDS[c] for c in d_pop if c not in d_path]
            dij_vis_sc.set_offsets(rem if rem else [(-50, -50)])
            dij_route_line.set_data([COORDS[c][0] for c in d_path], [COORDS[c][1] for c in d_path])
            dij_route_sc.set_offsets([COORDS[c] for c in d_path])
            ax_dij.set_title(
                f"DIJKSTRA COMPLETE\nOptimal Route: {d_cost} km  |  Evaluated: {len(d_pop)}/{len(COORDS)} cities",
                fontsize=11.5, fontweight="bold", color="#1D4ED8", pad=8,
            )
            dij_status.set_text(f"Route: {' → '.join(d_path)} ({d_cost} km)")

        # A* panel
        if frame < len(a_pop):
            city, g_v, h_v, f_v = a_steps[frame]
            ast_vis_sc.set_offsets([COORDS[c] for c in a_pop[: frame + 1]])
            ast_curr_sc.set_offsets([COORDS[city]])
            ax_ast.set_title(
                f"A* SEARCH (Euclidean Heuristic)\nCities Evaluated: {frame + 1} / {len(COORDS)}",
                fontsize=11.5, fontweight="bold", color="#065F46", pad=8,
            )
            ast_status.set_text(f"Evaluating: {city}  |  f(n) = g({g_v:.0f}) + h({h_v:.0f}) = {f_v:.0f} km")
        else:
            ast_curr_sc.set_offsets([(-50, -50)])
            rem = [COORDS[c] for c in a_pop if c not in a_path]
            ast_vis_sc.set_offsets(rem if rem else [(-50, -50)])
            ast_route_line.set_data([COORDS[c][0] for c in a_path], [COORDS[c][1] for c in a_path])
            ast_route_sc.set_offsets([COORDS[c] for c in a_path])
            saved = round((1 - len(a_pop) / len(d_pop)) * 100)
            ax_ast.set_title(
                f"A* SEARCH COMPLETE\nOptimal Route: {a_cost} km  |  Evaluated: {len(a_pop)}/{len(COORDS)} cities (-{saved}%)",
                fontsize=11.5, fontweight="bold", color="#059669", pad=8,
            )
            ast_status.set_text(f"Route: {' → '.join(a_path)} ({a_cost} km)")

    def update(_):
        if not state["paused"] and state["frame"] <= final_frame:
            render_frame(state["frame"])
            state["frame"] += 1
        return []

    def on_key(event):
        if event.key in ("r", "R", "enter"):
            render_frame(0)
            state["frame"] = 1
            state["paused"] = False
            fig.canvas.draw_idle()
        elif event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "right":
            state["paused"] = True
            target = min(state["frame"], final_frame)
            render_frame(target)
            state["frame"] = min(target + 1, final_frame + 1)
            fig.canvas.draw_idle()
        elif event.key == "left":
            state["paused"] = True
            target = max(state["frame"] - 2, 0)
            render_frame(target)
            state["frame"] = target + 1
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.text(
        0.5, 0.012,
        "GPS Demo Controls:   [Space] Pause / Resume   |   [← / →] Step-by-Step   |   [R] Replay Helsinki → Oulu",
        ha="center", fontsize=10.5, fontweight="bold", color="#334155",
    )

    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.03, right=0.97, wspace=0.08)
    anim = FuncAnimation(fig, update, frames=itertools.count(), interval=interval_ms, cache_frame_data=False)
    plt.show()
    return anim


if __name__ == "__main__":
    START_CITY = "Helsinki"
    GOAL_CITY = "Oulu"

    dijkstra_res = shortest_path(START_CITY, GOAL_CITY, use_astar=False)
    astar_res = shortest_path(START_CITY, GOAL_CITY, use_astar=True)

    print_navigation_report(START_CITY, GOAL_CITY, dijkstra_res, astar_res)
    visualize_finland_gps(START_CITY, GOAL_CITY, dijkstra_res, astar_res)