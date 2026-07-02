from __future__ import annotations

import heapq
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def savefig(name: str) -> None:
    path = FIGURES / name
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    print(f"wrote {path}")


def actuator_and_vision_foundations() -> None:
    rng = np.random.default_rng(7)
    commands = np.linspace(-120, 120, 25)
    rotary_bias = 1.8 + 0.015 * commands
    rotary_measured = commands + rotary_bias + rng.normal(0, 0.9, commands.size)
    rotary_error = rotary_measured - commands

    homing_trials = np.arange(1, 31)
    homing_error = rng.normal(0.0, 0.42, homing_trials.size)

    distances = np.linspace(0.25, 1.5, 20)
    pose_sigma_mm = 2.0 + 8.0 * distances**2
    pose_sigma_deg = 0.4 + 1.8 * distances**2

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(commands, rotary_error, "o-", color="#0f766e", lw=1.8)
    axes[0].axhline(0, color="#333333", lw=0.8)
    axes[0].set_title("Rotary actuator error")
    axes[0].set_xlabel("Commanded angle (deg)")
    axes[0].set_ylabel("Measured error (deg)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(homing_trials, homing_error, "o", color="#7c2d12")
    axes[1].axhline(np.mean(homing_error), color="#111827", lw=1.2, label="mean")
    axes[1].fill_between(
        homing_trials,
        np.mean(homing_error) - np.std(homing_error),
        np.mean(homing_error) + np.std(homing_error),
        color="#f97316",
        alpha=0.18,
        label="1 sigma",
    )
    axes[1].set_title("Homing repeatability")
    axes[1].set_xlabel("Trial")
    axes[1].set_ylabel("Home offset (deg)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    axes[2].plot(distances, pose_sigma_mm, color="#2563eb", lw=2, label="translation")
    ax2 = axes[2].twinx()
    ax2.plot(distances, pose_sigma_deg, color="#be123c", lw=2, label="rotation")
    axes[2].set_title("AprilTag pose uncertainty model")
    axes[2].set_xlabel("Camera distance (m)")
    axes[2].set_ylabel("Translation sigma (mm)")
    ax2.set_ylabel("Rotation sigma (deg)")
    axes[2].grid(alpha=0.25)

    lines = axes[2].lines + ax2.lines
    labels = [line.get_label() for line in lines]
    axes[2].legend(lines, labels, frameon=False, loc="upper left")
    savefig("01_actuation_perception_foundations.png")


def normalize_code(code: tuple[str, ...]) -> tuple[str, ...]:
    reverse = tuple(reversed(code))
    return min(code, reverse)


def sorting_robot() -> None:
    palette = ["red", "blue", "green", "yellow"]
    candidate_codes: list[tuple[str, ...]] = []
    for a in palette:
        for b in palette:
            for c in palette:
                code = normalize_code((a, b, c))
                if code not in candidate_codes:
                    candidate_codes.append(code)
    selected = candidate_codes[:10]
    bins = {code: i % 4 for i, code in enumerate(selected)}

    rng = np.random.default_rng(11)
    trials = 160
    noise = np.linspace(0.0, 0.22, 12)
    success_rates = []
    retry_rates = []

    for p in noise:
        successes = 0
        retries = 0
        for _ in range(trials):
            true_code = selected[rng.integers(0, len(selected))]
            scan = list(true_code if rng.random() > 0.5 else tuple(reversed(true_code)))
            for idx in range(len(scan)):
                if rng.random() < p:
                    scan[idx] = palette[rng.integers(0, len(palette))]
            decoded = normalize_code(tuple(scan))
            if decoded not in bins:
                retries += 1
                continue
            successes += int(bins[decoded] == bins[true_code])
        success_rates.append(successes / trials)
        retry_rates.append(retries / trials)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cell_colors = [[color for color in code] for code in selected]
    axes[0].imshow(np.arange(10 * 3).reshape(10, 3), cmap="gray", alpha=0)
    for row, code in enumerate(selected):
        for col, color in enumerate(code):
            axes[0].add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, color=color, ec="white", lw=2))
        axes[0].text(3.0, row, f"bin {bins[code] + 1}", va="center", fontsize=10)
    axes[0].set_xlim(-0.5, 4.4)
    axes[0].set_ylim(9.5, -0.5)
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_yticks(range(10))
    axes[0].set_yticklabels([f"code {i + 1}" for i in range(10)])
    axes[0].set_title("Orientation-invariant color labels")
    axes[0].tick_params(length=0)
    for spine in axes[0].spines.values():
        spine.set_visible(False)

    axes[1].plot(noise * 100, np.array(success_rates) * 100, "o-", color="#0f766e", lw=2, label="correct sort")
    axes[1].plot(noise * 100, np.array(retry_rates) * 100, "s-", color="#a16207", lw=2, label="retry / reject")
    axes[1].set_title("Decoder reliability under scan noise")
    axes[1].set_xlabel("Per-color misread probability (%)")
    axes[1].set_ylabel("Trial rate (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    savefig("02_sorting_robot_decoder.png")


def two_link_ik(x: np.ndarray, y: np.ndarray, l1: float, l2: float) -> tuple[np.ndarray, np.ndarray]:
    r2 = x**2 + y**2
    cos_q2 = np.clip((r2 - l1**2 - l2**2) / (2 * l1 * l2), -1, 1)
    q2 = np.arccos(cos_q2)
    q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    return q1, q2


def planar_manipulator() -> None:
    l1, l2 = 1.0, 0.82
    waypoints = np.array(
        [
            [0.45, 0.45],
            [1.20, 0.45],
            [0.55, 1.15],
            [0.85, 0.18],
            [1.35, 1.05],
        ]
    )
    points = []
    for start, end in zip(waypoints[:-1], waypoints[1:]):
        segment = np.linspace(start, end, 45, endpoint=False)
        points.append(segment)
    points.append(waypoints[-1:])
    path = np.vstack(points)

    q1, q2 = two_link_ik(path[:, 0], path[:, 1], l1, l2)
    ideal_x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    ideal_y = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)

    rng = np.random.default_rng(21)
    backlash = 0.012 * np.sign(np.gradient(q1))
    flex = 0.018 * np.sin(np.linspace(0, 6 * np.pi, len(q1)))
    actual_q1 = q1 + backlash + rng.normal(0, 0.004, len(q1))
    actual_q2 = q2 - 0.5 * backlash + flex + rng.normal(0, 0.004, len(q2))
    actual_x = l1 * np.cos(actual_q1) + l2 * np.cos(actual_q1 + actual_q2)
    actual_y = l1 * np.sin(actual_q1) + l2 * np.sin(actual_q1 + actual_q2)
    error_mm = 1000 * np.hypot(actual_x - ideal_x, actual_y - ideal_y)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    theta = np.linspace(0, 2 * np.pi, 400)
    axes[0].fill((l1 + l2) * np.cos(theta), (l1 + l2) * np.sin(theta), color="#e5e7eb", alpha=0.55)
    axes[0].fill(abs(l1 - l2) * np.cos(theta), abs(l1 - l2) * np.sin(theta), color="white")
    axes[0].plot(ideal_x, ideal_y, color="#2563eb", lw=2.5, label="commanded")
    axes[0].plot(actual_x, actual_y, color="#be123c", lw=1.5, alpha=0.85, label="simulated output")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title("Two-link drawing trajectory")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    axes[1].plot(error_mm, color="#7c2d12", lw=1.8)
    axes[1].axhline(np.mean(error_mm), color="#111827", lw=1, label=f"mean {np.mean(error_mm):.1f} mm")
    axes[1].set_title("Trajectory tracking error")
    axes[1].set_xlabel("Interpolated point")
    axes[1].set_ylabel("Error (mm)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    savefig("03_planar_manipulator_trajectory.png")


def make_occupancy(n: int = 80) -> np.ndarray:
    grid = np.zeros((n, n), dtype=bool)
    obstacles = [
        (22, 18, 10, 18),
        (48, 8, 10, 28),
        (32, 48, 26, 9),
        (62, 48, 8, 18),
    ]
    for cx, cy, w, h in obstacles:
        grid[max(cy - h // 2, 0) : min(cy + h // 2, n), max(cx - w // 2, 0) : min(cx + w // 2, n)] = True
    return grid


def astar(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    h, w = grid.shape
    open_set = [(0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    gscore = {start: 0.0}
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]
        for dx, dy in moves:
            nxt = (current[0] + dx, current[1] + dy)
            if not (0 <= nxt[0] < w and 0 <= nxt[1] < h) or grid[nxt[1], nxt[0]]:
                continue
            tentative = gscore[current] + math.hypot(dx, dy)
            if tentative < gscore.get(nxt, float("inf")):
                came_from[nxt] = current
                gscore[nxt] = tentative
                priority = tentative + math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                heapq.heappush(open_set, (priority, nxt))
    return []


def potential_field_path(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[float, float]]:
    obstacle_points = np.argwhere(grid)
    pos = np.array(start, dtype=float)
    goal_vec = np.array(goal, dtype=float)
    path = [tuple(pos)]
    for _ in range(600):
        attractive = 0.035 * (goal_vec - pos)
        repulsive = np.zeros(2)
        for oy, ox in obstacle_points[::3]:
            delta = pos - np.array([ox, oy], dtype=float)
            dist = np.linalg.norm(delta)
            if 0.1 < dist < 12:
                repulsive += 2.8 * (1.0 / dist - 1.0 / 12.0) * delta / dist**3
        step = attractive + repulsive
        norm = np.linalg.norm(step)
        if norm < 1e-6:
            break
        pos += 1.2 * step / max(norm, 1.0)
        pos = np.clip(pos, [0, 0], np.array(grid.shape[::-1]) - 1)
        path.append(tuple(pos))
        if np.linalg.norm(goal_vec - pos) < 1.5:
            break
    return path


def rover_navigation() -> None:
    grid = make_occupancy()
    start = (8, 10)
    goal = (72, 68)
    a_path = astar(grid, start, goal)
    p_path = potential_field_path(grid, start, goal)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].imshow(grid, origin="lower", cmap="Greys")
    if p_path:
        px, py = np.array(p_path).T
        axes[0].plot(px, py, color="#2563eb", lw=2.5, label="potential field")
    if a_path:
        ax, ay = np.array(a_path).T
        axes[0].plot(ax, ay, color="#be123c", lw=2, label="A*")
    axes[0].scatter(*start, c="#0f766e", s=70, marker="o", label="start")
    axes[0].scatter(*goal, c="#7c2d12", s=90, marker="*", label="goal")
    axes[0].set_title("Obstacle map and planned paths")
    axes[0].set_xlabel("x grid")
    axes[0].set_ylabel("y grid")
    axes[0].legend(frameon=False, loc="upper left")

    if a_path:
        waypoints = np.array(a_path[:: max(1, len(a_path) // 18)])
        state = np.array([start[0], start[1], 0.0], dtype=float)
        history = [state.copy()]
        wheel_base = 5.0
        dt = 0.12
        for waypoint in waypoints[1:]:
            target = np.array(waypoint, dtype=float)
            for _ in range(80):
                delta = target - state[:2]
                if np.linalg.norm(delta) < 0.9:
                    break
                desired_heading = math.atan2(delta[1], delta[0])
                heading_error = math.atan2(math.sin(desired_heading - state[2]), math.cos(desired_heading - state[2]))
                speed = min(5.0, 0.9 * np.linalg.norm(delta))
                omega = 2.4 * heading_error
                vr = speed + 0.5 * wheel_base * omega
                vl = speed - 0.5 * wheel_base * omega
                v = 0.5 * (vr + vl)
                yaw_rate = (vr - vl) / wheel_base
                state[0] += v * math.cos(state[2]) * dt
                state[1] += v * math.sin(state[2]) * dt
                state[2] += yaw_rate * dt
                history.append(state.copy())
        history = np.array(history)
        axes[1].imshow(grid, origin="lower", cmap="Greys")
        axes[1].plot(history[:, 0], history[:, 1], color="#0f766e", lw=2.4)
        axes[1].quiver(
            history[::25, 0],
            history[::25, 1],
            np.cos(history[::25, 2]),
            np.sin(history[::25, 2]),
            color="#111827",
            scale=18,
            width=0.006,
        )
    axes[1].scatter(*start, c="#0f766e", s=70, marker="o")
    axes[1].scatter(*goal, c="#7c2d12", s=90, marker="*")
    axes[1].set_title("Closed-loop rover path tracking")
    axes[1].set_xlabel("x grid")
    axes[1].set_ylabel("y grid")
    savefig("04_rover_navigation_planning.png")


def main() -> None:
    actuator_and_vision_foundations()
    sorting_robot()
    planar_manipulator()
    rover_navigation()


if __name__ == "__main__":
    main()
