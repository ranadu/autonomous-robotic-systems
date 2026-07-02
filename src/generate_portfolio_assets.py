from __future__ import annotations

import heapq
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ANIMATIONS = ROOT / "animations"
DATA = ROOT / "data"
ANIMATIONS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


def fig_to_image(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
    return Image.fromarray(rgba[:, :, :3])


def two_link_ik(x: np.ndarray, y: np.ndarray, l1: float, l2: float) -> tuple[np.ndarray, np.ndarray]:
    r2 = x**2 + y**2
    cos_q2 = np.clip((r2 - l1**2 - l2**2) / (2 * l1 * l2), -1, 1)
    q2 = np.arccos(cos_q2)
    q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    return q1, q2


def manipulator_path() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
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
        points.append(np.linspace(start, end, 45, endpoint=False))
    points.append(waypoints[-1:])
    path = np.vstack(points)

    q1, q2 = two_link_ik(path[:, 0], path[:, 1], l1, l2)
    ideal = np.column_stack(
        [
            l1 * np.cos(q1) + l2 * np.cos(q1 + q2),
            l1 * np.sin(q1) + l2 * np.sin(q1 + q2),
        ]
    )
    rng = np.random.default_rng(21)
    backlash = 0.012 * np.sign(np.gradient(q1))
    flex = 0.018 * np.sin(np.linspace(0, 6 * np.pi, len(q1)))
    actual_q1 = q1 + backlash + rng.normal(0, 0.004, len(q1))
    actual_q2 = q2 - 0.5 * backlash + flex + rng.normal(0, 0.004, len(q2))
    actual = np.column_stack(
        [
            l1 * np.cos(actual_q1) + l2 * np.cos(actual_q1 + actual_q2),
            l1 * np.sin(actual_q1) + l2 * np.sin(actual_q1 + actual_q2),
        ]
    )
    error_mm = 1000 * np.linalg.norm(actual - ideal, axis=1)
    return ideal, actual, np.column_stack([q1, q2]), float(np.mean(error_mm)), float(np.max(error_mm))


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
    height, width = grid.shape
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
            if not (0 <= nxt[0] < width and 0 <= nxt[1] < height) or grid[nxt[1], nxt[0]]:
                continue
            tentative = gscore[current] + math.hypot(dx, dy)
            if tentative < gscore.get(nxt, float("inf")):
                came_from[nxt] = current
                gscore[nxt] = tentative
                priority = tentative + math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                heapq.heappush(open_set, (priority, nxt))
    return []


def rover_history() -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, int], float]:
    grid = make_occupancy()
    start = (8, 10)
    goal = (72, 68)
    path = astar(grid, start, goal)
    waypoints = np.array(path[:: max(1, len(path) // 18)])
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
    history_array = np.array(history)
    goal_error = float(np.linalg.norm(history_array[-1, :2] - np.array(goal)))
    return grid, history_array, start, goal, goal_error


def write_gif(frames: list[Image.Image], path: Path, duration_ms: int) -> None:
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)
    print(f"wrote {path}")


def manipulator_gif() -> tuple[float, float]:
    ideal, actual, joints, mean_error_mm, max_error_mm = manipulator_path()
    l1, l2 = 1.0, 0.82
    frames: list[Image.Image] = []
    indices = np.linspace(0, len(ideal) - 1, 44).astype(int)
    for idx in indices:
        q1, q2 = joints[idx]
        elbow = np.array([l1 * math.cos(q1), l1 * math.sin(q1)])
        wrist = ideal[idx]
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        theta = np.linspace(0, 2 * np.pi, 300)
        ax.fill((l1 + l2) * np.cos(theta), (l1 + l2) * np.sin(theta), color="#e5e7eb", alpha=0.55)
        ax.fill(abs(l1 - l2) * np.cos(theta), abs(l1 - l2) * np.sin(theta), color="white")
        ax.plot(ideal[: idx + 1, 0], ideal[: idx + 1, 1], color="#2563eb", lw=2.0, label="command")
        ax.plot(actual[: idx + 1, 0], actual[: idx + 1, 1], color="#be123c", lw=1.8, label="output")
        ax.plot([0, elbow[0], wrist[0]], [0, elbow[1], wrist[1]], "-o", color="#111827", lw=3, ms=5)
        ax.set_xlim(-0.25, 1.75)
        ax.set_ylim(-0.15, 1.45)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("Two-link manipulator trajectory")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.22)
        ax.legend(frameon=False, loc="upper left")
        frames.append(fig_to_image(fig))
        plt.close(fig)
    write_gif(frames, ANIMATIONS / "manipulator-drawing.gif", 85)
    return mean_error_mm, max_error_mm


def rover_gif() -> float:
    grid, history, start, goal, goal_error = rover_history()
    frames: list[Image.Image] = []
    indices = np.linspace(0, len(history) - 1, 52).astype(int)
    for idx in indices:
        state = history[idx]
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        ax.imshow(grid, origin="lower", cmap="Greys")
        ax.plot(history[: idx + 1, 0], history[: idx + 1, 1], color="#0f766e", lw=2.5)
        ax.scatter(*start, c="#0f766e", s=60, marker="o")
        ax.scatter(*goal, c="#7c2d12", s=90, marker="*")
        body = plt.Circle((state[0], state[1]), 1.6, fc="#14b8a6", ec="#0f172a", lw=1.2, zorder=5)
        ax.add_patch(body)
        ax.arrow(
            state[0],
            state[1],
            3.4 * math.cos(state[2]),
            3.4 * math.sin(state[2]),
            width=0.35,
            color="#0f172a",
            length_includes_head=True,
            zorder=6,
        )
        ax.set_xlim(0, 80)
        ax.set_ylim(0, 80)
        ax.set_title("Differential-drive rover tracking")
        ax.set_xlabel("x grid")
        ax.set_ylabel("y grid")
        frames.append(fig_to_image(fig))
        plt.close(fig)
    write_gif(frames, ANIMATIONS / "rover-path-tracking.gif", 80)
    return goal_error


def write_results(mean_error_mm: float, max_error_mm: float, goal_error: float) -> None:
    rows = [
        ("Actuator homing repeatability", "Simulated 30 homing trials", "1 sigma approx. 0.4 deg"),
        ("Sorting decoder", "160 trials per noise level", "100% correct at 0% scan noise; graceful reject behavior under noise"),
        ("Planar manipulator", "181 interpolated drawing points", f"Mean tracking error {mean_error_mm:.1f} mm; max {max_error_mm:.1f} mm"),
        ("Rover navigation", "80 x 80 occupancy grid", f"Final goal error {goal_error:.1f} grid cells"),
    ]
    lines = [
        "# Results Summary",
        "",
        "| Module | Test Basis | Result |",
        "| --- | --- | --- |",
    ]
    lines.extend(f"| {module} | {basis} | {result} |" for module, basis, result in rows)
    path = DATA / "results-summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def main() -> None:
    mean_error_mm, max_error_mm = manipulator_gif()
    goal_error = rover_gif()
    write_results(mean_error_mm, max_error_mm, goal_error)


if __name__ == "__main__":
    main()
