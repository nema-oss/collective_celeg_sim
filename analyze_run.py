
#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np


def load_simulation_parameters(run_dir: Path) -> dict:
    with open(run_dir / "simulation_parameters.json") as f:
        return json.load(f)


def load_mean_neighbors(run_dir: Path, worm_count: int) -> dict:
    path = run_dir / "n_neighbors.dat"

    with open(path, "rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=2)

        if header.size != 2:
            raise ValueError("Invalid n_neighbors.dat header.")

        n_steps, n_agents = map(int, header)

        if n_agents != worm_count:
            raise ValueError(
                f"Header reports {n_agents} agents, "
                f"but simulation_parameters.json reports {worm_count}."
            )

        data = np.fromfile(f, dtype=np.int32)

    if data.size != n_steps * worm_count:
        raise ValueError(
            f"Expected {n_steps * worm_count} values, "
            f"got {data.size}."
        )

    neighbors = data.reshape(n_steps, worm_count)

    # Mean number of neighbors per agent, averaged over time
    mean_per_agent = neighbors.mean(axis=0)

    # Population mean
    mean_over_time = neighbors.mean(axis=1)

    # Overall statistics
    mean_neighbors = float(mean_over_time.mean())
    mean_neighbors_last_half = float(mean_over_time[n_steps // 2:].mean())
    max_neighbors = int(neighbors.max())
    max_population_mean = float(mean_over_time.max())

    return {
        "mean_neighbors_per_agent": mean_per_agent,
        "mean_neighbors": mean_neighbors,
        "mean_neighbors_last_half": mean_neighbors_last_half,
        "max_neighbors": max_neighbors,
        "max_population_mean": max_population_mean,
        "mean_neighbors_over_time": mean_over_time,
        "n_steps": n_steps,
    }

def load_mean_food_intake(run_dir: Path) -> float:
    """
    food_intake.dat:
        Headerless stream of scalar values, one per timestep.
    """
    path = run_dir / "food_intake.dat"

    data = np.fromfile(path, dtype=np.float32)

    if data.size == 0:
        raise ValueError("food_intake.dat is empty.")

    return float(data.mean())


def load_last_frame_positions(
        run_dir: Path,
        worm_count: int
) -> np.ndarray:
    """
    positions_b.dat:
        Header: int32 (n_steps, worm_count)
        Data: float32, three values per agent (x, y, angle).
    """
    path = run_dir / "positions_b.dat"

    with open(path, "rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=2)

        if header.size != 2:
            raise ValueError("Invalid positions_b.dat header.")

        n_steps, n_agents = map(int, header)

        if n_agents != worm_count:
            raise ValueError(
                f"Header reports {n_agents} agents, "
                f"but expected {worm_count}."
            )

        frame_values = worm_count * 3
        frame_bytes = frame_values * np.dtype(np.float32).itemsize

        expected_size = 8 + n_steps * frame_bytes
        actual_size = path.stat().st_size

        if actual_size != expected_size:
            raise ValueError(
                f"Unexpected positions_b.dat size: "
                f"expected {expected_size}, got {actual_size}."
            )

        f.seek(-frame_bytes, 2)

        positions = np.fromfile(
            f, dtype=np.float32, count=frame_values
        )

    return positions.reshape(worm_count, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-name", default="run_summary.npz")
    args = ap.parse_args()

    run_dir = args.run_dir

    params = load_simulation_parameters(run_dir)
    worm_count = int(params["WORM_COUNT"])

    neighbor_stats = load_mean_neighbors(run_dir, worm_count)

    mean_food_intake = load_mean_food_intake(run_dir)

    last_positions = load_last_frame_positions(run_dir, worm_count)

    out_path = run_dir / args.out_name

    np.savez_compressed(
        out_path,
        lambda_value=params["LAMBDA"],
        worm_count=worm_count,
        width=params["WIDTH"],
        height=params["HEIGHT"],
        n_steps=neighbor_stats["n_steps"],
        mean_neighbors=neighbor_stats["mean_neighbors"],
        mean_neighbors_per_agent=neighbor_stats["mean_neighbors_per_agent"],
        mean_neighbors_last_half=neighbor_stats["mean_neighbors_last_half"],
        max_neighbors=neighbor_stats["max_neighbors"],
        max_population_mean=neighbor_stats["max_population_mean"],
        mean_neighbors_over_time=neighbor_stats["mean_neighbors_over_time"],
        mean_food_intake=mean_food_intake,
        last_positions=last_positions,
    )

    print(
        f"*** Wrote {out_path}\n"
        f"*** Mean neighbors: {neighbor_stats["mean_neighbors"]:.4f}\n"
        f"*** Mean food intake: {mean_food_intake:.6f}"
    )


if __name__ == "__main__":
    main()
