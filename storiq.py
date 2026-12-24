"""StorIQ - university two-tier storage simulation.

Script version of StorIQ_simulation.ipynb. The notebook is the original;
this file is the same cells joined into one runnable program so the whole
study can be reproduced with `python storiq.py`.

Results (CSV tables and charts) are written to ./results/.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

RESULT_DIR = Path(os.environ.get("STORIQ_OUT", "results"))
FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(name):
    """Save the current matplotlib figure instead of opening a window."""
    import matplotlib.pyplot as plt

    path = FIGURE_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved figure:", path)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import simpy
from scipy import stats
import networkx as nx

print('Libraries imported: NumPy, Pandas, Matplotlib, SimPy, SciPy, NetworkX')


# TASK 1: Settings (storage sizes and simulation assumptions)

PRIMARY_CAPACITY = 100.0
SECONDARY_CAPACITY = 500.0
MIGRATION_THRESHOLD = 0.85
TARGET_USAGE = 0.70
NUM_INITIAL_FILES = 15
ARRIVAL_RATE = 1.5
SIMULATION_LENGTH = 35
START_TIME = 10.0
UPLOAD_PROBABILITY = 0.40
UPLOAD_SPEED = 40.0
MIGRATION_SPEED = 40.0
RETRIEVAL_SPEED = 20.0

STRATEGIES = [
    "No Migration",
    "FIFO / Oldest First",
    "Intelligent Priority",
]

# TASK 1: Server class - a storage server with a fixed capacity.
# Checks free space before it accepts a file.

class Server:
    """A storage server with a fixed capacity."""

    def __init__(self, name, capacity):
        self.name = name
        self.capacity = float(capacity)
        self.files = {}

    @property
    def used_capacity(self):
        return sum(file.size for file in self.files.values())

    @property
    def available_capacity(self):
        return self.capacity - self.used_capacity

    def add_file(self, file):
        """Add a file only when enough space is available."""
        if file.size <= self.available_capacity + 1e-9:
            self.files[file.file_id] = file
            file.location = self.name
            return True
        return False

    def remove_file(self, file_id):
        """Remove a file and return it."""
        return self.files.pop(file_id, None)


# TASK 2: File class - one file and its information.

class File:
    """A simple file and its information."""

    def __init__(self, file_id, size, creation_time, last_access_time,
                 access_count, importance):
        self.file_id = file_id
        self.size = float(size)
        self.creation_time = float(creation_time)
        self.last_access_time = float(last_access_time)
        self.access_count = int(access_count)
        self.importance = int(importance)  # 1 = low importance, 5 = very important
        self.location = "Primary"

# TASK 2: SimState - the shared state of ONE experiment.
# Creates the servers, the queue, the records and the counters,
# then puts the starting files on the Primary Server.

class SimState:
    """Everything one experiment needs: servers, queue, records and counters."""

    def __init__(self, strategy, initial_file_data):
        self.strategy = strategy
        self.env = simpy.Environment()
        self.service_queue = simpy.Resource(self.env, capacity=1)  # One request at a time

        self.primary = Server("Primary", PRIMARY_CAPACITY)
        self.secondary = Server("Secondary", SECONDARY_CAPACITY)

        self.file_map = {}  # file ID -> File object (every file that ever existed)
        self.request_records = []
        self.migration_records = []
        self.restore_records = []
        self.priority_records = []

        self.totals = {
            "accepted_uploads": 0,
            "rejected_uploads": 0,
            "busy_time": 0.0,
            "total_migration_time": 0.0,
            "total_restore_time": 0.0,
            "max_queue_length": 0,
        }

        self.load_initial_files(initial_file_data)

    def load_initial_files(self, initial_file_data):
        """TASK 2: Create fresh File objects and place them on Primary."""
        for data in initial_file_data:
            file = File(**data)
            if not self.primary.add_file(file):
                raise ValueError(f"Initial file {file.file_id} exceeds Primary capacity")
            self.file_map[file.file_id] = file


# TASK 3: Random data generation with NumPy.
# Same seed = same files and requests for all three experiments.
# Poisson decides how many requests; Exponential decides the gaps.

def generate_random_data(seed=42):
    """Generate initial files and a Poisson-arrival stream within a fixed window.

    Exponential inter-arrival times naturally produce a Poisson process.
    The same seed is reused across strategies for a fair paired comparison.
    """
    rng = np.random.default_rng(seed)

    initial_files = []
    for i in range(NUM_INITIAL_FILES):
        creation_time = float(rng.uniform(0, 8))
        initial_files.append({
            "file_id": f"F{i + 1:02d}",
            "size": round(float(rng.uniform(3, 6.5)), 2),
            "creation_time": creation_time,
            "last_access_time": float(rng.uniform(0, creation_time)),
            "access_count": int(rng.integers(0, 21)),
            "importance": int(rng.integers(1, 6)),
        })

    # Generate exponential inter-arrival times only inside the arrival window.
    requests = []
    current_arrival = START_TIME
    available_file_ids = [file["file_id"] for file in initial_files]
    request_number = 0
    arrival_end = START_TIME + SIMULATION_LENGTH

    while True:
        current_arrival += float(rng.exponential(scale=1 / ARRIVAL_RATE))
        if current_arrival > arrival_end:
            break

        request_number += 1
        is_upload = rng.random() < UPLOAD_PROBABILITY
        request_data = {
            "request_id": f"R{request_number:03d}",
            "arrival_time": current_arrival,
            "base_service_time": max(0.1, float(rng.exponential(scale=0.55))),
        }

        if is_upload:
            upload_file = {
                "file_id": f"U{request_number:03d}",
                "size": round(float(rng.uniform(1, 8)), 2),
                "creation_time": current_arrival,
                "last_access_time": current_arrival,
                "access_count": 0,
                "importance": int(rng.integers(1, 6)),
            }
            request_data["request_type"] = "Upload"
            request_data["upload_file"] = upload_file
            request_data["file_id"] = upload_file["file_id"]
            # Later downloads may request files uploaded earlier in the arrival stream.
            available_file_ids.append(upload_file["file_id"])
        else:
            request_data["request_type"] = "Download"
            request_data["file_id"] = str(rng.choice(available_file_ids))

        requests.append(request_data)

    return initial_files, requests


# TASK 4: One request in the queue (SimPy).
# The request waits in a FIFO queue, gets served, and its
# waiting time and service time are recorded.

def handle_request(state, request_data):
    """Process one upload/download request through the shared FIFO resource."""
    env = state.env
    service_queue = state.service_queue
    totals = state.totals

    yield env.timeout(max(0.0, request_data["arrival_time"] - env.now))
    arrival_time = env.now

    queue_request = service_queue.request()
    queue_length = len(service_queue.queue)
    totals["max_queue_length"] = max(totals["max_queue_length"], queue_length)

    yield queue_request
    service_start = env.now
    waiting_time = service_start - arrival_time

    retrieval_time = 0.0
    direct_service_time = request_data["base_service_time"]
    migration_time_before = totals["total_migration_time"]
    restore_time_before = totals["total_restore_time"]
    result = ""

    if request_data["request_type"] == "Upload":
        direct_service_time += request_data["upload_file"]["size"] / UPLOAD_SPEED
    else:
        requested_file = state.file_map.get(request_data["file_id"])
        if requested_file is None:
            result = "File not found (not uploaded or upload rejected)"
        elif requested_file.location == "Secondary":
            retrieval_time = requested_file.size / RETRIEVAL_SPEED
            direct_service_time += retrieval_time

    # The shared processing resource is occupied while the request is served.
    yield env.timeout(direct_service_time)
    totals["busy_time"] += direct_service_time

    if request_data["request_type"] == "Upload":
        new_file = File(**request_data["upload_file"])
        projected_usage = state.primary.used_capacity + new_file.size

        if state.strategy != "No Migration" and projected_usage >= (
            MIGRATION_THRESHOLD * state.primary.capacity
        ):
            yield from migrate_files_until_target(state, new_file.size)

        if state.primary.add_file(new_file):
            state.file_map[new_file.file_id] = new_file
            totals["accepted_uploads"] += 1
            result = "Upload accepted"
        else:
            totals["rejected_uploads"] += 1
            result = "Upload rejected - not enough storage"

    else:
        requested_file = state.file_map.get(request_data["file_id"])
        if requested_file is not None:
            if requested_file.location == "Secondary":
                yield from restore_requested_file(state, requested_file)
            requested_file.access_count += 1
            requested_file.last_access_time = env.now
            result = "Download completed"

    migration_time_for_request = (
        totals["total_migration_time"] - migration_time_before
    )
    restore_time_for_request = totals["total_restore_time"] - restore_time_before
    total_processing_time = env.now - service_start

    state.request_records.append({
        "request_id": request_data["request_id"],
        "request_type": request_data["request_type"],
        "file_id": request_data["file_id"],
        "arrival_time": arrival_time,
        "service_start_time": service_start,
        "waiting_time": waiting_time,
        "base_service_time": request_data["base_service_time"],
        "direct_service_time": direct_service_time,
        "service_time": total_processing_time,
        "total_processing_time": total_processing_time,
        "retrieval_time": retrieval_time,
        "migration_time_during_request": migration_time_for_request,
        "restore_time_during_request": restore_time_for_request,
        "queue_length_at_arrival": queue_length,
        "completion_time": env.now,
        "result": result,
    })

    service_queue.release(queue_request)


def run_queue_simulation(state, requests_data):
    """TASK 4: Create one SimPy process per request and run until all are done."""
    for request_data in requests_data:
        state.env.process(handle_request(state, request_data))
    state.env.run()


# TASK 5: File migration (Primary -> Secondary).
# choose_file_to_move picks the next file to move.
# migrate_files_until_target moves files until Primary is at 70% or less.


def choose_file_to_move(state):
    """TASK 5: Pick one file to move, using the strategy of this experiment."""
    candidates = list(state.primary.files.values())

    if state.strategy == "FIFO / Oldest First":
        # Oldest file first: smallest creation time comes first.
        candidates.sort(key=lambda file: file.creation_time)

    elif state.strategy == "Intelligent Priority":
        # TASK 7: rank files, protect important files, and record decisions.
        selected_file, ranking = choose_intelligent_file(
            candidates,
            state.secondary.available_capacity
        )
        for record in ranking:
            record["decision_time"] = state.env.now
            record["strategy"] = state.strategy
            state.priority_records.append(record)
        return selected_file

    else:
        return None

    # Select the first candidate that fits in the Secondary Server.
    for file in candidates:
        if file.size <= state.secondary.available_capacity + 1e-9:
            return file

    return None


def migrate_files_until_target(state, incoming_file_size):
    """TASK 5: Move files until the projected Primary usage is at most 70%, if possible."""
    primary = state.primary
    secondary = state.secondary
    totals = state.totals

    while primary.used_capacity + incoming_file_size > TARGET_USAGE * primary.capacity:
        file_to_move = choose_file_to_move(state)

        # Stop if there is no safe file to move or Secondary is full.
        if file_to_move is None:
            break

        transfer_time = file_to_move.size / MIGRATION_SPEED
        transfer_start = state.env.now

        # Migration uses the server, so other queued requests must wait.
        yield state.env.timeout(transfer_time)
        totals["busy_time"] += transfer_time
        totals["total_migration_time"] += transfer_time

        moved_file = primary.remove_file(file_to_move.file_id)

        # Safety rollback: never lose a file if Secondary refuses it.
        if moved_file is not None and not secondary.add_file(moved_file):
            primary.add_file(moved_file)
            break

        if moved_file is not None:
            state.migration_records.append({
                "file_id": moved_file.file_id,
                "file_size_gb": moved_file.size,
                "importance": moved_file.importance,
                "access_count": moved_file.access_count,
                "last_access_time": moved_file.last_access_time,
                "from_server": "Primary",
                "to_server": "Secondary",
                "start_time": transfer_start,
                "end_time": state.env.now,
                "transfer_time": transfer_time,
                "strategy": state.strategy,
            })


# TASK 6: File restore (Secondary -> Primary when a file is requested).
# A requested file on Secondary comes back to Primary if there is room.

def restore_requested_file(state, file):
    """TASK 6: Move a requested file back from Secondary to Primary if there is room."""
    primary = state.primary
    secondary = state.secondary

    # Not enough room under the 85% threshold: keep the file on Secondary.
    if primary.used_capacity + file.size > MIGRATION_THRESHOLD * primary.capacity:
        return

    restore_time = file.size / MIGRATION_SPEED
    restore_start = state.env.now
    yield state.env.timeout(restore_time)
    state.totals["busy_time"] += restore_time
    state.totals["total_restore_time"] += restore_time

    moved_file = secondary.remove_file(file.file_id)
    if moved_file is not None and primary.add_file(moved_file):
        state.restore_records.append({
            "file_id": moved_file.file_id,
            "file_size_gb": moved_file.size,
            "from_server": "Secondary",
            "to_server": "Primary",
            "start_time": restore_start,
            "end_time": state.env.now,
            "restore_time": restore_time,
            "strategy": state.strategy,
        })
    elif moved_file is not None:
        secondary.add_file(moved_file)

# TASK 6: Run one experiment, then run all three experiments.
# Same generated data for every experiment, so the comparison is fair.


def run_experiment(strategy, initial_file_data, requests_data):
    """TASK 6: Run one experiment and return its results."""
    state = SimState(strategy, initial_file_data)
    run_queue_simulation(state, requests_data)
    return build_results(state)

def run_all_experiments(seed=42):
    """TASK 6: Run No Migration, FIFO and Intelligent Priority on the same data."""
    initial_files, requests = generate_random_data(seed)

    summaries = []
    details = {}

    for strategy in STRATEGIES:
        summary, request_df, migration_df, priority_df = run_experiment(
            strategy,
            initial_files,
            requests
        )
        summaries.append(summary)
        details[strategy] = {
            "requests": request_df,
            "migrations": migration_df,
            "priority_ranking": priority_df,
        }

    summary_df = pd.DataFrame(summaries)
    return initial_files, requests, summary_df, details


# TASK 7: Experiment 3 - Intelligent Priority.
# Ranks files by importance, access count and last access time.
# Files with importance 5 are protected and never moved.

def intelligent_priority_key(file):
    """TASK 7: Lower values mean that the file should be considered for migration first."""
    return (
        file.importance,
        file.access_count,
        file.last_access_time,
    )


def choose_intelligent_file(files, secondary_available):
    """TASK 7: Choose the highest-priority eligible file that fits in Secondary.

    Files with importance 5 are protected and are never selected.
    Returns the selected file and a log of the ranking decision.
    """
    ordered_files = sorted(files, key=intelligent_priority_key)
    selected_file = None
    ranking_records = []

    for rank, file in enumerate(ordered_files, start=1):
        if file.importance == 5:
            decision = "Protected - importance is 5"
        elif selected_file is None and file.size <= secondary_available + 1e-9:
            selected_file = file
            decision = "Selected for migration"
        elif selected_file is None:
            decision = "Does not fit in Secondary"
        else:
            decision = "Not selected - a higher-priority file was selected"

        ranking_records.append({
            "priority_rank": rank,
            "file_id": file.file_id,
            "file_size_gb": file.size,
            "importance": file.importance,
            "access_count": file.access_count,
            "last_access_time": file.last_access_time,
            "decision": decision,
        })

    return selected_file, ranking_records


# TASK 8: Statistical analysis with Pandas.
# build_results turns one experiment's records into a summary.
# compare_experiment_results shows the three experiments side by side.

def build_results(state):
    """Calculate performance metrics and return detailed experiment records."""
    request_df = pd.DataFrame(state.request_records)
    migration_df = pd.DataFrame(state.migration_records)
    priority_df = pd.DataFrame(state.priority_records)
    totals = state.totals

    if not request_df.empty:
        average_waiting = request_df["waiting_time"].mean()
        average_service = request_df["service_time"].mean()
        retrieval_values = request_df.loc[
            request_df["retrieval_time"] > 0, "retrieval_time"
        ]
        average_retrieval = (
            retrieval_values.mean() if not retrieval_values.empty else 0.0
        )
        first_arrival = request_df["arrival_time"].min()
        # Measure from first arrival until the final request has completed.
        simulation_duration = max(state.env.now - first_arrival, 1e-9)
    else:
        average_waiting = average_service = average_retrieval = 0.0
        simulation_duration = 1.0

    # One shared SimPy Resource models the system's single processing resource.
    system_utilization = (
        totals["busy_time"] / simulation_duration
    ) * 100
    primary = state.primary
    secondary = state.secondary
    important_files_total = sum(
        1 for file in state.file_map.values() if file.importance == 5
    )
    important_files_migrated = sum(
        1 for record in state.migration_records if record["importance"] == 5
    )

    summary = {
        "Experiment": state.strategy,
        "Average Waiting Time": average_waiting,
        "Average Service Time": average_service,
        "Average Retrieval Time": average_retrieval,
        "System Utilization (%)": system_utilization,
        "Accepted Uploads": totals["accepted_uploads"],
        "Rejected Uploads": totals["rejected_uploads"],
        "Primary Used (GB)": primary.used_capacity,
        "Secondary Used (GB)": secondary.used_capacity,
        "Primary Usage (%)": (primary.used_capacity / primary.capacity) * 100,
        "Secondary Usage (%)": (secondary.used_capacity / secondary.capacity) * 100,
        "Number of Migrations": len(state.migration_records),
        "Important Files in System": important_files_total,
        "Important Files Migrated": important_files_migrated,
        "Total Migration Time": totals["total_migration_time"],
        "Number of Restores": len(state.restore_records),
        "Total Restore Time": totals["total_restore_time"],
        "Maximum Queue Length": totals["max_queue_length"],
        "Simulation Duration": simulation_duration,
    }

    return summary, request_df, migration_df, priority_df


def compare_experiment_results(summary_df):
    """TASK 8: Show the key results of the three experiments side by side."""
    columns = [
        "Experiment",
        "Average Waiting Time",
        "Average Service Time",
        "System Utilization (%)",
        "Rejected Uploads",
        "Important Files Migrated",
        "Primary Used (GB)",
        "Secondary Used (GB)",
        "Number of Migrations",
        "Average Retrieval Time",
        "Maximum Queue Length",
        "Total Migration Time",
        "Number of Restores",
        "Total Restore Time",
    ]
    available_columns = [column for column in columns if column in summary_df.columns]
    return summary_df[available_columns].round(2)


def run_multiple_replications(number_of_runs=30, base_seed=42):
    """Run paired replications and summarize mean/std for key metrics.

    Each replication uses the same seed across the three strategies, while
    different replications use different seeds.
    """
    all_rows = []
    for run_number in range(number_of_runs):
        seed = base_seed + run_number
        _, _, replication_summary, _ = run_all_experiments(seed=seed)
        replication_summary = replication_summary.copy()
        replication_summary["Replication"] = run_number + 1
        replication_summary["Seed"] = seed
        all_rows.append(replication_summary)

    raw_results = pd.concat(all_rows, ignore_index=True)
    metrics = [
        "Average Waiting Time", "Average Service Time",
        "Average Retrieval Time", "System Utilization (%)",
        "Rejected Uploads", "Number of Migrations",
        "Primary Used (GB)", "Secondary Used (GB)",
        "Maximum Queue Length",
    ]
    grouped = raw_results.groupby("Experiment")[metrics].agg(["mean", "std"])
    grouped.columns = [f"{metric} ({stat})" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()

    # Approximate 95% confidence intervals for the replication means.
    for metric in metrics:
        standard_error = grouped[f"{metric} (std)"] / np.sqrt(number_of_runs)
        grouped[f"{metric} (95% CI lower)"] = (
            grouped[f"{metric} (mean)"] - 1.96 * standard_error
        )
        grouped[f"{metric} (95% CI upper)"] = (
            grouped[f"{metric} (mean)"] + 1.96 * standard_error
        )

    return raw_results, grouped

def paired_strategy_tests(replication_results):
    """Compare each strategy with No Migration using paired t-tests."""

    metrics = [
        "Average Waiting Time",
        "Average Service Time",
        "Average Retrieval Time",
        "System Utilization (%)",
        "Rejected Uploads",
        "Number of Migrations",
        "Primary Used (GB)",
        "Secondary Used (GB)",
        "Maximum Queue Length",
    ]

    baseline = "No Migration"
    strategies_to_compare = [
        "FIFO / Oldest First",
        "Intelligent Priority",
    ]

    results = []

    for metric in metrics:
        for strategy in strategies_to_compare:

            baseline_data = replication_results[
                replication_results["Experiment"] == baseline
            ][["Replication", metric]]

            strategy_data = replication_results[
                replication_results["Experiment"] == strategy
            ][["Replication", metric]]

            paired = baseline_data.merge(
                strategy_data,
                on="Replication",
                suffixes=("_baseline", "_strategy")
            ).dropna()

            if len(paired) >= 2:
                test = stats.ttest_rel(
                    paired[f"{metric}_baseline"],
                    paired[f"{metric}_strategy"]
                )

                results.append({
                    "Metric": metric,
                    "Comparison": f"{strategy} vs {baseline}",
                    "Paired Runs": len(paired),
                    "T-Statistic": test.statistic,
                    "P-Value": test.pvalue,
                    "Significant (p < 0.05)": test.pvalue < 0.05
                })

    return pd.DataFrame(results)



# TASK 9: Charts with Matplotlib.
# Four comparison charts: waiting time, rejected uploads,
# storage on both servers, and server utilization.

def draw_charts(summary_df):
    """TASK 9: Draw the comparison charts."""
    experiments = summary_df["Experiment"]

    plt.figure(figsize=(9, 5))
    plt.bar(experiments, summary_df["Average Waiting Time"])
    plt.title("Average Waiting Time Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Waiting Time")
    plt.xticks(rotation=10)
    plt.tight_layout()
    save_figure("fig1_average_waiting_time")

    plt.figure(figsize=(9, 5))
    plt.bar(experiments, summary_df["Rejected Uploads"])
    plt.title("Rejected Uploads Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Number of Rejected Uploads")
    plt.xticks(rotation=10)
    plt.tight_layout()
    save_figure("fig2_rejected_uploads")

    x_positions = np.arange(len(summary_df))
    bar_width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(
        x_positions - bar_width / 2,
        summary_df["Primary Used (GB)"],
        bar_width,
        label="Primary",
    )
    plt.bar(
        x_positions + bar_width / 2,
        summary_df["Secondary Used (GB)"],
        bar_width,
        label="Secondary",
    )
    plt.title("Server Storage Usage")
    plt.xlabel("Experiment")
    plt.ylabel("Used Storage (GB)")
    plt.xticks(x_positions, experiments, rotation=10)
    plt.legend()
    plt.tight_layout()
    save_figure("fig3_server_storage_usage")

    plt.figure(figsize=(9, 5))
    plt.bar(experiments, summary_df["System Utilization (%)"])
    plt.title("System Processing Resource Utilization Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("System Utilization (%)")
    plt.xticks(rotation=10)
    plt.tight_layout()
    save_figure("fig4_system_utilization")

def draw_storage_network(details):
    """TASK 9: Use NetworkX to visualize the two-server storage topology.

    Edge labels show the number of file migrations/restores for each strategy.
    """
    graph = nx.DiGraph()
    graph.add_node("Primary Server", role="Primary storage")
    graph.add_node("Secondary Server", role="Secondary storage")
    graph.add_edge("Primary Server", "Secondary Server", action="Migration")
    graph.add_edge("Secondary Server", "Primary Server", action="Restore")

    strategies = list(details.keys())
    fig, axes = plt.subplots(1, len(strategies), figsize=(6 * len(strategies), 5))
    if len(strategies) == 1:
        axes = [axes]

    positions = {
        "Primary Server": (0, 0),
        "Secondary Server": (1.8, 0),
    }

    for axis, strategy in zip(axes, strategies):
        result = details[strategy]
        migration_count = len(result["migrations"])
        restore_count = (
            int(result["requests"]["restore_time_during_request"].gt(0).sum())
            if not result["requests"].empty and "restore_time_during_request" in result["requests"]
            else 0
        )
        edge_labels = {
            ("Primary Server", "Secondary Server"): f"Migrations: {migration_count}",
            ("Secondary Server", "Primary Server"): f"Restores: {restore_count}",
        }

        nx.draw_networkx(
            graph,
            pos=positions,
            ax=axis,
            node_size=3000,
            node_color=["#9ecae1", "#c7e9c0"],
            font_size=9,
            font_weight="bold",
            arrows=True,
            arrowsize=20,
        )
        nx.draw_networkx_edge_labels(
            graph, pos=positions, edge_labels=edge_labels, ax=axis, font_size=8
        )
        axis.set_title(strategy)
        axis.axis("off")

    fig.suptitle("StorIQ Storage Network - Migration and Restore Flow")
    plt.tight_layout()
    save_figure("fig5_storage_network")

# TASK 9: Main program - run everything, print results,
# save CSV files and draw the charts.

if __name__ == "__main__":
    initial_files, requests, summary_df, details = run_all_experiments(seed=42)

    print("StorIQ - University Server Storage Simulation")
    print("Number of initial files:", len(initial_files))
    print("Number of generated requests:", len(requests))
    print("Initial Primary storage (GB):", round(sum(f["size"] for f in initial_files), 2))
    print("\nEXPERIMENT COMPARISON")
    print(compare_experiment_results(summary_df).to_string(index=False))

    # Save tables so they can be added to the final project report.
    summary_df.to_csv("storiq_summary.csv", index=False)
    for strategy, result in details.items():
        safe_name = strategy.lower().replace(" ", "_").replace("/", "_")
        result["requests"].to_csv(f"requests_{safe_name}.csv", index=False)
        result["migrations"].to_csv(f"migrations_{safe_name}.csv", index=False)
        if not result["priority_ranking"].empty:
            result["priority_ranking"].to_csv(
                f"priority_ranking_{safe_name}.csv", index=False
            )

    intelligent_log = details["Intelligent Priority"]["priority_ranking"]
    if not intelligent_log.empty:
        print("\nINTELLIGENT PRIORITY DECISIONS")
        print(intelligent_log.head(15).to_string(index=False))

    # Additional statistical validation across independent random scenarios.
    replication_results, replication_summary = run_multiple_replications(
        number_of_runs=30, base_seed=42
    )
    replication_results.to_csv("storiq_replication_results.csv", index=False)
    replication_summary.to_csv("storiq_replication_summary.csv", index=False)

    print("\nMULTIPLE-REPLICATION SUMMARY (30 RUNS)")
    print(replication_summary.round(2).to_string(index=False))

    paired_tests = paired_strategy_tests(replication_results)
    paired_tests.to_csv("storiq_paired_statistical_tests.csv", index=False)
    print("\nSCIPY PAIRED T-TESTS (versus No Migration)")
    print(paired_tests.round(4).to_string(index=False))

    print("\nCSV files were saved in the current folder (on Colab: /content).")
    draw_charts(summary_df)
    draw_storage_network(details)
