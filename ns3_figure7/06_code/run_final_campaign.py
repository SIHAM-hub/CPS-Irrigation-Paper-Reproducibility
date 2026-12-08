# Adapted from the archived Figure7_Reproducibility.ipynb, cell 69.
# Scientific computations unchanged. Only CLI, paths, and console display adapted.
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import json
from scipy.stats import t as student_t

# =========================================================
# 1. PATHS
# =========================================================

parser = argparse.ArgumentParser(description="Reproduce the final seven-day offline CPS analysis from archived ns-3 traces.")
parser.add_argument("--package", type=Path, required=True, help="Root of ns3_figure7 candidate package")
parser.add_argument("--output", type=Path, required=True, help="New output directory, outside the package")
parser.add_argument("--network", type=Path, help="Optional replacement directory with independently regenerated network traces")
args = parser.parse_args()
root = args.package.resolve()
folder = args.network.resolve() if args.network else root / "01_network"
pilot = root / "03_pilot" / "Integrated_CPS_Pilot"
output = args.output.resolve()
if output == root or root in output.parents:
    raise ValueError("Output must be outside the archived input package")
required = [folder / f"long_M{m}_S{s}_packets.csv" for m in (0, 1) for s in range(1, 11)]
required += [pilot / "7Days_CPS_all_opportunities.csv", root / "02_protocol" / "External_Source_Calendars.csv", root / "02_protocol" / "C_experimental_protocol.json"]
for path in required:
    if not path.is_file():
        raise FileNotFoundError(path)
output.mkdir(parents=True, exist_ok=False)

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

with (root / "02_protocol" / "C_experimental_protocol.json").open(encoding="utf-8") as f:
    protocol = json.load(f)

params = protocol["source_parameters"]

# =========================================================
# 2. CONFIGURATION
# =========================================================

DAY = 86400
duration = 7 * DAY
time_step = 300

timeline = np.arange(
    time_step, duration, time_step
)

seeds = range(1, 11)
zones = range(7)

loads = np.array([1, 2, 5, 10, 30])

phase_duration = duration / 5

target_load = loads[
    np.minimum(
        (timeline // phase_duration).astype(int),
        4
    )
]

minimum_confidence = protocol["minimum_confidence"]
deadline = protocol["decision_deadline_s"]

sensor_multiplier = np.array(
    protocol["sensor_multiplier"]
)

satellite_available = np.array(
    protocol["satellite_available"]
)

priors = np.array([
    params["IOT"]["prior"],
    params["NDVI"]["prior"],
    params["MODEL"]["prior"]
])

multipliers = {
    "A1": [1.00, 1.00, 1.00],
    "B2": [0.55, 1.05, 1.10],
    "B3": [0.00, 1.10, 1.20]
}

calendars = [
    "REGULAR",
    "MISSED_DAILY_INPUT"
]

assert len(timeline) == 2015

assert minimum_confidence == 0.18
assert deadline == 30

assert params["IOT"]["max_aoi"] == 900
assert params["NDVI"]["max_aoi"] == 172800
assert params["MODEL"]["max_aoi"] == 21600

# =========================================================
# 3. REUSE EXACT PILOT CALENDARS
# =========================================================

external = pd.read_csv(
    root / "02_protocol" / "External_Source_Calendars.csv"
)

external.to_csv(
    output / "External_Source_Calendars.csv",
    index=False
)

def cached_age(generated, received, times):

    generated = np.asarray(generated, dtype=float)
    received = np.asarray(received, dtype=float)

    order = np.argsort(received, kind="stable")

    generated = generated[order]
    received = received[order]

    idx = np.searchsorted(
        received, times, side="right"
    ) - 1

    exists = idx >= 0

    age = np.full(len(times), np.nan)

    age[exists] = (
        times[exists]
        - generated[idx[exists]]
    )

    return age, exists


ndvi = external[
    external["source"] == "NDVI"
]

ndvi_aoi, ndvi_exists = cached_age(
    ndvi["generated_s"],
    ndvi["received_s"],
    timeline
)

model_information = {}

for calendar in calendars:

    sub = external[
        (external["source"] == "MODEL")
        & (external["calendar"] == calendar)
    ]

    assert len(sub) > 0

    model_information[calendar] = cached_age(
        sub["generated_s"],
        sub["received_s"],
        timeline
    )

# =========================================================
# 4. RELIABILITY MODEL
# =========================================================

def reliability(
    source,
    age,
    variance,
    exists,
    scenario_factor=1.0
):

    cfg = params[source]

    valid = (
        exists
        & np.isfinite(age)
        & (age >= 0)
        & (age <= cfg["max_aoi"])
    )

    value = (
        cfg["r0"]
        * np.exp(-cfg["decay"] * age)
        * np.exp(
            -variance / cfg["variance_scale"]
        )
        * scenario_factor
    )

    return np.where(
        valid,
        np.clip(value, 0, 1),
        0.0
    )

# =========================================================
# 5. FUSION ENGINE
# =========================================================

def fuse(reliabilities):

    raw = reliabilities * priors

    total = raw.sum(axis=1)

    weights = np.divide(
        raw,
        total[:, None],
        out=np.zeros_like(raw),
        where=total[:, None] > 0
    )

    confidence = (
        weights * reliabilities
    ).sum(axis=1)

    available = (
        (total > 0)
        & (confidence >= minimum_confidence)
        & (
            protocol["inference_latency_s"]["FULL_CPS"]
            <= deadline
        )
    ).astype(int)

    return available, confidence, weights

# =========================================================
# 6. NETWORK STATE PROJECTOR
# =========================================================

def project_network_state(telemetry):

    data = telemetry.sort_values(
        "generated_s", kind="stable"
    )

    gen = data["generated_s"].to_numpy()
    rx = data["rx_s"].to_numpy()

    latency = data["latency_s"].to_numpy()

    delivered = (
        (data["received"].to_numpy() == 1)
        & np.isfinite(rx)
    )

    per20 = np.zeros(len(timeline))
    aoi_network = np.zeros(len(timeline))
    latency95 = np.zeros(len(timeline))

    # Number of observations generated by each instant

    generated_counts = np.searchsorted(
        gen, timeline, side="right"
    )

    for i, (time, end) in enumerate(
        zip(timeline, generated_counts)
    ):

        # Latest 20 generated observations

        start = max(0, end - 20)

        if end > start:

            received_now = (
                delivered[start:end]
                & (rx[start:end] <= time)
            )

            per20[i] = (
                1.0 - received_now.mean()
            )

        # Observations actually accessible at time t

        indices = np.flatnonzero(
            delivered[:end]
            & (rx[:end] <= time)
        )

        if len(indices):

            latest = indices[-1]

            aoi_network[i] = max(
                0.0,
                time - gen[latest]
            )

            recent = indices[-20:]

            values = np.sort(
                latency[recent] * 1000
            )

            rank = max(
                1,
                int(np.ceil(0.95 * len(values)))
            )

            latency95[i] = values[rank - 1]

        else:

            aoi_network[i] = time

    b2 = per20 >= 0.40
    b3 = aoi_network >= 300
    b4 = latency95 >= 2000

    # Same experimental priority as the verified pilot

    context = np.where(
        b3,
        "B3",
        np.where(b2, "B2", "A1")
    )

    return (
        per20,
        aoi_network,
        latency95,
        b2,
        b3,
        b4,
        context
    )

# =========================================================
# 7. RESULT CONTAINERS
# =========================================================

global_results = []
load_results = []
zone_results = []
hourly_results = []
context_results = []
network_results = []
adaptation_results = []

groups = [
    "seed",
    "condition",
    "experiment",
    "calendar"
]

metrics = [
    "sensor_only_available",
    "baseline_available",
    "cps_available"
]

eligibility_metrics = [
    "iot_eligible",
    "ndvi_eligible",
    "model_eligible"
]

weight_metrics = [
    "weight_iot",
    "weight_ndvi",
    "weight_model"
]

count_metrics = [
    "rescued",
    "lost",
    "rescued_vs_original",
    "lost_vs_original"
]

# =========================================================
# 8. PROCESS ALL TEN SEEDS
# =========================================================

for seed in seeds:

    print(f"\nProcessing seed {seed}/10")

    results = []

    for mode in [0, 1]:

        condition = (
            "CONTROL" if mode == 0
            else "PROGRESSIVE"
        )

        packets = pd.read_csv(
            folder / f"long_M{mode}_S{seed}_packets.csv"
        )

        for col in ["rx_s", "latency_s", "tx_s"]:

            packets[col] = pd.to_numeric(
                packets[col], errors="coerce"
            )

        telemetry = packets[
            packets["traffic_type"] == "TELEMETRY"
        ].copy()

        assert len(telemetry) == 14112

        # -------------------------------------------------
        # NETWORK PERFORMANCE BY LOAD
        # -------------------------------------------------

        telemetry["load"] = loads[
            np.minimum(
                (
                    telemetry["generated_s"].to_numpy()
                    // phase_duration
                ).astype(int),
                4
            )
        ]

        telemetry["transmitted"] = (
            telemetry["tx_s"].notna().astype(int)
        )

        network = telemetry.groupby("load").agg(
            generated=("uid", "size"),
            transmitted=("transmitted", "sum"),
            received=("received", "sum")
        ).reset_index()

        network["PDR_pct"] = (
            100 * network["received"]
            / network["generated"]
        )

        network["PDR_transmitted_pct"] = (
            100 * network["received"]
            / network["transmitted"].replace(0, np.nan)
        )

        network["seed"] = seed
        network["condition"] = condition

        network_results.append(network)

        # -------------------------------------------------
        # EACH MANAGEMENT ZONE
        # -------------------------------------------------

        for zone in zones:

            zone_data = telemetry[
                telemetry["zone"] == zone
            ]

            rx = zone_data[
                (zone_data["received"] == 1)
                & zone_data["rx_s"].notna()
            ].sort_values(["rx_s", "uid"])

            iot_aoi, iot_exists = cached_age(
                rx["generated_s"],
                rx["rx_s"],
                timeline
            )

            iot_std = (
                params["IOT"]["std"]
                / max(sensor_multiplier[zone], 0.10)
            )

            iot_variance = iot_std**2

            # ---------------------------------------------
            # ORIGINAL SENSOR_ONLY
            # ---------------------------------------------

            sensor_confidence = reliability(
                "IOT",
                iot_aoi,
                0.0,
                iot_exists
            )

            sensor_only = (
                (sensor_confidence >= minimum_confidence)
                & (
                    protocol["inference_latency_s"]
                    ["SENSOR_ONLY"] <= deadline
                )
            ).astype(int)

            # ---------------------------------------------
            # NETWORK SCENARIO DETECTION
            # ---------------------------------------------

            (
                per20,
                aoi_network,
                latency95,
                b2,
                b3,
                b4,
                detected_context
            ) = project_network_state(zone_data)

            contexts = {
                "E1_FIXED_A1": np.full(
                    len(timeline), "A1"
                ),
                "E2_DETECTED": detected_context
            }

            # ---------------------------------------------
            # E1 AND E2
            # ---------------------------------------------

            for experiment, context in contexts.items():

                factors = np.array([
                    multipliers[s] for s in context
                ])

                r_iot = reliability(
                    "IOT",
                    iot_aoi,
                    iot_variance,
                    iot_exists,
                    factors[:, 0]
                )

                # Controlled single-source baseline

                mono = np.column_stack([
                    r_iot,
                    np.zeros(len(timeline)),
                    np.zeros(len(timeline))
                ])

                baseline, baseline_conf, _ = fuse(mono)

                # -----------------------------------------
                # EXTERNAL SOURCE CALENDARS
                # -----------------------------------------

                for calendar in calendars:

                    model_aoi, model_exists = (
                        model_information[calendar]
                    )

                    r_ndvi = reliability(
                        "NDVI",
                        ndvi_aoi,
                        (0.50 * params["NDVI"]["std"])**2,
                        ndvi_exists
                        & satellite_available[zone],
                        factors[:, 1]
                    )

                    r_model = reliability(
                        "MODEL",
                        model_aoi,
                        params["MODEL"]["std"]**2,
                        model_exists,
                        factors[:, 2]
                    )

                    reliabilities = np.column_stack([
                        r_iot,
                        r_ndvi,
                        r_model
                    ])

                    cps, confidence, weights = fuse(
                        reliabilities
                    )

                    # Single-source equivalence

                    expired = (
                        (r_ndvi == 0)
                        & (r_model == 0)
                    )

                    assert np.array_equal(
                        cps[expired],
                        baseline[expired]
                    )

                    assert np.allclose(
                        confidence[expired],
                        baseline_conf[expired]
                    )

                    result = pd.DataFrame({
                        "seed": seed,
                        "condition": condition,
                        "experiment": experiment,
                        "calendar": calendar,
                        "zone": zone,

                        "timestamp_s": timeline,
                        "time_days": timeline / DAY,
                        "load": target_load,

                        "context": context,
                        "per20": per20,
                        "network_aoi_s": aoi_network,
                        "latency95_ms": latency95,

                        "B2_detected": b2.astype(int),
                        "B3_detected": b3.astype(int),
                        "B4_detected": b4.astype(int),

                        "iot_aoi_s": iot_aoi,
                        "ndvi_aoi_s": ndvi_aoi,
                        "model_aoi_s": model_aoi,

                        "iot_eligible":
                            (r_iot > 0).astype(int),

                        "ndvi_eligible":
                            (r_ndvi > 0).astype(int),

                        "model_eligible":
                            (r_model > 0).astype(int),

                        "sensor_only_available":
                            sensor_only,

                        "baseline_available":
                            baseline,

                        "cps_available": cps,

                        "baseline_confidence":
                            baseline_conf,

                        "cps_confidence":
                            confidence,

                        "weight_iot": weights[:, 0],
                        "weight_ndvi": weights[:, 1],
                        "weight_model": weights[:, 2],

                        "rescued": (
                            (baseline == 0)
                            & (cps == 1)
                        ).astype(int),

                        "lost": (
                            (baseline == 1)
                            & (cps == 0)
                        ).astype(int),

                        "rescued_vs_original": (
                            (sensor_only == 0)
                            & (cps == 1)
                        ).astype(int),

                        "lost_vs_original": (
                            (sensor_only == 1)
                            & (cps == 0)
                        ).astype(int)
                    })

                    results.append(result)

    # =====================================================
    # 9. VERIFY EACH SEED
    # =====================================================

    df = pd.concat(
        results, ignore_index=True
    )

    assert len(df) == 112840

    keys = groups + [
        "zone",
        "timestamp_s"
    ]

    assert not df.duplicated(keys).any()

    assert df.groupby(groups).size().eq(14105).all()

    # -----------------------------------------------------
    # REPRODUCE THE VERIFIED NATIVE PILOT
    # -----------------------------------------------------

    if seed == 1:

        reference = pd.read_csv(
            pilot / "7Days_CPS_all_opportunities.csv"
        )

        check_columns = (
            metrics
            + eligibility_metrics
            + weight_metrics
            + [
                "baseline_confidence",
                "cps_confidence",
                "per20",
                "network_aoi_s",
                "latency95_ms",
                "B2_detected",
                "B3_detected",
                "B4_detected"
            ]
        )

        comparison = df[
            keys + check_columns + ["context"]
        ].merge(
            reference[
                keys + check_columns + ["context"]
            ],
            on=keys,
            suffixes=("_new", "_old"),
            validate="one_to_one"
        )

        assert len(comparison) == 112840

        for col in check_columns:

            assert np.allclose(
                comparison[f"{col}_new"],
                comparison[f"{col}_old"],
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True
            ), col

        assert np.array_equal(
            comparison["context_new"],
            comparison["context_old"]
        )

        print(
            "Seed 1 native-verified pilot "
            "reproduced exactly within numerical tolerance"
        )

    # =====================================================
    # 10. SAVE RAW OPPORTUNITIES
    # =====================================================

    df.to_csv(
        output / f"7Days_CPS_Seed_{seed:02d}.csv.gz",
        index=False,
        compression="gzip"
    )

    # =====================================================
    # 11. AGGREGATION
    # =====================================================

    def aggregate(group_columns):

        means = (
            df.groupby(group_columns)[
                metrics
                + eligibility_metrics
                + weight_metrics
            ].mean()
        )

        means[
            metrics + eligibility_metrics
        ] *= 100

        counts = df.groupby(
            group_columns
        )[count_metrics].sum()

        means = means.join(counts)

        means["gain_pp"] = (
            means["cps_available"]
            - means["baseline_available"]
        )

        means["gain_vs_original_pp"] = (
            means["cps_available"]
            - means["sensor_only_available"]
        )

        return means.reset_index()

    global_results.append(
        aggregate(groups)
    )

    load_results.append(
        aggregate(groups + ["load"])
    )

    zone_results.append(
        aggregate(groups + ["zone"])
    )

    # =====================================================
    # 12. HOURLY FIGURE DATA
    # =====================================================

    df["TimeBin"] = (
        df["timestamp_s"] // 3600
    ).astype(int)

    hourly = df.groupby(
        groups + ["zone", "TimeBin"]
    )[
        metrics + eligibility_metrics
    ].mean().reset_index()

    hourly["time_days"] = (
        hourly["TimeBin"] + 0.5
    ) / 24

    hourly_results.append(hourly)

    # =====================================================
    # 13. CONTEXT DISTRIBUTION
    # =====================================================

    diagnostic = df[
        (df["experiment"] == "E2_DETECTED")
        & (df["calendar"] == "REGULAR")
    ].copy()

    for context in ["A1", "B2", "B3"]:

        diagnostic[context] = (
            diagnostic["context"] == context
        ).astype(int)

    context_columns = [
        "A1", "B2", "B3",
        "B2_detected",
        "B3_detected",
        "B4_detected"
    ]

    context_results.append(
        diagnostic.groupby([
            "seed", "condition", "load"
        ])[context_columns]
        .mean().mul(100).reset_index()
    )

    # =====================================================
    # 14. PAIRED EFFECT OF CONTEXT ADAPTATION
    # =====================================================

    pair_keys = [
        "seed", "condition", "calendar",
        "zone", "timestamp_s"
    ]

    e1 = df[
        df["experiment"] == "E1_FIXED_A1"
    ]

    e2 = df[
        df["experiment"] == "E2_DETECTED"
    ]

    paired = e1[
        pair_keys + ["cps_available"]
    ].merge(
        e2[pair_keys + ["cps_available"]],
        on=pair_keys,
        suffixes=("_E1", "_E2"),
        validate="one_to_one"
    )

    assert len(paired) == 56420

    paired["gain"] = (
        paired["cps_available_E2"]
        - paired["cps_available_E1"]
    )

    paired["context_rescued"] = (
        paired["gain"] == 1
    ).astype(int)

    paired["context_lost"] = (
        paired["gain"] == -1
    ).astype(int)

    adaptation = paired.groupby([
        "seed", "condition", "calendar"
    ]).agg(
        DAR_E1=("cps_available_E1", "mean"),
        DAR_E2=("cps_available_E2", "mean"),
        gain_pp=("gain", "mean"),
        rescued=("context_rescued", "sum"),
        lost=("context_lost", "sum")
    ).reset_index()

    adaptation[
        ["DAR_E1", "DAR_E2", "gain_pp"]
    ] *= 100

    adaptation_results.append(adaptation)

    print(
        f"Seed {seed}: 112840 rows "
        "verified and saved"
    )

    del df, results

# =========================================================
# 15. COMBINE SEED-LEVEL RESULTS
# =========================================================

global_seed = pd.concat(
    global_results, ignore_index=True
)

load_seed = pd.concat(
    load_results, ignore_index=True
)

zone_seed = pd.concat(
    zone_results, ignore_index=True
)

hourly_seed = pd.concat(
    hourly_results, ignore_index=True
)

context_seed = pd.concat(
    context_results, ignore_index=True
)

network_seed = pd.concat(
    network_results, ignore_index=True
)

adaptation_seed = pd.concat(
    adaptation_results, ignore_index=True
)

assert len(global_seed) == 80
assert len(load_seed) == 400
assert len(zone_seed) == 560

# =========================================================
# 16. CONFIDENCE INTERVALS ACROSS TEN SEEDS
# =========================================================

def statistics(data, grouping, columns):

    rows = []

    for key, group in data.groupby(grouping):

        if not isinstance(key, tuple):
            key = (key,)

        for metric in columns:

            values = group[metric].to_numpy()

            n = len(values)

            assert n == 10
            assert group["seed"].nunique() == 10

            mean = values.mean()
            sd = values.std(ddof=1)

            margin = (
                student_t.ppf(0.975, n - 1)
                * sd / np.sqrt(n)
            )

            rows.append({
                **dict(zip(grouping, key)),
                "metric": metric,
                "n": n,
                "mean": mean,
                "sd": sd,
                "ci95_low": mean - margin,
                "ci95_high": mean + margin
            })

    return pd.DataFrame(rows)


final_metrics = metrics + [
    "gain_pp",
    "gain_vs_original_pp"
]

global_stats = statistics(
    global_seed,
    groups[1:],
    final_metrics
)

load_stats = statistics(
    load_seed,
    groups[1:] + ["load"],
    final_metrics
)

zone_stats = statistics(
    zone_seed,
    groups[1:] + ["zone"],
    final_metrics
)

network_stats = statistics(
    network_seed,
    ["condition", "load"],
    ["PDR_pct"]
)

adaptation_stats = statistics(
    adaptation_seed,
    ["condition", "calendar"],
    ["DAR_E1", "DAR_E2", "gain_pp"]
)

# =========================================================
# 17. FINAL MEAN RESULTS
# =========================================================

global_mean = global_seed.groupby(
    groups[1:]
)[final_metrics].mean()

load_mean = load_seed.groupby(
    groups[1:] + ["load"]
)[final_metrics].mean()

zone_mean = zone_seed.groupby(
    groups[1:] + ["zone"]
)[final_metrics].mean()

eligibility_mean = global_seed.groupby(
    groups[1:]
)[eligibility_metrics].mean()

weight_mean = load_seed.groupby(
    groups[1:] + ["load"]
)[weight_metrics].mean()

counts = global_seed.groupby(
    groups[1:]
)[count_metrics].sum()

context_mean = context_seed.groupby([
    "condition", "load"
])[context_columns].mean()

adaptation_mean = adaptation_seed.groupby([
    "condition", "calendar"
]).agg(
    DAR_E1=("DAR_E1", "mean"),
    DAR_E2=("DAR_E2", "mean"),
    gain_pp=("gain_pp", "mean"),
    rescued=("rescued", "sum"),
    lost=("lost", "sum")
)

# =========================================================
# 18. FINAL FIGURE 7 DATA
# =========================================================

hourly_mean = hourly_seed.groupby(
    groups[1:] + ["zone", "TimeBin"]
)[
    metrics + eligibility_metrics
].mean().reset_index()

hourly_mean["time_days"] = (
    hourly_mean["TimeBin"] + 0.5
) / 24

assert len(hourly_mean) == 9408

# =========================================================
# 19. DISPLAY FINAL RESULTS
# =========================================================

print("\n1. GLOBAL DAR (%)")
display(global_mean.round(4))

print("\n2. GLOBAL STATISTICS AND 95% CI")
display(
    global_stats[
        global_stats["condition"] == "PROGRESSIVE"
    ].round(4)
)

print("\n3. DAR BY TRAFFIC LOAD (%)")
display(
    load_mean.loc["PROGRESSIVE"].round(3)
)

print("\n4. USEFUL TELEMETRY PDR (%)")
display(network_stats.round(3))

print("\n5. SOURCE ELIGIBILITY (%)")
display(eligibility_mean.round(3))

print("\n6. RESCUED AND LOST OPPORTUNITIES")
display(counts)

print("\n7. DAR BY ZONE (%)")
display(
    zone_mean.loc["PROGRESSIVE"].round(3)
)

print("\n8. EFFECT OF CONTEXT ADAPTATION")
display(adaptation_mean.round(4))

print("\n9. CONTEXT ADAPTATION - 95% CI")
display(adaptation_stats.round(4))

print("\n10. SELECTED CONTEXT DISTRIBUTION (%)")
display(context_mean.round(3))

print("\n11. ADAPTIVE WEIGHTS")
display(
    weight_mean.loc["PROGRESSIVE"].round(4)
)

# =========================================================
# 20. SAVE ALL RESULTS
# =========================================================

exports = {
    "Global_per_seed": global_seed,
    "Load_per_seed": load_seed,
    "Zone_per_seed": zone_seed,
    "Hourly_per_seed": hourly_seed,
    "Context_per_seed": context_seed,
    "Network_per_seed": network_seed,
    "Adaptation_per_seed": adaptation_seed,

    "Global_statistics": global_stats,
    "Load_statistics": load_stats,
    "Zone_statistics": zone_stats,
    "Network_statistics": network_stats,
    "Adaptation_statistics": adaptation_stats,

    "Global_DAR": global_mean.reset_index(),
    "DAR_by_load": load_mean.reset_index(),
    "DAR_by_zone": zone_mean.reset_index(),

    "Source_eligibility": eligibility_mean.reset_index(),
    "Adaptive_weights": weight_mean.reset_index(),
    "Rescued_and_lost": counts.reset_index(),
    "Context_distribution": context_mean.reset_index(),
    "Context_adaptation": adaptation_mean.reset_index(),

    "Final_Figure7_hourly_data": hourly_mean
}

for name, table in exports.items():

    table.to_csv(
        output / f"{name}.csv",
        index=False
    )

metadata = {
    "duration_s": duration,
    "decision_period_s": time_step,
    "deadline_s": deadline,
    "seeds": list(seeds),
    "zones": list(zones),
    "network_simulations": 20,
    "evaluation_rows": 112840 * 10,
    "external_calendars": "EXACT_PILOT_REUSE",
    "context_priority": ["B3", "B2", "A1"],
    "external_data": "SYNTHETIC",
    "inference_latency": "CONFIGURED_NOT_MEASURED",
    "parameters": protocol
}

with open(
    output / "Final_Experimental_Protocol.json",
    "w"
) as f:

    json.dump(metadata, f, indent=2)

print("\n==========================================")
print("FINAL 7-DAY CPS CAMPAIGN COMPLETED")
print("==========================================")

print("Seeds: 10")
print("Network simulations: 20")
print("Evaluated rows: 1128400")
print("Single-source equivalence: VERIFIED")
print("Seed 1 consistency: VERIFIED")
print("Results saved in:", output)
