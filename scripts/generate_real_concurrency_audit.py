"""Generate a concurrency audit chart from saved k6 load-test reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "load-tests"
OUTPUT_DIR = ROOT / "reports" / "figures"
OUTPUT = OUTPUT_DIR / "concurrency_audit_real.png"
OUTPUT_DATA = OUTPUT_DIR / "concurrency_audit_real.csv"


def main() -> None:
    rows = []
    for path in sorted(REPORT_DIR.glob("k6_xgboost_*vu.json"), key=lambda item: int(item.stem.split("_")[-1].removesuffix("vu"))):
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        duration = metrics["http_req_duration"]["values"]
        rows.append(
            {
                "vus": int(metrics["vus_max"]["values"]["value"]),
                "p50_ms": float(duration["med"]),
                "p95_ms": float(duration["p(95)"]),
                "p99_ms": float(duration["p(99)"]),
                "rps": float(metrics["http_reqs"]["values"]["rate"]),
                "requests": int(metrics["http_reqs"]["values"]["count"]),
                "source": path.name,
            }
        )

    if not rows:
        raise RuntimeError(f"No k6 reports found in {REPORT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_DATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    vus = [row["vus"] for row in rows]
    p50 = [row["p50_ms"] for row in rows]
    p95 = [row["p95_ms"] for row in rows]
    p99 = [row["p99_ms"] for row in rows]
    slo_ms = 100.0

    fig, ax = plt.subplots(figsize=(11.5, 6.7), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(vus, p50, marker="o", markersize=6, linewidth=2.8, color="#164A8A", label="P50 latency (median)")
    ax.plot(vus, p95, marker="o", markersize=6, linewidth=2.8, color="#E06C00", label="P95 latency")
    ax.plot(vus, p99, marker="o", markersize=6, linewidth=2.8, color="#7A2CBF", label="P99 latency")
    ax.axhline(slo_ms, color="#C00000", linestyle="--", linewidth=1.8, label="100 ms SLO target")

    for x, value in zip(vus, p95):
        ax.annotate(f"{value:,.0f} ms", (x, value), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color="#9A3412")

    ax.set_title("Concurrency Audit: FastAPI Fraud-Triage Load Test", fontsize=20, fontweight="bold", color="#071E3D", pad=18)
    ax.set_xlabel("Concurrent virtual users (VUs)", fontsize=11, color="#071E3D", labelpad=8)
    ax.set_ylabel("Round-trip latency (ms)", fontsize=11, color="#071E3D")
    ax.set_xticks(vus)
    ax.set_ylim(0, max(p99) * 1.12)
    ax.grid(color="#D9E2EC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#829AB1")
    ax.spines["bottom"].set_color("#829AB1")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    max_row = max(rows, key=lambda row: row["vus"])
    ax.text(
        0.98,
        0.94,
        f"SLO status: NOT MET\nP95 at {max_row['vus']} VUs = {max_row['p95_ms']:,.0f} ms\nMeasured throughput ≈ {max_row['rps']:.2f} req/s",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#8A1C1C",
        bbox={"boxstyle": "round,pad=0.5", "fc": "#FFF1F0", "ec": "#B42318", "lw": 1.2},
    )
    fig.text(
        0.5,
        0.02,
        "Source: reports/load-tests/k6_xgboost_{10,50,100}vu.json | metric: http_req_duration | values reported in milliseconds",
        ha="center",
        fontsize=8.5,
        color="#52606D",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
