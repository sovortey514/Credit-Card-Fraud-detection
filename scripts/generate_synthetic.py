"""Generate a provisional, development-only CSCCFD S0 prototype."""
import argparse
from pathlib import Path

from src.fraud_detection.synthetic_generator import SyntheticConfig, write_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory; must not already exist")
    parser.add_argument("--transactions", type=int, default=10_000)
    parser.add_argument("--cardholders", type=int, default=50)
    parser.add_argument("--merchants", type=int, default=50)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraud-probability", type=float, default=0.02)
    parser.add_argument("--scenario", choices=["behavioral", "S0", "S1", "S2", "S3", "S4"], default="behavioral")
    parser.add_argument("--drift-severity", type=float, default=0.5)
    parser.add_argument("--diagnostic-baseline-probability", type=float, default=0.02)
    args = parser.parse_args()
    write_dataset(SyntheticConfig(transactions=args.transactions, cardholders=args.cardholders,
        merchants=args.merchants, days=args.days, seed=args.seed, fraud_probability=args.fraud_probability,
        scenario=args.scenario, drift_severity=args.drift_severity,
        diagnostic_baseline_probability=args.diagnostic_baseline_probability), args.output)


if __name__ == "__main__":
    main()
