"""QuantForge CLI entrypoint: evaluate, price, elasticity, benchmark, and serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from quantforge import CONVENTION_REGISTRY_VERSION, ENGINE_VERSION
from quantforge.analytics.elasticity import estimate_price_elasticity
from quantforge.pipeline.batch import load_bonds_file, run_batch, write_batch_csv
from quantforge.pipeline.benchmark import run_benchmarks


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _cmd_evaluate(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot_data = json.loads((data_dir / "sample_market_snapshot.json").read_text(encoding="utf-8"))
    raw_bonds = load_bonds_file(data_dir / "sample_bonds.json")
    el_payload = json.loads((data_dir / "sample_elasticity.json").read_text(encoding="utf-8"))

    batch_res = run_batch(raw_bonds, snapshot_data, include_trace=True, workers=1)
    _write_json(out_dir / "pricing_results.json", batch_res.model_dump(mode="json"))
    write_batch_csv(batch_res, out_dir / "pricing_summary.csv")

    el_res = estimate_price_elasticity(
        el_payload["observations"],
        price_shocks_pct=el_payload.get("price_shocks_pct"),
        confidence_level=el_payload.get("confidence_level", 0.95),
    )
    _write_json(out_dir / "elasticity_results.json", el_res.model_dump(mode="json"))

    print(f"QuantForge Evaluation Complete (Engine {ENGINE_VERSION} | Conventions {CONVENTION_REGISTRY_VERSION})")
    print(f"Batch Pricing: total={batch_res.summary.total}, succeeded={batch_res.summary.succeeded}, failed={batch_res.summary.failed} (isolated)")
    for r in batch_res.results:
        if r.status == "OK":
            ytm_str = f"{r.ytm_result.ytm * 100:.4f}%" if r.ytm_result and r.ytm_result.ytm is not None else "N/A"
            print(
                f"  [OK]    {r.instrument_id:<26} clean={r.clean_price:<12} dirty={r.dirty_price:<12} "
                f"accrued={r.accrued_interest:<10} ytm={ytm_str}"
            )
        else:
            print(f"  [ERROR] {r.instrument_id:<26} code={r.error_code} msg={r.error_message}")

    print(
        f"Elasticity Fit: status={el_res.status}, n={el_res.sample_count}, "
        f"beta={el_res.elasticity:.4f}, R2={el_res.r_squared:.4f}"
    )

    if args.benchmark:
        bench = run_benchmarks(
            single_samples=args.single_samples,
            batch_size=args.batch_size,
            repetitions=args.reps,
        )
        _write_json(out_dir / "benchmark_results.json", bench)
        lat = bench["single_instrument_latency_ms"]
        tp = bench["batch_throughput"]
        print(
            f"Benchmarks: single p50={lat['p50']:.3f}ms p95={lat['p95']:.3f}ms | "
            f"serial={tp['serial_median_bonds_per_sec']:.1f} bonds/s | "
            f"parallel({tp['parallel_workers']}w)={tp['parallel_median_bonds_per_sec']:.1f} bonds/s"
        )

    print(f"Artifacts written to {out_dir.resolve()}")
    return 0


def _cmd_price(args: argparse.Namespace) -> int:
    raw_bonds = load_bonds_file(Path(args.bonds))
    snapshot = (
        json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
        if args.snapshot
        else None
    )
    res = run_batch(
        raw_bonds,
        snapshot,
        include_trace=not args.no_trace,
        workers=args.workers,
    )
    if args.out_json:
        _write_json(Path(args.out_json), res.model_dump(mode="json"))
    if args.out_csv:
        write_batch_csv(res, Path(args.out_csv))
    if not args.out_json and not args.out_csv:
        print(json.dumps(res.model_dump(mode="json"), indent=2))
    return 0


def _cmd_elasticity(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    observations = payload["observations"] if isinstance(payload, dict) else payload
    shocks = (
        [float(x) for x in args.shocks.split(",")]
        if args.shocks
        else (payload.get("price_shocks_pct") if isinstance(payload, dict) else None)
    )
    res = estimate_price_elasticity(observations, price_shocks_pct=shocks)
    if args.out:
        _write_json(Path(args.out), res.model_dump(mode="json"))
    else:
        print(json.dumps(res.model_dump(mode="json"), indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    bench = run_benchmarks(
        single_samples=args.single_samples,
        batch_size=args.batch_size,
        repetitions=args.reps,
    )
    if args.out:
        _write_json(Path(args.out), bench)
    else:
        print(json.dumps(bench, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("quantforge.api.app:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantforge",
        description="QuantForge High-Precision Bond Pricing Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run full sample evaluation workload")
    p_eval.add_argument("--data-dir", default="data", help="Sample fixtures directory")
    p_eval.add_argument("--out-dir", default="outputs", help="Output artifacts directory")
    p_eval.add_argument("--benchmark", action="store_true", help="Also run performance benchmarks")
    p_eval.add_argument("--single-samples", type=int, default=200)
    p_eval.add_argument("--batch-size", type=int, default=1000)
    p_eval.add_argument("--reps", type=int, default=5)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_price = sub.add_parser("price", help="Price single or batch bonds from JSON/CSV")
    p_price.add_argument("--bonds", required=True, help="Path to bonds JSON or CSV")
    p_price.add_argument("--snapshot", default=None, help="Path to market snapshot JSON")
    p_price.add_argument("--out-json", default=None)
    p_price.add_argument("--out-csv", default=None)
    p_price.add_argument("--workers", type=int, default=1)
    p_price.add_argument("--no-trace", action="store_true")
    p_price.set_defaults(func=_cmd_price)

    p_el = sub.add_parser("elasticity", help="Estimate price elasticity from observations JSON")
    p_el.add_argument("--input", required=True)
    p_el.add_argument("--shocks", default=None, help="Comma-separated price shocks in pct")
    p_el.add_argument("--out", default=None)
    p_el.set_defaults(func=_cmd_elasticity)

    p_bench = sub.add_parser("benchmark", help="Run warm-up + measured performance benchmarks")
    p_bench.add_argument("--single-samples", type=int, default=200)
    p_bench.add_argument("--batch-size", type=int, default=1000)
    p_bench.add_argument("--reps", type=int, default=5)
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=_cmd_benchmark)

    p_srv = sub.add_parser("serve", help="Start optional REST API and web UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
