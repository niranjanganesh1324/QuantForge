"""Tests for price elasticity module, REST API endpoints, and CLI workflows."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from quantforge.analytics.elasticity import estimate_price_elasticity
from quantforge.api.app import app
from quantforge.cli import main as cli_main


def test_elasticity_synthetic_power_law_recovery() -> None:
    rng = np.random.default_rng(123)
    true_alpha = 8.0
    true_beta = -1.75
    prices = np.linspace(50.0, 150.0, 50)
    noise = rng.normal(0.0, 0.02, size=len(prices))
    quantities = np.exp(true_alpha + true_beta * np.log(prices) + noise)
    obs = [
        {"price": float(p), "quantity": float(q), "timestamp": f"2026-01-{i+1:02d}" if i < 31 else f"2026-02-{i-30:02d}"}
        for i, (p, q) in enumerate(zip(prices, quantities))
    ]
    res = estimate_price_elasticity(obs, price_shocks_pct=[-10.0, 10.0])
    assert res.status == "OK"
    assert res.is_causal is False
    assert res.sample_count == 50
    assert abs(res.elasticity - true_beta) < 0.05
    assert res.confidence_interval is not None
    assert res.confidence_interval[0] <= true_beta <= res.confidence_interval[1]
    assert res.r_squared is not None and res.r_squared > 0.99
    assert len(res.scenario_results) == 2


def test_elasticity_edge_and_adversarial_cases() -> None:
    # Constant demand -> beta = 0, R2 = 0 with warning
    const_q = [{"price": p, "quantity": 100.0} for p in [90.0, 95.0, 100.0, 105.0, 110.0]]
    res_cq = estimate_price_elasticity(const_q)
    assert res_cq.status == "OK"
    assert abs(res_cq.elasticity) < 1e-12
    assert res_cq.r_squared == 0.0
    assert any("constant demand" in w.lower() for w in res_cq.warnings)

    # Constant price -> UNIDENTIFIABLE_COLLINEAR
    const_p = [{"price": 100.0, "quantity": q} for q in [90.0, 100.0, 110.0, 120.0]]
    res_cp = estimate_price_elasticity(const_p)
    assert res_cp.status == "UNIDENTIFIABLE_COLLINEAR"
    assert res_cp.elasticity is None

    # Zero/negative price & quantity + NaN filtered -> insufficient data
    bad_obs = [
        {"price": 0.0, "quantity": 100.0},
        {"price": 100.0, "quantity": -5.0},
        {"price": math.nan, "quantity": 10.0},
        {"price": 95.0, "quantity": 120.0},
        {"price": 105.0, "quantity": 100.0},
    ]
    res_bad = estimate_price_elasticity(bad_obs)
    assert res_bad.status == "INSUFFICIENT_DATA"
    assert res_bad.filtered_count == 3
    assert res_bad.sample_count == 2
    assert res_bad.data_filters["non_positive_price"] == 1
    assert res_bad.data_filters["non_positive_quantity"] == 1
    assert res_bad.data_filters["non_finite"] == 1

    # Outlier detection & low explanatory power warning
    outlier_obs = [
        {"price": 90.0, "quantity": 120.0},
        {"price": 95.0, "quantity": 115.0},
        {"price": 100.0, "quantity": 110.0},
        {"price": 102.0, "quantity": 108.0},
        {"price": 104.0, "quantity": 106.0},
        {"price": 106.0, "quantity": 104.0},
        {"price": 108.0, "quantity": 102.0},
        {"price": 110.0, "quantity": 100.0},
        {"price": 112.0, "quantity": 98.0},
        {"price": 114.0, "quantity": 96.0},
        {"price": 116.0, "quantity": 94.0},
        {"price": 118.0, "quantity": 92.0},
        {"price": 120.0, "quantity": 90.0},
        {"price": 122.0, "quantity": 88.0},
        {"price": 105.0, "quantity": 900.0},  # huge outlier
    ]
    res_out = estimate_price_elasticity(outlier_obs)
    assert res_out.status == "OK"
    assert 14 in res_out.outlier_observation_indices


def test_rest_api_and_ui_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_conv = client.get("/conventions")
    assert r_conv.status_code == 200
    assert "ACT/ACT_ICMA" in r_conv.json()["day_counts"]

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "QuantForge" in r_ui.text

    data_dir = Path(__file__).resolve().parents[1] / "data"
    snap = json.loads((data_dir / "sample_market_snapshot.json").read_text(encoding="utf-8"))
    bonds = json.loads((data_dir / "sample_bonds.json").read_text(encoding="utf-8"))
    el_data = json.loads((data_dir / "sample_elasticity.json").read_text(encoding="utf-8"))

    r_price = client.post("/api/price", json={"bond": bonds[0], "snapshot": snap, "include_trace": True})
    assert r_price.status_code == 200
    assert r_price.json()["status"] == "OK"

    r_batch = client.post("/api/batch", json={"bonds": bonds, "snapshot": snap, "include_trace": False})
    assert r_batch.status_code == 200
    assert r_batch.json()["summary"]["succeeded"] == 7
    assert r_batch.json()["summary"]["failed"] == 1

    r_el = client.post("/api/elasticity", json=el_data)
    assert r_el.status_code == 200
    assert r_el.json()["status"] == "OK"


def test_cli_csv_and_evaluate(tmp_path: Path) -> None:
    out_dir = tmp_path / "eval_out"
    rc = cli_main(["evaluate", "--data-dir", "data", "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "pricing_results.json").exists()
    assert (out_dir / "pricing_summary.csv").exists()
    assert (out_dir / "elasticity_results.json").exists()

    csv_out = tmp_path / "csv_batch.json"
    rc2 = cli_main(
        [
            "price",
            "--bonds",
            "data/sample_bonds.csv",
            "--snapshot",
            "data/sample_market_snapshot.json",
            "--out-json",
            str(csv_out),
        ]
    )
    assert rc2 == 0
    parsed = json.loads(csv_out.read_text(encoding="utf-8"))
    assert parsed["summary"]["total"] == 3
    assert parsed["summary"]["succeeded"] == 3
