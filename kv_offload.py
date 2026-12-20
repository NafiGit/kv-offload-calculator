#!/usr/bin/env python3
"""Decide whether CPU offloading of a vLLM KV cache is likely to pay off.

Units are DECIMAL everywhere: 1 GB = 1000^3 bytes, GB/s = 10^9 bytes per second.
The model is analytical. It does not run or inspect vLLM.
"""
import argparse
import json
import math
import sys

GB = 1000 ** 3

# Heuristic used by the verdict: if storing unique prompts alone would use at
# least this share of PCIe bandwidth, recommend filtering what gets stored.
STORE_TRAFFIC_LIMIT_PCT = 30.0

DEFAULTS = {
    "layers": 32,
    "kv_heads": 8,
    "head_dim": 128,
    "dtype_bytes": 2,
    "prefix_tokens": 32768,
    "gpu_pool_gb": 40.0,
    "cpu_tier_gb": 200.0,
    "pcie_gb_s": 25.0,
    "prefill_ms_per_token": 0.02,
    "reuse_probability": 0.5,
    "store_overlap": 0.9,
    "requests_per_sec": 10.0,
    "unique_prompt_tokens": 8192,
}

POSITIVE = ("layers", "kv_heads", "head_dim", "dtype_bytes", "prefix_tokens", "pcie_gb_s")
FRACTIONS = ("reuse_probability", "store_overlap")


def validate(p):
    for name, value in p.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if name in POSITIVE and value <= 0:
            raise ValueError(f"{name} must be greater than 0")
        if value < 0:
            raise ValueError(f"{name} must not be negative")
        if name in FRACTIONS and value > 1:
            raise ValueError(f"{name} must be between 0 and 1")


def compute(**overrides):
    """Return inputs, derived numbers, verdict and reasons as a dict."""
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown parameters: {', '.join(sorted(unknown))}")
    p = {**DEFAULTS, **overrides}
    validate(p)

    bpt = 2 * p["layers"] * p["kv_heads"] * p["head_dim"] * p["dtype_bytes"]
    # Capacities are rounded to the nearest token.
    gpu_tokens = math.floor(p["gpu_pool_gb"] * GB / bpt + 0.5)
    cpu_tokens = math.floor(p["cpu_tier_gb"] * GB / bpt + 0.5)

    prefix_bytes = p["prefix_tokens"] * bpt
    prefix_gb = prefix_bytes / GB
    load_ms = prefix_gb / p["pcie_gb_s"] * 1000
    store_ms = load_ms  # same bytes over the same link
    recompute_ms = p["prefix_tokens"] * p["prefill_ms_per_token"]
    saved_ms = recompute_ms - load_ms
    store_cost_ms = (1 - p["store_overlap"]) * store_ms

    be_bandwidth = prefix_gb / (recompute_ms / 1000) if recompute_ms > 0 else None
    # None means no reuse probability can ever pay off.
    be_reuse = store_cost_ms / saved_ms if saved_ms > 0 else None
    net_ms = p["reuse_probability"] * saved_ms - store_cost_ms

    traffic = p["requests_per_sec"] * p["unique_prompt_tokens"] * bpt / GB
    traffic_pct = traffic / p["pcie_gb_s"] * 100

    reasons = []
    verdict = None
    if prefix_bytes > p["cpu_tier_gb"] * GB:
        verdict = "skip"
        reasons.append(f"The prefix ({prefix_gb:.3f} GB) does not fit in the CPU tier "
                       f"({p['cpu_tier_gb']:g} GB).")
    if saved_ms <= 0:
        verdict = "skip"
        reasons.append(f"Loading ({load_ms:.1f} ms) is not faster than recomputing "
                       f"({recompute_ms:.1f} ms).")
    elif net_ms <= 0:
        verdict = "skip"
        reasons.append(f"Reuse probability {p['reuse_probability']:g} does not exceed the "
                       f"break-even {be_reuse:.4f}: the store cost is not repaid.")

    if verdict is None:
        reasons.append(f"Loading ({load_ms:.1f} ms) beats recomputing ({recompute_ms:.1f} ms); "
                       f"expected net saving is {net_ms:.1f} ms per prefix.")
        if traffic_pct >= STORE_TRAFFIC_LIMIT_PCT:
            verdict = "store_threshold"
            reasons.append(f"Storing unique prompts needs {traffic:.3f} GB/s, {traffic_pct:.1f}% "
                           f"of PCIe (limit {STORE_TRAFFIC_LIMIT_PCT:g}%). Offload, but only "
                           "store prefixes that are likely to be reused.")
        else:
            verdict = "offload"
            reasons.append(f"Unique-prompt store traffic is {traffic_pct:.1f}% of PCIe, under "
                           f"the {STORE_TRAFFIC_LIMIT_PCT:g}% limit.")

    return {
        "inputs": p,
        "kv_bytes_per_token": bpt,
        "gpu_pool_tokens": gpu_tokens,
        "cpu_tier_tokens": cpu_tokens,
        "prefix_kv_gb": prefix_gb,
        "load_ms": load_ms,
        "store_ms": store_ms,
        "recompute_ms": recompute_ms,
        "break_even_bandwidth_gb_s": be_bandwidth,
        "break_even_reuse_probability": be_reuse,
        "expected_net_saving_ms": net_ms,
        "store_traffic_gb_s": traffic,
        "store_traffic_pct_pcie": traffic_pct,
        "verdict": verdict,
        "reasons": reasons,
    }


VERDICT_LABELS = {
    "offload": "OFFLOAD",
    "store_threshold": "USE STORE_THRESHOLD",
    "skip": "SKIP",
}


def report(r):
    bw = r["break_even_bandwidth_gb_s"]
    reuse = r["break_even_reuse_probability"]
    if reuse is None:
        reuse_text = "never pays"
    elif reuse > 1:
        reuse_text = f"{reuse:.4f} (above 1: never pays)"
    else:
        reuse_text = f"{reuse:.4f}"
    rows = [
        ("KV bytes per token", f"{r['kv_bytes_per_token']:,}"),
        ("Tokens in GPU pool", f"{r['gpu_pool_tokens']:,}"),
        ("Tokens in CPU tier", f"{r['cpu_tier_tokens']:,}"),
        ("Prefix KV size", f"{r['prefix_kv_gb']:.3f} GB"),
        ("Load from CPU", f"{r['load_ms']:.1f} ms"),
        ("Recompute (prefill)", f"{r['recompute_ms']:.2f} ms"),
        ("Break-even bandwidth", "none (recompute is free)" if bw is None else f"{bw:.4f} GB/s"),
        ("Break-even reuse prob.", reuse_text),
        ("Expected net saving", f"{r['expected_net_saving_ms']:.1f} ms"),
        ("Unique store traffic", f"{r['store_traffic_gb_s']:.3f} GB/s "
                                 f"({r['store_traffic_pct_pcie']:.1f}% of PCIe)"),
    ]
    lines = ["KV offload report (decimal units: 1 GB = 1000^3 bytes)", ""]
    lines += [f"  {name:<24}{value}" for name, value in rows]
    lines += ["", f"Verdict: {VERDICT_LABELS[r['verdict']]}"]
    lines += [f"  - {reason}" for reason in r["reasons"]]
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(
        description="Does vLLM KV cache CPU offloading pay off? "
                    "Decimal units: 1 GB = 1000^3 bytes. Defaults are demo values.")
    for name, default in DEFAULTS.items():
        ap.add_argument("--" + name.replace("_", "-"), type=type(default), default=default,
                        help=f"default: {default:g}")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a report")
    return ap


def main(argv=None):
    ap = build_parser()
    args = vars(ap.parse_args(argv))
    as_json = args.pop("json")
    try:
        result = compute(**args)
    except (ValueError, OverflowError) as err:
        ap.error(str(err))
    print(json.dumps(result, indent=2) if as_json else report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
