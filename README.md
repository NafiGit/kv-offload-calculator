# kv-offload-calculator

## The problem

When a vLLM server runs out of GPU memory for KV cache, it evicts blocks. If a later request needs the same prefix, it pays for prefill again. Offloading the KV cache to CPU memory avoids that, but it is not free:

- Loading a prefix back over PCIe takes time, and on a slow link or with a fast prefill it can lose to recomputing.
- Storing a prefix costs time too, and that cost is wasted if the prefix is never reused.
- Prompts that are never reused still create store traffic on the same link.

This tool puts numbers on those three costs before you spend time configuring and benchmarking.

## What it computes

| Quantity | Formula | Demo default result |
|---|---|---|
| KV bytes per token | `2 * layers * kv_heads * head_dim * dtype_bytes` | 131072 |
| Tokens in GPU pool / CPU tier | capacity / bytes per token | 305176 / 1525879 |
| Prefix KV size | `prefix_tokens * bytes per token` | 4.295 GB |
| Load time (also store time) | `prefix GB / pcie_gb_s` | 171.8 ms |
| Recompute time | `prefix_tokens * prefill_ms_per_token` | 655.36 ms |
| Break-even bandwidth | `prefix GB / recompute seconds` | 6.5536 GB/s |
| Break-even reuse probability | `(1 - store_overlap) * store_ms / (recompute_ms - load_ms)` | 0.0355 |
| Expected net saving per prefix | `reuse * (recompute_ms - load_ms) - (1 - store_overlap) * store_ms` | 224.6 ms |
| Unique-prompt store traffic | `requests_per_sec * unique_prompt_tokens * bytes per token` | 10.737 GB/s (42.9% of PCIe) |

`store_overlap` is the fraction of store time hidden behind other work. `reuse_probability` is the chance a stored prefix is needed again while it is still in the CPU tier.

### Verdict

- **skip**: the prefix does not fit in the CPU tier, or loading is not faster than recomputing, or reuse probability is at or below break-even.
- **use store_threshold**: offload pays for reused prefixes, but unique-prompt store traffic is at least 30% of PCIe bandwidth. Filter what gets stored.
- **offload**: it pays and store traffic is under that limit.

The 30% limit is a rule of thumb chosen for this tool, not a vLLM or hardware constant. Change `STORE_TRAFFIC_LIMIT_PCT` in `kv_offload.py` and in `index.html` if you want another. "store_threshold" here means the policy of storing only prefixes likely to be reused. Check your vLLM version and offload connector for whether and how it exposes such a setting; this tool does not verify that.

## Command line

Python 3.10 or newer, standard library only.

```sh
python3 kv_offload.py
python3 kv_offload.py --prefix-tokens 8000 --pcie-gb-s 12 --reuse-probability 0.2
python3 kv_offload.py --json
python3 kv_offload.py --help
```

As a library:

```python
from kv_offload import compute
result = compute(prefix_tokens=16000, requests_per_sec=4)
print(result["verdict"], result["reasons"])
```

In JSON output, `break_even_reuse_probability` is `null` when loading is not faster than recomputing. A value above 1 also means offload never pays. `break_even_bandwidth_gb_s` is `null` when `prefill_ms_per_token` is 0.

## Web page

Open `index.html` in a browser, including straight from disk (`file://`). It is one file with no external requests and uses the same formulas.

## Getting your own inputs

The defaults are demo values, not measurements of any model or server.

- `layers`, `kv_heads`, `head_dim`: from the model's `config.json`. Use the KV head count, which is smaller than the attention head count with grouped-query attention.
- `dtype_bytes`: size of one cached element (2 for fp16/bf16).
- `prefill_ms_per_token`: time an uncached prefill on your server and divide by prompt tokens.
- `pcie_gb_s`: measure host-to-device throughput. Do not use the link's advertised peak.
- `reuse_probability`, `unique_prompt_tokens`: from your request logs.

## Units

Decimal everywhere: **1 GB = 1000^3 bytes**, and GB/s means 10^9 bytes per second. If your tool reports GiB, multiply by 1.073741824 to get GB.

Token capacities are rounded to the nearest token. 40 GB holds 305175.78 tokens, shown as 305176. vLLM allocates whole blocks, so real usable capacity is lower.

## Limits

- This is arithmetic on your inputs. It does not run vLLM, and its verdicts have not been validated against a benchmark.
- Prefill cost is treated as linear in tokens. Real cost depends on batch size, chunking and load.
- The PCIe link is assumed uncontended for load time. Store traffic is reported but does not slow loads in the model, so a high percentage makes the load estimate optimistic.
- Latency only. It does not price GPU throughput freed by skipping prefill, queueing, or tail latency.
- GPU pool size is used only to report capacity. If your reusable prefixes already stay in GPU memory, offload adds little, and the tool cannot tell that from these inputs.
- One GPU and one link. With tensor or data parallelism, work out per-GPU KV size and bandwidth yourself.
- Assumes keys and values of the same shape in every layer. Sliding-window, hybrid and latent-attention models need a different bytes-per-token figure.
- Block granularity, eviction policy and connector overhead are ignored.

## Tests

```sh
python3 -m unittest -v
```

One test runs the web page's math under Node and compares it with Python. It is skipped if Node is not installed.

## Screenshots

Demo defaults (10 requests/sec, 50% reuse): the verdict is to use a store threshold, because unique prompts would take 42.9% of PCIe.

![Calculator with demo defaults showing a use store_threshold verdict](screenshots/default-store-threshold.png)

High reuse, low unique traffic (1 request/sec, 90% reuse): the verdict flips to offload.

![Calculator with high reuse showing an offload verdict](screenshots/high-reuse-offload.png)

Starting values in both screenshots are demo defaults, not measurements.
