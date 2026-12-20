import contextlib
import io
import json
import pathlib
import shutil
import subprocess
import unittest

import kv_offload as kv

HERE = pathlib.Path(__file__).resolve().parent


class Arithmetic(unittest.TestCase):
    def setUp(self):
        self.r = kv.compute()

    def test_bytes_per_token(self):
        self.assertEqual(self.r["kv_bytes_per_token"], 131072)

    def test_capacities(self):
        self.assertEqual(self.r["gpu_pool_tokens"], 305176)
        self.assertEqual(self.r["cpu_tier_tokens"], 1525879)

    def test_prefix_size_and_times(self):
        self.assertAlmostEqual(self.r["prefix_kv_gb"], 4.294967296)
        self.assertAlmostEqual(self.r["load_ms"], 171.79869184)
        self.assertAlmostEqual(self.r["recompute_ms"], 655.36)

    def test_break_even_bandwidth(self):
        self.assertAlmostEqual(self.r["break_even_bandwidth_gb_s"], 6.5536)
        at = kv.compute(pcie_gb_s=6.5536)
        self.assertAlmostEqual(at["load_ms"], at["recompute_ms"])

    def test_break_even_reuse(self):
        p = self.r["break_even_reuse_probability"]
        self.assertAlmostEqual(p, 0.1 * 171.79869184 / (655.36 - 171.79869184))
        self.assertEqual(kv.compute(reuse_probability=p * 0.99)["verdict"], "skip")
        self.assertNotEqual(kv.compute(reuse_probability=p * 1.01)["verdict"], "skip")

    def test_store_traffic(self):
        self.assertAlmostEqual(self.r["store_traffic_gb_s"], 10.73741824)
        self.assertAlmostEqual(self.r["store_traffic_pct_pcie"], 42.94967296)


class Verdicts(unittest.TestCase):
    def test_default_is_store_threshold(self):
        self.assertEqual(kv.compute()["verdict"], "store_threshold")

    def test_low_traffic_offloads(self):
        self.assertEqual(kv.compute(requests_per_sec=1)["verdict"], "offload")

    def test_slow_link_skips(self):
        r = kv.compute(pcie_gb_s=5)
        self.assertEqual(r["verdict"], "skip")
        self.assertIsNone(r["break_even_reuse_probability"])

    def test_prefix_too_big_for_cpu_tier_skips(self):
        self.assertEqual(kv.compute(cpu_tier_gb=4)["verdict"], "skip")

    def test_invalid_inputs_rejected(self):
        for bad in ({"pcie_gb_s": 0}, {"reuse_probability": 1.5},
                    {"requests_per_sec": -1}, {"prefill_ms_per_token": float("nan")}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                kv.compute(**bad)


class Interfaces(unittest.TestCase):
    def test_cli_json(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            kv.main(["--json", "--pcie-gb-s", "50"])
        data = json.loads(out.getvalue())
        self.assertEqual(data["inputs"]["pcie_gb_s"], 50)
        self.assertAlmostEqual(data["load_ms"], 85.89934592)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_web_math_matches_python(self):
        html = (HERE / "index.html").read_text(encoding="utf-8")
        core = html.split("// BEGIN CORE", 1)[1].split("// END CORE", 1)[0]
        core = "//" + core  # keep the marker line a comment
        cases = [{}, {"requests_per_sec": 1}, {"pcie_gb_s": 5}, {"cpu_tier_gb": 4},
                 {"reuse_probability": 0.01}, {"prefill_ms_per_token": 0}, {"store_overlap": 1}]
        script = core + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(compute)));"
        done = subprocess.run(["node"], input=script, capture_output=True, text=True, check=True)
        for case, js in zip(cases, json.loads(done.stdout), strict=True):
            py = kv.compute(**case)
            self.assertEqual(py.keys(), js.keys())
            for key, value in py.items():
                with self.subTest(case=case, key=key):
                    if isinstance(value, float) and key != "inputs":
                        self.assertAlmostEqual(value, js[key], places=6)
                    elif key == "reasons":
                        self.assertEqual(len(value), len(js[key]))
                    else:
                        self.assertEqual(value, js[key])


if __name__ == "__main__":
    unittest.main()
