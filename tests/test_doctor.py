import json
from pathlib import Path
import tempfile
import unittest

import comfyui_doctor as cd


class TestComfyUIDoctor(unittest.TestCase):
    def test_ui_workflow_detects_broken_links_fps_wan_frames_and_12g(self) -> None:
        wf = {
            "nodes": [
                {
                    "id": 1,
                    "type": "UNETLoader",
                    "inputs": [],
                    "outputs": [{"name": "MODEL", "links": [10]}],
                    "widgets_values": ["wan2.2.safetensors", "fp32"],
                },
                {
                    "id": 2,
                    "type": "WanAnimateToVideo",
                    "inputs": [{"name": "model", "link": 10}],
                    "outputs": [{"name": "latent", "links": [99]}],  # missing link 99
                    "widgets_values": [1280, 1280, 78, 2, 5, 0],  # high res, 78 not 4k+1, batch_size=2
                },
                {
                    "id": 3,
                    "type": "VHS_LoadVideo",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": {"video": "demo.mp4", "force_rate": 25},
                },
                {
                    "id": 4,
                    "type": "VHS_VideoCombine",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": {"frame_rate": 8},
                },
                {
                    "id": 5,
                    "type": "VAELoader",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [""],
                },
            ],
            "links": [
                [10, 1, 0, 2, 0, "MODEL"],
                [11, 999, 0, 2, 1, "CLIP"],  # missing source node 999
            ],
        }
        fmt, count, findings = cd.diagnose_workflow(wf)
        self.assertEqual(fmt, "ui")
        self.assertEqual(count, 5)
        codes = {f.code for f in findings}
        self.assertIn("BROKEN_LINK_SOURCE", codes)
        self.assertIn("MISSING_OUTPUT_LINK", codes)
        self.assertIn("EMPTY_MODEL_INPUT", codes)
        self.assertIn("WAN_FRAME_NOT_4K_PLUS_1", codes)
        self.assertIn("VRAM_12G_HIGH_RESOLUTION", codes)
        self.assertIn("VRAM_12G_BATCH_SIZE", codes)
        self.assertIn("VRAM_12G_FP32_WEIGHTS", codes)
        self.assertIn("FPS_MISMATCH", codes)

        patched, edits = cd.apply_fix_12g(wf)
        self.assertGreaterEqual(len(edits), 4)
        self.assertEqual(patched["nodes"][0]["widgets_values"][1], "fp8_e4m3fn")
        self.assertEqual(patched["nodes"][1]["widgets_values"][2], 77)
        self.assertEqual(patched["nodes"][1]["widgets_values"][3], 1)
        self.assertEqual(patched["nodes"][3]["widgets_values"]["frame_rate"], 25)

    def test_api_format_diagnostics_and_fix_12g(self) -> None:
        api = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan.safetensors", "weight_dtype": "fp32"}},
            "2": {"class_type": "WanImageToVideo", "inputs": {"width": 1024, "height": 1024, "length": 82, "batch_size": 3}},
            "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "latent": ["2", 0], "steps": 50}},
            "4": {"class_type": "VHS_LoadVideo", "inputs": {"force_rate": 24}},
            "5": {"class_type": "VHS_VideoCombine", "inputs": {"frame_rate": 16}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["999", 0]}},
        }
        fmt, count, findings = cd.diagnose_workflow(api)
        self.assertEqual(fmt, "api")
        self.assertEqual(count, 6)
        codes = {f.code for f in findings}
        self.assertIn("BROKEN_API_LINK", codes)
        self.assertIn("VRAM_12G_FP32_WEIGHTS", codes)
        self.assertIn("VRAM_12G_HIGH_RESOLUTION", codes)
        self.assertIn("WAN_FRAME_NOT_4K_PLUS_1", codes)
        self.assertIn("VRAM_12G_BATCH_SIZE", codes)
        self.assertIn("HIGH_SAMPLER_STEPS", codes)
        self.assertIn("FPS_MISMATCH", codes)

        patched, edits = cd.apply_fix_12g(api)
        self.assertEqual(patched["1"]["inputs"]["weight_dtype"], "fp8_e4m3fn")
        self.assertEqual(patched["2"]["inputs"]["length"], 81)
        self.assertEqual(patched["2"]["inputs"]["batch_size"], 1)
        self.assertEqual(patched["5"]["inputs"]["frame_rate"], 24)
        self.assertGreaterEqual(len(edits), 4)

    def test_cli_html_and_fix_flags(self) -> None:
        api = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 2}}
        }
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            wf_p = t / "wf.json"
            html_p = t / "report.html"
            fix_p = t / "fixed.json"
            wf_p.write_text(json.dumps(api), encoding="utf-8")

            rc = cd.main([str(wf_p), "--html", str(html_p), "--fix-12g", str(fix_p)])
            self.assertEqual(rc, 0)
            self.assertTrue(html_p.exists())
            self.assertIn("VRAM_12G_BATCH_SIZE", html_p.read_text(encoding="utf-8"))
            fixed = json.loads(fix_p.read_text(encoding="utf-8"))
            self.assertEqual(fixed["1"]["inputs"]["batch_size"], 1)


if __name__ == "__main__":
    unittest.main()
