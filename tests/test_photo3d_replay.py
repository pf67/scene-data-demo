"""The reproduction helper must bind the original inputs and never send holdouts to masks."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from tools.replay_photo3d_case import commands, cpu_environment, inputs


class OfflineCaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        self.data = dict(reference="ref.jpg", fit=["extra.jpg"], holdout=["test.jpg"],
                         mask_binding={"input.png": "main.json", "view-01.png": "side.json",
                                       "boxes": "boxes.json"})
        scripts = self.base / "photo-to-realistic-3d/scripts"
        scripts.mkdir(parents=True)
        for name in ("photo3d", "calibrated", "roof_groups", "cpu_run"):
            (scripts / (name + ".py")).write_text("", encoding="utf8")
        (self.base / "photos").mkdir()
        for name in ("ref.jpg", "extra.jpg", "test.jpg"):
            (self.base / "photos" / name).write_bytes(name.encode())
        for name in self.data["mask_binding"].values():
            (self.base / name).write_bytes(b"{}")
        (self.base / "capture-list.json").write_text(json.dumps(self.data), encoding="utf8")

    def test_commands_preserve_roles_and_go_through_cpu_monitor(self):
        plan = dict(commands(self.base, self.base.parent / "work", self.data))
        self.assertEqual(list(plan), ["calibration", "combine", "grouping", "doctor", "build", "check"])
        self.assertIn("test.jpg", plan["calibration"])
        for key, command in plan.items():
            if key != "calibration":
                self.assertNotIn("test.jpg", command)
        self.assertIn("shot-01", plan["combine"])
        self.assertEqual(Path(plan["build"][3]).name, "cpu_run.py")
        self.assertNotIn("--device", plan["build"])
        self.assertEqual(cpu_environment()["CUDA_VISIBLE_DEVICES"], "-1")
        self.assertEqual(cpu_environment()["PHOTO3D_CPU_ONLY"], "1")

    def test_reject_duplicate_view_or_test_mask(self):
        data = self.data.copy()
        data["holdout"] = ["extra.jpg"]
        with self.assertRaises(ValueError):
            commands(self.base, self.base.parent / "work", data)
        self.data["mask_binding"]["view-02.png"] = "side.json"
        with self.assertRaises(ValueError):
            commands(self.base, self.base.parent / "work", self.data)

    def test_extra_measurements_cannot_replace_camera_roles(self):
        scripts=self.base/"photo-to-realistic-3d/scripts"
        (scripts/"capture_revisits.py").touch()
        more=self.base/"sweep"
        more.mkdir()
        for n in ("one.jpg","two.jpg","three.jpg"):
            (more/n).touch()
        manifest=more/"plan.json"
        manifest.write_text(json.dumps(dict(sets=[["one.jpg","two.jpg","three.jpg"]])))
        data=dict(self.data,revisits="sweep/plan.json",revisit_side=2560)
        cases=dict(commands(self.base,self.base.parent/"work",data))
        self.assertIn("2560",cases["revisits"])
        self.assertNotIn("one.jpg",cases["calibration"])
        self.assertEqual(cases["revisits"][-1],cases["build"][cases["build"].index("--survey")+1])
        self.assertTrue(cases["revisits"][-1].endswith("enriched.json"))
        for name in ("one.jpg","ref.jpg","test.jpg","extra.jpg","../other.jpg"):
            manifest.write_text(json.dumps(dict(sets=[["one.jpg","two.jpg",name]])))
            with self.assertRaises(ValueError):
                commands(self.base,self.base.parent/"work",data)

    def test_changed_raw_photo_is_not_a_reproduction(self):
        manifest = {path.relative_to(self.base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in self.base.rglob("*") if path.is_file()}
        file = self.base / "file-digests.json"
        file.write_text(json.dumps(manifest), encoding="utf8")
        self.assertEqual(inputs(self.base, file), self.data)
        (self.base / "photos/extra.jpg").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Changed case input"):
            inputs(self.base, file)


if __name__ == "__main__":
    unittest.main()
