"""In-app updater: version order, release check, download + unpack, code swap, rollback."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.v3.app import update as U


def make_release(folder: Path, version: str, extra: str = "") -> None:
    (folder / "src" / "v3" / "app").mkdir(parents=True)
    (folder / "src" / "v3" / "app" / "version.py").write_text(f'APP_VERSION = "{version}"\n')
    (folder / "start.bat").write_text(f"rem {version}\r\n")
    (folder / "README.md").write_text(f"readme {version} {extra}")


def zip_tree(tree: Path, out: Path, prefix: str) -> None:
    with zipfile.ZipFile(out, "w") as z:
        for f in tree.rglob("*"):
            if f.is_file():
                z.write(f, f"{prefix}/{f.relative_to(tree).as_posix()}")


class VersionTest(unittest.TestCase):
    def test_order(self):
        order = ["3.0.0-alpha", "3.0.0-beta.1", "3.0.0-beta.2", "3.0.0-beta.10", "3.0.0-rc.1", "3.0.0", "3.0.1",
                 "3.1.0", "10.0.0"]
        keys = [U.version_key(v) for v in order]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(U.version_key("v3.0.0-beta.1"), U.version_key("3.0.0-beta.1"))
        self.assertIsNone(U.version_key("latest"))
        self.assertIsNone(U.version_key("3.0"))
        self.assertIsNotNone(U.version_key(U.APP_VERSION))


class CheckStageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rel = self.tmp / "rel"
        make_release(rel, "3.0.0-beta.2")
        self.zip = self.tmp / "osu-gen-3.0.0-beta.2.zip"
        zip_tree(rel, self.zip, "osu-gen")
        self.sha = hashlib.sha256(self.zip.read_bytes()).hexdigest()

    def api(self, releases) -> str:
        f = self.tmp / "releases.json"
        f.write_text(json.dumps(releases))
        return f.as_uri()

    def release(self, tag, draft=False, digest=None):
        return {"tag_name": tag, "draft": draft, "body": "Fixes", "html_url": f"https://x/{tag}",
                "zipball_url": "https://x/zipball",
                "assets": [{"name": f"osu-gen-{tag[1:]}.zip", "browser_download_url": self.zip.as_uri(),
                            "size": self.zip.stat().st_size, "digest": digest or f"sha256:{self.sha}"}]}

    def test_check_picks_newest_and_skips_drafts(self):
        api = self.api([self.release("v3.0.0-beta.1"), self.release("v3.0.0-beta.2"),
                        self.release("v3.0.0", draft=True), {"tag_name": "nightly", "assets": []}])
        info = U.check("3.0.0-beta.1", api)
        self.assertEqual(info["version"], "3.0.0-beta.2")
        self.assertEqual(info["sha256"], self.sha)
        self.assertIsNone(U.check("3.0.0-beta.2", api))
        self.assertIsNone(U.check("3.0.1", api))

    def test_stage_and_reject_corrupt(self):
        state = self.tmp / "update"
        info = U.check("3.0.0-beta.1", self.api([self.release("v3.0.0-beta.2")]))
        seen = []
        self.assertEqual(U.stage(info, progress=seen.append, state=state), "3.0.0-beta.2")
        self.assertEqual(U.staged_version(state), "3.0.0-beta.2")
        self.assertTrue((state / "staged" / "start.bat").is_file())
        self.assertEqual(seen[-1], 1.0)
        bad = dict(info, sha256="0" * 64)
        with self.assertRaises(ValueError):
            U.stage(bad, state=state)
        self.assertIsNone(U.staged_version(state))

    def test_stage_github_zipball_layout(self):
        rel = self.tmp / "rel2"
        make_release(rel, "3.0.0-beta.3")
        z = self.tmp / "zipball.zip"
        zip_tree(rel, z, "Anime-Shhh-osu-gen-abc1234")
        state = self.tmp / "update"
        info = {"version": "3.0.0-beta.3", "url": z.as_uri(), "size": None, "sha256": None}
        self.assertEqual(U.stage(info, state=state), "3.0.0-beta.3")


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()) / "osu-gen"
        make_release(self.root, "3.0.0-beta.1")
        (self.root / "docs").mkdir()
        (self.root / "docs" / "old.md").write_text("old doc")
        for keep in (".venv", "models", "output", "tools"):
            (self.root / keep).mkdir()
            (self.root / keep / "data").write_text(keep)
        (self.root / "my-song.mp3").write_text("user file")
        self.state = self.root / "update"
        self.state.mkdir()
        make_release(self.state / "staged", "3.0.0-beta.2", extra="new")
        (self.state / "staged.json").write_text(json.dumps({"version": "3.0.0-beta.2"}))

    def version(self):
        return (self.root / "src" / "v3" / "app" / "version.py").read_text()

    def test_apply_then_rollback(self):
        self.assertTrue(U.apply(root=self.root, state=self.state, log=lambda m: None))
        self.assertIn("beta.2", self.version())
        self.assertIn("new", (self.root / "README.md").read_text())
        self.assertFalse((self.root / "docs").exists())            # removed from the release, so removed here
        for keep in (".venv", "models", "output", "tools"):
            self.assertEqual((self.root / keep / "data").read_text(), keep)
        self.assertEqual((self.root / "my-song.mp3").read_text(), "user file")
        self.assertFalse((self.state / "staged").exists())
        self.assertFalse((self.state / "staged.json").exists())
        self.assertIn("beta.1", (self.state / "previous" / "src" / "v3" / "app" / "version.py").read_text())
        self.assertFalse(U.apply(root=self.root, state=self.state, log=lambda m: None))   # nothing staged now

        self.assertTrue(U.apply(rollback=True, root=self.root, state=self.state, log=lambda m: None))
        self.assertIn("beta.1", self.version())
        self.assertEqual((self.root / "docs" / "old.md").read_text(), "old doc")
        self.assertEqual((self.root / "my-song.mp3").read_text(), "user file")
        self.assertEqual((self.root / "models" / "data").read_text(), "models")

    def test_failed_swap_restores_old_code(self):
        real_move = U._move
        calls = []

        def flaky(src, dst, tries=20):
            calls.append(src)
            if src.parent.name == "staged" and src.name == "start.bat":
                raise PermissionError("locked")
            real_move(src, dst, tries)
        U._move = flaky
        try:
            self.assertFalse(U.apply(root=self.root, state=self.state, log=lambda m: None))
        finally:
            U._move = real_move
        self.assertIn("beta.1", self.version())
        self.assertEqual((self.root / "docs" / "old.md").read_text(), "old doc")
        self.assertTrue((self.state / "error.txt").exists())
        self.assertFalse((self.state / "staged.json").exists())      # not retried on every start


if __name__ == "__main__":
    unittest.main()
