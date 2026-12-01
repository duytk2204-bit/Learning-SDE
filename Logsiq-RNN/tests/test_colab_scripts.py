"""Tests of the Colab helper scripts that can be checked without a network or a runtime."""
import contextlib
import importlib.util
import io
import os
import shlex
import sys
import tarfile
import tempfile
import unittest
import urllib.request
import zipfile
from unittest import mock

import _bootstrap


def load_script(name: str):
    path = os.path.join(_bootstrap.ROOT, "scripts", "colab", name + ".py")
    spec = importlib.util.spec_from_file_location("colab_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = load_script("fetch_ntu120")
probe = load_script("gdrive_available")
launch = load_script("launch")
remote_job = load_script("remote_job")
fetch_chalearn = load_script("fetch_chalearn2013")

# the pages Google Drive serves for a large public file (structure observed in November 2026)
WARNING_PAGE = (
    '<html><head><title>Google Drive - Virus scan warning</title></head><body>'
    '<p class="uc-warning-caption">Google Drive can\'t scan this file for viruses.</p>'
    '<form id="download-form" action="https://drive.usercontent.google.com/download" method="get">'
    '<input type="submit" id="uc-download-link" value="Download anyway"/>'
    '<input type="hidden" name="id" value="FILE"><input type="hidden" name="export" value="download">'
    '<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="u-1"></form>'
    '</body></html>'
)
QUOTA_PAGE = (
    '<html><head><title>Google Drive - Quota exceeded</title></head><body>'
    '<p class="uc-error-caption">Sorry, you can&#39;t view or download this file at this time.</p>'
    '<p class="uc-error-subcaption">Too many users have viewed or downloaded this file recently. '
    'Please try accessing the file again later.</p></body></html>'
)


class FakeResponse:
    def __init__(self, page=None):
        self.page = page
        self.headers = {} if page is not None else {"Content-Disposition": 'attachment; filename="x.zip"'}
        self.body_read = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, limit=-1):
        self.body_read = True
        return (self.page or "").encode("utf-8")


class FakeOpener:
    def __init__(self, pages):
        self.responses = [FakeResponse(page) for page in pages]
        self.urls = []

    def open(self, request, timeout=None):
        self.urls.append(request.full_url)
        return self.responses[len(self.urls) - 1]


class TestDriveProbe(unittest.TestCase):
    def status(self, pages):
        opener = FakeOpener(pages)
        with mock.patch.object(probe.urllib.request, "build_opener", return_value=opener):
            return probe.status("FILE"), opener

    def test_large_file_that_can_be_downloaded(self):
        state, opener = self.status([WARNING_PAGE, None])
        self.assertEqual(state, "available")
        self.assertIn("id=FILE", opener.urls[0])
        # the hidden fields of the confirmation form are sent back
        self.assertTrue(opener.urls[1].startswith("https://drive.usercontent.google.com/download?"))
        self.assertIn("confirm=t", opener.urls[1])
        self.assertIn("uuid=u-1", opener.urls[1])
        self.assertFalse(opener.responses[1].body_read)  # the file itself is never read

    def test_small_file_is_served_directly(self):
        self.assertEqual(self.status([None])[0], "available")

    def test_quota_exceeded_after_the_confirmation(self):
        state, opener = self.status([WARNING_PAGE, QUOTA_PAGE])
        self.assertEqual((state, len(opener.urls)), ("blocked", 2))
        self.assertEqual(self.status([QUOTA_PAGE])[0], "blocked")

    def test_unrecognised_page(self):
        self.assertTrue(self.status(["<html>Sign in</html>"])[0].startswith("unknown: no download form"))


class FakeGdown:
    """Stands in for ``gdown``: ``refusals[file_id]`` requests are refused before one succeeds."""

    def __init__(self, refusals=None, raises=True):
        self.refusals = dict(refusals or {})
        self.raises = raises
        self.calls = []

    def download(self, id, output, quiet=True):
        self.calls.append(id)
        if self.refusals.get(id, 0) > 0:
            self.refusals[id] -= 1
            if self.raises:
                raise RuntimeError("Too many users have viewed or downloaded this file recently.")
            return None
        with zipfile.ZipFile(output, "w") as zf:
            zf.writestr(f"skeletons/{id}.skeleton", "0\n")
        return output


class TestFetchArchives(unittest.TestCase):
    def run_fetch(self, gdown, out_dir, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as log, \
                mock.patch.object(fetch, "RETRY_SECONDS", 0.01), \
                mock.patch.object(fetch.time, "sleep") as sleep:
            try:
                fetch.fetch_archives(gdown, ["a", "b"], out_dir, **kwargs)
                failure = None
            except SystemExit as exc:
                failure = str(exc)
        return failure, sleep.call_count, log.getvalue()

    def extracted(self, out_dir, number, file_id):
        return os.path.exists(os.path.join(out_dir, f"part{number}", "skeletons", f"{file_id}.skeleton"))

    def test_all_archives_arrive(self):
        gdown = FakeGdown()
        with tempfile.TemporaryDirectory() as out_dir:
            failure, sleeps, _ = self.run_fetch(gdown, out_dir)
            self.assertIsNone(failure)
            self.assertEqual((sorted(gdown.calls), sleeps), (["a", "b"], 0))
            for number, file_id in ((1, "a"), (2, "b")):
                self.assertTrue(self.extracted(out_dir, number, file_id))
                self.assertTrue(os.path.exists(os.path.join(out_dir, f"skeletons_part{number}.zip.done")))
                self.assertFalse(os.path.exists(os.path.join(out_dir, f"skeletons_part{number}.zip")))
            # a second run downloads nothing
            self.assertIsNone(self.run_fetch(gdown, out_dir)[0])
            self.assertEqual(len(gdown.calls), 2)

    def test_refused_archive_is_requested_again(self):
        for raises in (True, False):  # recent gdown raises, older versions return None
            gdown = FakeGdown({"b": 2}, raises=raises)
            with tempfile.TemporaryDirectory() as out_dir:
                failure, sleeps, log = self.run_fetch(gdown, out_dir, retry_minutes=5)
                self.assertIsNone(failure)
                self.assertEqual((gdown.calls.count("a"), gdown.calls.count("b"), sleeps), (1, 3, 2))
                self.assertTrue(self.extracted(out_dir, 1, "a") and self.extracted(out_dir, 2, "b"))
                self.assertIn("part 2: refused", log)

    def test_nothing_arrives_fails_at_once(self):
        gdown = FakeGdown({"a": 9, "b": 9})
        with tempfile.TemporaryDirectory() as out_dir:
            failure, sleeps, _ = self.run_fetch(gdown, out_dir, retry_minutes=60)
            self.assertIn("no archive could be downloaded", failure)
            self.assertEqual((sorted(gdown.calls), sleeps), (["a", "b"], 0))

    def test_retry_budget_and_resume(self):
        gdown = FakeGdown({"b": 3})
        with tempfile.TemporaryDirectory() as out_dir:
            failure, sleeps, _ = self.run_fetch(gdown, out_dir)  # no retries allowed
            self.assertIn("part 2 could not be downloaded", failure)
            self.assertEqual((gdown.calls, sleeps), (gdown.calls[:2], 0))
            self.assertTrue(self.extracted(out_dir, 1, "a"))
            self.assertFalse(self.extracted(out_dir, 2, "b"))
            # the part that arrived is kept: a later run only asks for the other one
            failure, _, _ = self.run_fetch(gdown, out_dir, retry_minutes=5)
            self.assertIsNone(failure)
            self.assertEqual(gdown.calls.count("a"), 1)
            self.assertTrue(self.extracted(out_dir, 2, "b"))


class TestFetchChalearn(unittest.TestCase):
    """The challenge packs one zip per recording session into tar archives."""

    @staticmethod
    def session_zip(name: str) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr(f"{name}_color.mp4", b"video" * 100)
            zf.writestr(f"{name}_data.mat", f"mat of {name}".encode())
        return buffer.getvalue()

    def make_tar(self, path: str, names) -> None:
        with tarfile.open(path, "w:gz") as tar:
            for name in names:
                data = self.session_zip(name)
                info = tarfile.TarInfo(f"training/{name}.zip")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    def check(self, folder: str, names) -> None:
        self.assertEqual(sorted(os.listdir(folder)), [f"{name}_data.mat" for name in names])
        for name in names:
            with open(os.path.join(folder, f"{name}_data.mat"), "rb") as handle:
                self.assertEqual(handle.read(), f"mat of {name}".encode())

    def test_mat_files_are_taken_out_of_nested_archives(self):
        names = ["Sample00001", "Sample00002"]
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "training1.tar.gz")
            self.make_tar(archive, names)
            seen = []
            self.assertEqual(fetch_chalearn.scan(archive, archive, os.path.join(tmp, "a"), seen), 2)
            self.check(os.path.join(tmp, "a"), names)
            self.assertTrue(any("Sample00001.zip" in line for line in seen))
            # the kaggle tool may wrap a download in a zip of its own
            wrapped = os.path.join(tmp, "training1.tar.gz.zip")
            with zipfile.ZipFile(wrapped, "w") as zf:
                zf.write(archive, "training1.tar.gz")
            self.assertEqual(fetch_chalearn.scan(wrapped, wrapped, os.path.join(tmp, "b"), []), 2)
            self.check(os.path.join(tmp, "b"), names)

    def test_plain_files_and_folders_of_mat_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "valid.zip")
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("valid/Sample00410_data.mat", b"mat of Sample00410")
                zf.writestr("valid/readme.txt", b"hello")
            self.assertEqual(fetch_chalearn.scan(archive, archive, os.path.join(tmp, "out"), []), 1)
            self.check(os.path.join(tmp, "out"), ["Sample00410"])

    def test_label_archive_of_the_validation_set(self):
        """Only the SampleXXXXX.txt members of the organisers' label archive are unpacked."""
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "labels.tar.gz")
            members = {"Sample00410.txt": b"basta;1;20\nfame;25;60\n", "labels/Sample00411.txt": b"ok;10;45\n",
                       "../Sample99999.md": b"not a label file", "notes.txt": b"neither"}
            with tarfile.open(archive, "w:gz") as tar:
                for name, data in members.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                link = tarfile.TarInfo("Sample00412.txt")
                link.type, link.linkname = tarfile.SYMTYPE, "Sample00410.txt"
                tar.addfile(link)
            url = "file:" + urllib.request.pathname2url(archive)
            target = os.path.join(tmp, "out", "val_labels")
            self.assertEqual(fetch_chalearn.fetch_validation_labels(target, url), 2)
            self.assertEqual(sorted(os.listdir(target)), ["Sample00410.txt", "Sample00411.txt"])
            self.assertEqual(os.listdir(os.path.join(tmp, "out")), ["val_labels"])
            with open(os.path.join(target, "Sample00411.txt"), "rb") as handle:
                self.assertEqual(handle.read(), b"ok;10;45\n")
            empty = os.path.join(tmp, "empty.tar.gz")
            with tarfile.open(empty, "w:gz"):
                pass
            with self.assertRaises(SystemExit):
                fetch_chalearn.fetch_validation_labels(target, "file:" + urllib.request.pathname2url(empty))
            # the summary reads the unlabelled sessions with these labels
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from test_data import write_chalearn_mat

            os.makedirs(os.path.join(tmp, "out", "val"))
            for session in (410, 411):
                write_chalearn_mat(os.path.join(tmp, "out", "val", f"Sample{session:05d}_data.mat"), 60, [], seed=session)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                fetch_chalearn.summarise(os.path.join(tmp, "out"))
            self.assertIn("val_labels: 2 label files, 3 labels", output.getvalue())
            self.assertIn("val: 2 sessions (Sample00410 .. Sample00411), 2 with labels, 3 labelled gestures", output.getvalue())

    def test_missing_credentials_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"KAGGLE_API_TOKEN": ""}), \
                mock.patch.object(fetch_chalearn.os.path, "expanduser", return_value=os.path.join(tmp, "home")):
            with self.assertRaises(SystemExit) as raised:
                fetch_chalearn.install_credentials(os.path.join(tmp, "nothing_here"))
            self.assertIn("no Kaggle credentials", str(raised.exception))
            # a kaggle.json dropped in the credentials folder is copied for the kaggle tool, owner-only
            os.makedirs(os.path.join(tmp, "drop"))
            with open(os.path.join(tmp, "drop", "kaggle.json"), "w") as handle:
                handle.write("{}")
            fetch_chalearn.install_credentials(os.path.join(tmp, "drop"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "home", ".kaggle", "kaggle.json")))


class TestLaunchHelpers(unittest.TestCase):
    def test_runs_zip_keeps_light_files_of_matching_runs(self):
        runs = {
            "ntu120_xsub/rnn_abc/seed0": ["metrics.json", "history.json", "config.yaml", "best.pt"],
            "chalearn2013/rnn_def/seed0": ["metrics.json"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "runs")
            for run, files in runs.items():
                folder = os.path.join(source, *run.split("/"))
                os.makedirs(folder)
                for name in files:
                    with open(os.path.join(folder, name), "w") as handle:
                        handle.write("{}")
            target = os.path.join(tmp, "runs.zip")
            self.assertEqual(launch.make_runs_zip(source, target, match="ntu120"), 3)
            with zipfile.ZipFile(target) as zf:
                self.assertEqual(zf.namelist(), [
                    "ntu120_xsub/rnn_abc/seed0/config.yaml",
                    "ntu120_xsub/rnn_abc/seed0/history.json",
                    "ntu120_xsub/rnn_abc/seed0/metrics.json",
                ])
            self.assertEqual(launch.make_runs_zip(source, target), 4)  # checkpoints are never uploaded

    def test_large_upload_is_cut_into_parts_and_joined(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "data.bin")
            payload = bytes(range(256)) * 41  # 10496 bytes
            with open(source, "wb") as handle:
                handle.write(payload)
            parts, sha256 = launch.split_file(source, os.path.join(tmp, "parts"), part_bytes=4000)
            self.assertEqual([os.path.getsize(part) for part in parts], [4000, 4000, 2496])
            target = os.path.join(tmp, "vm", "data", "data.bin")  # the folder does not exist yet
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(launch.join_code(parts, target, sha256), {})
            self.assertIn("joined 3 parts", output.getvalue())
            with open(target, "rb") as handle:
                self.assertEqual(handle.read(), payload)
            self.assertFalse(any(os.path.exists(part) for part in parts))
            # a damaged part is noticed and nothing is left at the target
            parts, sha256 = launch.split_file(source, os.path.join(tmp, "parts"), part_bytes=4000)
            with open(parts[1], "r+b") as handle:
                handle.write(b"x")
            with self.assertRaises(SystemExit):
                exec(launch.join_code(parts, target + "2", sha256), {})
            self.assertEqual(os.listdir(os.path.dirname(target)), ["data.bin"])

    def test_command_survives_the_trip_to_the_vm(self):
        # `run` joins the quoted arguments; the remote job splits them again
        command = ["scripts/a.py", "--set", "train.seeds=[0,1,2]", "&&", "-c", "print('kernel idle')"]
        sent = " ".join(launch._quote(arg) for arg in command)
        self.assertEqual(shlex.split(sent), command)
        self.assertEqual(remote_job.split_chain(shlex.split(sent)), [command[:3], command[4:]])


class TestRemoteJob(unittest.TestCase):
    def run_job(self, job):
        with tempfile.TemporaryDirectory() as project:
            env = {"LOGSIG_JOB": job, "LOGSIG_JOB_NAME": "t", "LOGSIG_DIR": project}
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()) as out:
                code = remote_job.run_job()
            with open(os.path.join(project, "outputs", "_colab", "t.log"), encoding="utf-8") as handle:
                return code, out.getvalue(), handle.read()

    def test_single_command(self):
        code, out, log = self.run_job("-c 'print(40 + 2)'")
        self.assertEqual(code, 0)
        self.assertIn("42\n", log)
        self.assertRegex(log.splitlines()[-1], r"^\[remote_job\] exit code 0 after ")
        self.assertEqual(out, log)

    def test_chain_stops_at_the_first_failure(self):
        job = "-c 'print(1)' '&&' -c 'import sys; print(2); sys.exit(3)' '&&' -c 'print(4)'"
        code, out, log = self.run_job(job)
        self.assertEqual(code, 3)
        lines = log.splitlines()
        self.assertIn("1", lines)
        self.assertIn("2", lines)
        self.assertNotIn("4", lines)
        self.assertIn("[remote_job] (2/3)", log)
        self.assertRegex(lines[-1], r"^\[remote_job\] exit code 3 after ")
        # the line that launch.py parses is also what the CLI sees last
        self.assertRegex(out.splitlines()[-1], r"\[remote_job\] exit code (\d+)")


if __name__ == "__main__":
    unittest.main()
