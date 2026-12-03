"""ffmpeg resolution: the bundled imageio-ffmpeg build wins, $FFMPEG is validated."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flowhmr.utils import runtime_video_processing as video

EXE_NAME = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"


class FindFfmpegTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def executable(self, *parts):
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return str(path)

    def resolve(self, *, ffmpeg_env=None, bundled=None, on_path=None):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {}, clear=False))
            os.environ.pop("FFMPEG", None)
            if ffmpeg_env is not None:
                os.environ["FFMPEG"] = ffmpeg_env
            binary = stack.enter_context(patch("imageio_ffmpeg.get_ffmpeg_exe"))
            if bundled is None:
                binary.side_effect = RuntimeError("imageio-ffmpeg is not installed")
            else:
                binary.return_value = bundled
            stack.enter_context(patch("shutil.which", return_value=on_path))
            return video.find_ffmpeg()

    def test_bundled_binary_is_the_default(self):
        bundled = self.executable("site-packages", "imageio_ffmpeg", "binaries", EXE_NAME)
        system = self.executable("system", EXE_NAME)
        self.assertEqual(self.resolve(bundled=bundled, on_path=system), bundled)

    def test_ffmpeg_env_executable_overrides_bundled(self):
        bundled = self.executable("site-packages", "imageio_ffmpeg", "binaries", EXE_NAME)
        custom = self.executable("custom", "bin", EXE_NAME)
        self.assertEqual(self.resolve(ffmpeg_env=custom, bundled=bundled), custom)

    def test_ffmpeg_env_directory_resolves_the_executable(self):
        # Issue #14: the variable is commonly set to the bin directory.
        bundled = self.executable("site-packages", "imageio_ffmpeg", "binaries", EXE_NAME)
        directory = self.root / "custom" / "bin"
        custom = self.executable("custom", "bin", EXE_NAME)
        self.assertEqual(self.resolve(ffmpeg_env=str(directory), bundled=bundled), custom)

    def test_invalid_ffmpeg_env_falls_back_to_bundled(self):
        bundled = self.executable("site-packages", "imageio_ffmpeg", "binaries", EXE_NAME)
        missing = str(self.root / "missing" / "bin")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            found = self.resolve(ffmpeg_env=missing, bundled=bundled)
        self.assertEqual(found, bundled)
        self.assertIn("ignoring $FFMPEG", output.getvalue())

    def test_path_is_the_last_resort(self):
        system = self.executable("system", EXE_NAME)
        self.assertEqual(self.resolve(on_path=system), system)

    def test_missing_ffmpeg_is_reported(self):
        with self.assertRaises(RuntimeError) as error:
            self.resolve()
        self.assertIn("ffmpeg not found", str(error.exception))


class TranscodeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def transcode(self, run, force_fps=30):
        with patch.object(video, "find_ffmpeg", return_value="ffmpeg"), patch.object(video.subprocess, "run", run):
            return Path(video.VideoProcessor.transcode("input.mov", str(self.root), force_fps=force_fps))

    def test_unsupported_audio_retries_without_audio(self):
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            if "-an" not in command:
                raise subprocess.CalledProcessError(1, command, stderr="no decoder found for: apple_apac")
            Path(command[-1]).write_bytes(b"video only")

        result = self.transcode(run)

        self.assertEqual(result.read_bytes(), b"video only")
        self.assertTrue(all("0:a:0?" in cmd for cmd in commands[:-1]))
        self.assertIn("0:v:0", commands[-1])
        self.assertNotIn("-c:a", commands[-1])
        self.assertEqual(list(self.root.iterdir()), [result])

    def test_supported_audio_uses_existing_mapping(self):
        def run(command, **kwargs):
            self.assertIn("0:a:0?", command)
            self.assertNotIn("-an", command)
            Path(command[-1]).write_bytes(b"video with audio")

        self.assertEqual(self.transcode(run).read_bytes(), b"video with audio")

    def test_failed_retry_removes_partial_output(self):
        def run(command, **kwargs):
            Path(command[-1]).write_bytes(b"partial")
            raise subprocess.CalledProcessError(1, command, stderr="video failure")

        with self.assertRaisesRegex(RuntimeError, "video failure"):
            self.transcode(run, force_fps=None)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
