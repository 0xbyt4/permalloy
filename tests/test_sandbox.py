#!/usr/bin/env python3
"""What sandbox/server.sb lets a process do, shown on small system programs that stand in for the server: each runs
as BINARY under the profile. No model and no GPU. What permalloy itself needs of Metal is not covered here.

    python3 -I -B tests/test_sandbox.py
"""

import os
import socket
import subprocess
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
PROFILE = os.path.join(HERE, "..", "sandbox", "server.sb")


class ServerProfile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = os.path.realpath(folder.name)
        for name in ("models", "kernels", "private"):
            os.mkdir(os.path.join(self.root, name))
            with open(os.path.join(self.root, name, "file"), "w") as f:
                f.write("text of " + name)
        os.symlink(self.path("private", "file"), self.path("models", "link"))

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def command(self, *command, conversations=None):
        cache = subprocess.run(["getconf", "DARWIN_USER_CACHE_DIR"], capture_output=True, text=True, check=True).stdout.strip()
        values = {
            "BINARY": command[0],
            "KERNELS": self.path("kernels"),
            "KERNELS_LINK": self.path("kernels"),
            "MODEL_DIR": self.path("models"),
            "USER_CACHE": os.path.realpath(cache),
        }
        if conversations:
            values["CONVERSATIONS"] = conversations
        defines = [part for name, value in values.items() for part in ("-D", name + "=" + value)]
        return ["/usr/bin/sandbox-exec", "-f", PROFILE, *defines, *command]

    def run_in(self, *command, conversations=None, **more):
        return subprocess.run(self.command(*command, conversations=conversations), capture_output=True, text=True, timeout=30, **more)

    def refused(self, *command, **more):
        done = self.run_in(*command, **more)
        self.assertNotEqual(done.returncode, 0, command)
        self.assertIn("Operation not permitted", done.stderr, command)

    def test_reads_the_model_and_kernels_folders_and_nothing_else_of_the_user(self):
        for name in ("models", "kernels"):
            done = self.run_in("/bin/cat", self.path(name, "file"))
            self.assertEqual((done.returncode, done.stdout), (0, "text of " + name), done.stderr)
        self.refused("/bin/cat", self.path("private", "file"))
        # A link in the model folder does not lead out of it.
        self.refused("/bin/cat", self.path("models", "link"))
        self.refused("/bin/ls", os.path.expanduser("~"))

    def test_writes_no_file(self):
        for name in ("models", "kernels", "private"):
            self.refused("/usr/bin/touch", self.path(name, "new"))
            self.refused("/bin/rm", "-f", self.path(name, "file"))
            self.assertEqual(os.listdir(self.path(name)).count("file"), 1)
            self.assertFalse(os.path.exists(self.path(name, "new")))

    def test_writes_the_conversations_folder_alone_where_one_is_named(self):
        kept = self.path("kept")
        os.mkdir(kept)
        done = self.run_in("/usr/bin/touch", os.path.join(kept, "new"), conversations=kept)
        self.assertEqual(done.returncode, 0, done.stderr)
        # The server locks its folder.
        done = self.run_in("/usr/bin/lockf", "-k", "-t", "0", os.path.join(kept, "new"), "/usr/bin/true", conversations=kept)
        # Its lock taken, lockf fails at the program it would start.
        self.assertIn("cannot fork", done.stderr)
        done = self.run_in("/bin/mv", os.path.join(kept, "new"), os.path.join(kept, "named"), conversations=kept)
        self.assertEqual((done.returncode, os.listdir(kept)), (0, ["named"]), done.stderr)
        for name in ("models", "kernels", "private"):
            self.refused("/usr/bin/touch", self.path(name, "new"), conversations=kept)
            self.refused("/bin/rm", "-f", self.path(name, "file"), conversations=kept)
        self.refused("/bin/cat", self.path("private", "file"), conversations=kept)

    def test_starts_no_other_program(self):
        # The shell may run, and its own words work; a program it would start does not.
        done = self.run_in("/bin/zsh", "-f", "-c", "echo here; exec /bin/cat " + self.path("models", "file"))
        self.assertIn("here", done.stdout)
        self.assertNotIn("text of", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def test_connects_nowhere_but_takes_connections(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            server.settimeout(0.5)
            port = server.getsockname()[1]
            done = self.run_in("/usr/bin/nc", "-n", "-w", "2", "127.0.0.1", str(port), stdin=subprocess.DEVNULL)
            self.assertNotEqual(done.returncode, 0)
            with self.assertRaises(socket.timeout):
                server.accept()
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        listener = subprocess.Popen(
            self.command("/usr/bin/nc", "-n", "-l", "127.0.0.1", str(port)),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        timer = threading.Timer(20, listener.kill)
        timer.start()
        try:
            while listener.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", port), 1) as client:
                        client.sendall(b"hello")
                    break
                except ConnectionRefusedError:
                    pass
            out, err = listener.communicate()
        finally:
            timer.cancel()
        self.assertEqual(out, b"hello", err)


if __name__ == "__main__":
    unittest.main()
