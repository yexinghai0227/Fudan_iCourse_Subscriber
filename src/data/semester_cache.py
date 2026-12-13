"""One encrypted summary checkpoint per account/course, separate from data/.

Use the workflow's checkout credentials, never a token in a URL. Each branch
has one authenticated ciphertext, no checkout or modification of the index.
Ordinary fast-forward pushes reject conflicting writers.
"""
import gzip
import hashlib
import hmac
import json
import os
import subprocess

from Crypto.Cipher import AES


class SemesterCache:
    def __init__(self, student, course, smtp_password, *, cwd=None):
        # The existing high-entropy SMTP app password is stable through UIS
        # rotations. Rotating it starts a fresh cache. No UIS password or
        # one-time secret is needed to decrypt the cache.
        context = f"FiCS/audio2/v1/{student}/{course}".encode()
        key = hashlib.pbkdf2_hmac("sha256", smtp_password.encode(), context, 600_000)
        self._key = hmac.digest(key, b"encryption", "sha256")
        name = hmac.digest(key, b"branch", "sha256").hex()[:32]
        self._ref = f"refs/heads/audio2-{name}"
        self._cwd = cwd
        self._head = None
        self.notes = {}
        self.sent = None

    def _git(self, *args, data=None):
        return subprocess.run(
            ["git", "-c", "user.name=github-actions[bot]", "-c",
             "user.email=41898282+github-actions[bot]@users.noreply.github.com", *args],
            input=data, capture_output=True, check=True, timeout=90, cwd=self._cwd,
        ).stdout

    def load(self):
        if not self._git("ls-remote", "--heads", "origin", self._ref).strip():
            return
        self._git("fetch", "--no-tags", "--depth=1", "origin", self._ref)
        self._head = self._git("rev-parse", "FETCH_HEAD").decode().strip()
        blob = self._git("show", f"{self._head}:notes.enc")
        cipher = AES.new(self._key, AES.MODE_GCM, nonce=blob[:12])
        raw = cipher.decrypt_and_verify(blob[28:], blob[12:28])
        state = json.loads(gzip.decompress(raw))
        self.notes, self.sent = state["notes"], state["sent"]

    def save(self):
        state = json.dumps({"notes": self.notes, "sent": self.sent}, ensure_ascii=False)
        cipher = AES.new(self._key, AES.MODE_GCM, nonce=os.urandom(12))
        body, tag = cipher.encrypt_and_digest(gzip.compress(state.encode()))
        blob = self._git("hash-object", "-w", "--stdin", data=cipher.nonce + tag + body)
        entry = b"100644 blob " + blob.strip() + b"\tnotes.enc\n"
        tree = self._git("mktree", data=entry).decode().strip()
        parent = ["-p", self._head] if self._head else []
        head = self._git("commit-tree", tree, *parent, "-m", "Save encrypted notes").decode().strip()
        self._git("push", "origin", f"{head}:{self._ref}")
        self._head = head
