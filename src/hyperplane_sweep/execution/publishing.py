"""Immutable, graph-at-a-time publication to a shared GitHub branch.

The publisher uses ordinary Git objects (never Git LFS), a detached temporary
worktree, atomic commits, and fetch/rebase/push retries for concurrent workers.
It never force-pushes and never overwrites an existing completed graph.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Mapping

from ..benchmarks.persistence import atomic_json, sha256


MAX_GITHUB_BLOB_BYTES = 90 * 1024 * 1024  # stay below GitHub's 100 MiB hard limit
DEFAULT_GIT_CHUNK_BYTES = 40 * 1024 * 1024


class PublicationError(RuntimeError):
    """A graph could not be safely published or verified."""


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def graph_slug(graph_id: int, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or "graph"
    return f"g{int(graph_id):03d}-{slug}"


def graph_result_path(benchmark: str, campaign_id: str, graph_id: int, name: str) -> str:
    if not re.fullmatch(r"experiment\d{3,}", campaign_id):
        raise ValueError("campaign_id must use sequential form experiment001, experiment002, ...")
    return PurePosixPath("results", benchmark, campaign_id, "graphs",
                         graph_slug(graph_id, name)).as_posix()


def gset_integration_paths(benchmark, campaign_id, name):
    """One approved integration experiment; graph-specific runtime receipts."""
    if campaign_id == "experiment007":
        if benchmark == "gset" and re.fullmatch(r"G(?:[1-9]|[1-5][0-9]|6[0-7]|70|72|77|81)", name):
            pass
        elif benchmark == "snap_dimacs10" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
            pass
        else:
            raise ValueError("Invalid full-cohort graph path")
        root = f"experiments/{benchmark}/iterations1000-patience100-seeds31"
    else:
        if benchmark != "gset" or campaign_id not in ("experiment004", "experiment005", "experiment006") or not re.fullmatch(r"G(?:[1-9]|10)", name):
            raise ValueError("Descriptive layout is reserved for approved benchmark trials")
        root = "experiments/gset" if campaign_id == "experiment004" else "experiments/gset/iterations1000-patience100-seeds31"
    return f"{root}/_provenance/{name}.json", f"{root}/{name}"


def assign_static_shard(records, worker_index: int, worker_count: int):
    """Assign registry-ordered records round-robin, with stable zero-based indices."""
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("Require worker_count >= 1 and 0 <= worker_index < worker_count")
    return [record for position, record in enumerate(records)
            if position % worker_count == worker_index]


def _safe_relative(path: str) -> str:
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError(f"Unsafe repository-relative publication path: {path!r}")
    return pure.as_posix()


def chunk_large_files(directory: str | Path, *, max_blob_bytes: int = MAX_GITHUB_BLOB_BYTES,
                      chunk_bytes: int = DEFAULT_GIT_CHUNK_BYTES) -> list[dict]:
    """Split oversized files into checksummed ordinary-Git chunks.

    The original file is removed from the staged bundle. A small JSON manifest
    binds the original size/hash and ordered chunk hashes. Consumers reconstruct
    the exact original bytes after validating the Git artifact manifest.
    """
    root = Path(directory)
    if chunk_bytes < 1 or max_blob_bytes < 1 or chunk_bytes > max_blob_bytes:
        raise ValueError("chunk_bytes must be positive and no larger than max_blob_bytes")
    results = []
    for source in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".chunks.json")):
        size = source.stat().st_size
        if size <= max_blob_bytes:
            continue
        original_sha = sha256(source)
        chunks = []
        with source.open("rb") as stream:
            index = 0
            while True:
                data = stream.read(chunk_bytes)
                if not data:
                    break
                chunk = source.with_name(f"{source.name}.part{index:05d}")
                chunk.write_bytes(data)
                chunks.append({"path": chunk.relative_to(root).as_posix(),
                               "size_bytes": len(data), "sha256": sha256(chunk)})
                index += 1
        manifest = {"schema_version": 1, "reassembly": "concatenate_chunks_in_order",
                    "original_path": source.relative_to(root).as_posix(),
                    "original_size_bytes": size, "original_sha256": original_sha,
                    "chunk_count": len(chunks), "chunks": chunks}
        atomic_json(source.with_name(source.name + ".chunks.json"), manifest)
        source.unlink()
        results.append(manifest)
    return results


def restore_chunked_files(directory: str | Path) -> list[dict]:
    """Reassemble original files from validated chunk manifests in a fetched bundle."""
    root = Path(directory)
    restored = []
    for manifest_path in sorted(root.rglob("*.chunks.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("reassembly") != "concatenate_chunks_in_order":
            raise PublicationError(f"Unsupported chunk manifest: {manifest_path}")
        if int(manifest.get("chunk_count", -1)) != len(manifest.get("chunks", [])):
            raise PublicationError(f"Chunk count differs from chunk manifest: {manifest_path}")
        target = root / _safe_relative(manifest["original_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".reassembling")
        with temporary.open("wb") as output:
            for chunk in manifest.get("chunks", []):
                chunk_path = root / _safe_relative(chunk["path"])
                if not chunk_path.is_file():
                    raise PublicationError(f"Missing artifact chunk: {chunk_path}")
                if chunk_path.stat().st_size != int(chunk["size_bytes"]) or sha256(chunk_path) != chunk["sha256"]:
                    raise PublicationError(f"Artifact chunk checksum mismatch: {chunk_path}")
                with chunk_path.open("rb") as source:
                    shutil.copyfileobj(source, output)
        if temporary.stat().st_size != int(manifest["original_size_bytes"]) or sha256(temporary) != manifest["original_sha256"]:
            temporary.unlink(missing_ok=True)
            raise PublicationError(f"Reassembled artifact checksum mismatch: {target}")
        temporary.replace(target)
        restored.append(manifest)
    return restored


class GitHubPublisher:
    """Publish immutable result paths through a configured Git remote.

    Authentication is delegated to Git's credential helper/SSH agent. The
    publisher never accepts or writes a token and does not put credentials in
    remote URLs. `allow_non_github_remote` exists only for local bare-repo tests.
    """

    def __init__(self, repository_root: str | Path, remote: str = "origin",
                 branch: str = "main", *, base_branch: str = "main",
                 retries: int = 8, max_blob_bytes: int = MAX_GITHUB_BLOB_BYTES,
                 allow_non_github_remote: bool = False):
        self.root = Path(repository_root).resolve()
        self.remote = remote
        self.branch = branch
        self.base_branch = base_branch
        self.retries = int(retries)
        self.max_blob_bytes = int(max_blob_bytes)
        self.allow_non_github_remote = bool(allow_non_github_remote)
        if self.retries < 1 or self.max_blob_bytes < 1:
            raise ValueError("retries and max_blob_bytes must be positive")
        self._validate_repository_and_remote()

    def _git(self, *args: str, cwd: Path | None = None, check: bool = True,
             input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        cp = subprocess.run(
            ["git", *args], cwd=str(cwd or self.root), env=env,
            input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            check=False,
        )
        if check and cp.returncode != 0:
            stderr = cp.stderr.decode("utf-8", errors="replace")[-3000:]
            # Avoid echoing any credential-bearing remote URL from Git output.
            stderr = re.sub(r"https?://[^\s/@]+:[^\s/@]+@", "https://[REDACTED]@", stderr)
            raise PublicationError(f"git {' '.join(args[:3])} failed (exit {cp.returncode}): {stderr}")
        return cp

    def _validate_repository_and_remote(self) -> None:
        if not (self.root / ".git").exists() and not self._git("rev-parse", "--git-dir", check=False).returncode == 0:
            raise PublicationError(f"Not a Git repository: {self.root}")
        cp = self._git("remote", "get-url", self.remote, check=False)
        if cp.returncode != 0:
            raise PublicationError(f"Git remote {self.remote!r} is not configured")
        url = cp.stdout.decode("utf-8", errors="replace").strip()
        if re.search(r"https?://[^/\s]+:[^/\s]+@", url):
            raise PublicationError("Credential-bearing URLs are forbidden; use Git Credential Manager, gh auth setup-git, or SSH")
        is_github = "github.com:" in url or "github.com/" in url
        if not is_github and not self.allow_non_github_remote:
            raise PublicationError("The configured publication remote must be hosted on github.com")

    def _remote_ref(self, branch: str | None = None) -> str | None:
        branch = branch or self.branch
        cp = self._git("ls-remote", "--heads", self.remote, f"refs/heads/{branch}", check=False)
        if cp.returncode != 0:
            raise PublicationError("Unable to inspect the configured GitHub branch; check network access and credentials")
        line = cp.stdout.decode("utf-8", errors="replace").strip()
        return line.split()[0] if line else None

    def _fetch_ref(self, branch: str | None = None) -> str:
        branch = branch or self.branch
        self._git("fetch", "--no-tags", self.remote,
                  f"+refs/heads/{branch}:refs/remotes/{self.remote}/{branch}")
        return f"refs/remotes/{self.remote}/{branch}"

    def _base_ref(self) -> str:
        if self._remote_ref(self.branch):
            return self._fetch_ref(self.branch)
        if self.branch == self.base_branch:
            raise PublicationError(f"Target branch {self.branch!r} does not exist on the remote")
        if not self._remote_ref(self.base_branch):
            raise PublicationError(f"Neither target branch {self.branch!r} nor base branch {self.base_branch!r} exists")
        return self._fetch_ref(self.base_branch)

    def _read_remote_json(self, ref: str, path: str) -> dict | None:
        cp = self._git("show", f"{ref}:{path}", check=False)
        if cp.returncode != 0:
            return None
        try:
            return json.loads(cp.stdout.decode("utf-8"))
        except Exception as exc:
            raise PublicationError(f"Remote JSON is malformed at {path}: {exc}") from exc

    def _check_existing(self, ref: str, target: str, marker_name: str,
                        expected_identity: str, identity_key: str) -> str:
        marker = self._read_remote_json(ref, f"{target}/{marker_name}" if marker_name else target)
        if marker is None:
            # A directory/file may exist without its atomic completion marker.
            exists = self._git("cat-file", "-e", f"{ref}:{target}", check=False).returncode == 0
            if exists:
                raise PublicationError(f"Remote path exists without a valid completion marker: {target}; refusing overwrite")
            return "absent"
        if marker.get(identity_key) == expected_identity:
            return "same"
        raise PublicationError(
            f"Remote publication conflict at {target}: an existing result has a different {identity_key}; refusing overwrite"
        )

    def get_graph_completion(self, target: str, ref: str | None = None) -> dict | None:
        """Return a remote graph completion marker, or None when no graph is published."""
        target = _safe_relative(target)
        if ref is None:
            if not self._remote_ref(self.branch):
                return None
            ref = self._fetch_ref(self.branch)
        marker = self._read_remote_json(ref, f"{target}/COMPLETED.json")
        if marker is None:
            exists = self._git("cat-file", "-e", f"{ref}:{target}", check=False).returncode == 0
            if exists:
                raise PublicationError(f"Remote graph path exists without COMPLETED.json: {target}")
            return None
        return marker

    def is_graph_published(self, target: str, graph_identity_sha256: str) -> bool:
        target = _safe_relative(target)
        if not self._remote_ref(self.branch):
            return False
        ref = self._fetch_ref(self.branch)
        state = self._check_existing(ref, target, "COMPLETED.json",
                                     graph_identity_sha256, "graph_identity_sha256")
        return state == "same"

    def get_path_commit_info(self, relative_path: str, ref: str | None = None) -> dict | None:
        relative_path = _safe_relative(relative_path)
        if ref is None:
            if not self._remote_ref(self.branch):
                return None
            ref = self._fetch_ref(self.branch)
        cp = self._git("log", "-1", "--format=%H%x09%cI", ref, "--", relative_path, check=False)
        if cp.returncode != 0 or not cp.stdout.strip():
            return None
        fields = cp.stdout.decode("utf-8", errors="replace").strip().split("\t", 1)
        return {"commit": fields[0], "published_at_utc": fields[1] if len(fields) > 1 else None}

    def get_remote_json(self, relative_path: str, ref: str | None = None) -> dict | None:
        relative_path = _safe_relative(relative_path)
        if ref is None:
            if not self._remote_ref(self.branch):
                return None
            ref = self._fetch_ref(self.branch)
        return self._read_remote_json(ref, relative_path)

    def fetch_graph_bundle(self, target: str, destination: str | Path,
                           expected_campaign_identity: str | None = None) -> tuple[Path, dict]:
        """Download and verify one immutable graph directory from the branch."""
        target = _safe_relative(target)
        ref = self._fetch_ref(self.branch)
        worktree = Path(tempfile.mkdtemp(prefix="hs-git-fetch-"))
        worktree.rmdir()
        try:
            self._git("worktree", "add", "--detach", str(worktree), ref)
            source = worktree / target
            marker_path = source / "COMPLETED.json"
            if not marker_path.is_file():
                raise PublicationError(f"Published graph is missing its completion marker: {target}")
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if expected_campaign_identity and marker.get("campaign_identity_sha256") != expected_campaign_identity:
                raise PublicationError("Published graph belongs to a different campaign identity")
            verify_artifact_manifest(source, marker)
            out = Path(destination).resolve()
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(source, out)
            verify_artifact_manifest(out, marker)
            restore_chunked_files(out)
            return out, marker
        finally:
            self._git("worktree", "remove", "--force", str(worktree), check=False)
            self._git("worktree", "prune", check=False)

    def ensure_campaign_manifest(self, relative_path: str, document: dict) -> dict:
        relative_path = _safe_relative(relative_path)
        identity = document.get("campaign_identity_sha256")
        if not identity:
            raise ValueError("Campaign document must contain campaign_identity_sha256")
        with tempfile.TemporaryDirectory(prefix="hs-campaign-manifest-") as temp:
            staging = Path(temp)
            (staging / Path(relative_path).name).write_bytes(_json_bytes(document))
            return self._publish_payload(
                staging, relative_path, marker_name="", expected_identity=identity,
                identity_key="campaign_identity_sha256",
                message=f"experiment: initialize {relative_path}",
            )

    def publish_graph_bundle(self, bundle_dir: str | Path, target: str,
                             graph_identity_sha256: str) -> dict:
        target = _safe_relative(target)
        bundle = Path(bundle_dir).resolve()
        marker_path = bundle / "COMPLETED.json"
        if not marker_path.is_file():
            raise PublicationError("Staged graph bundle has no COMPLETED.json marker")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("graph_identity_sha256") != graph_identity_sha256:
            raise PublicationError("Staged completion marker has a different graph identity")
        verify_artifact_manifest(bundle, marker)
        result = self._publish_payload(
            bundle, target, marker_name="COMPLETED.json",
            expected_identity=graph_identity_sha256,
            identity_key="graph_identity_sha256",
            message=f"experiment: publish {target}",
        )
        result["remote_verification"] = self.verify_remote_graph(target, graph_identity_sha256)
        return result

    def revise_graph_bundle(self, bundle_dir, target, receipt_path, campaign_doc,
                            *, parent_commit, parent_tree, parent_receipt_blob):
        """Explicit compare-and-swap update of one verified G-Set graph + receipt.

        Ordinary publications remain immutable. Never replace a different parent,
        force push, or update unrelated paths. Git history retains prior generations.
        """
        target, receipt_path = _safe_relative(target), _safe_relative(receipt_path)
        expected_receipt, expected_target = gset_integration_paths(
            "gset", campaign_doc.get("campaign_id", "experiment006"), PurePosixPath(target).name)
        if (receipt_path, target) != (expected_receipt, expected_target):
            raise PublicationError("Graph revision is restricted to approved G-Set trial paths")
        bundle = Path(bundle_dir).resolve()
        marker = json.loads((bundle / "COMPLETED.json").read_text(encoding="utf-8"))
        if marker.get("campaign_id") not in ("experiment006", "experiment007") or marker.get("campaign_identity_sha256") != campaign_doc.get("campaign_identity_sha256"):
            raise PublicationError("Revision campaign/graph identity mismatch")
        if campaign_doc.get("extension", {}).get("parent_commit") != parent_commit:
            raise PublicationError("Revision lacks its exact parent commit")
        verify_artifact_manifest(bundle, marker)
        self._check_local_blob_sizes(bundle)
        if not re.fullmatch(r"[0-9a-f]{40,64}", parent_commit):
            raise PublicationError("Revision requires a full parent commit hash")
        if (self._git("rev-parse", f"{parent_commit}:{target}").stdout.decode().strip() != parent_tree
                or self._git("rev-parse", f"{parent_commit}:{receipt_path}").stdout.decode().strip() != parent_receipt_blob):
            raise PublicationError("Parent commit objects differ from the supplied revision baseline")
        old_marker = self._read_remote_json(parent_commit, f"{target}/COMPLETED.json")
        old_campaign = self._read_remote_json(parent_commit, receipt_path)
        extension = campaign_doc["extension"]
        if (not old_marker or not old_campaign or old_marker.get("verification_status") != "passed"
                or old_marker.get("graph_identity_sha256") != extension.get("parent_graph_identity_sha256")
                or old_campaign.get("campaign_identity_sha256") != extension.get("parent_campaign_identity_sha256")):
            raise PublicationError("Parent graph or campaign lineage mismatch")
        for key in ("benchmark", "graph_id", "graph_name", "raw_graph_sha256",
                    "canonical_graph_sha256", "factor_sha256", "seed_ids", "methods"):
            if old_marker.get(key) != marker.get(key):
                raise PublicationError(f"Revision changed frozen graph identity field {key}")
        for attempt in range(1, self.retries + 1):
            ref = self._fetch_ref(self.branch)
            base = self._git("rev-parse", ref).stdout.decode().strip()
            def object_id(path):
                return self._git("rev-parse", f"{base}:{path}").stdout.decode().strip()
            if (self._git("merge-base", "--is-ancestor", parent_commit, base, check=False).returncode != 0
                    or object_id(target) != parent_tree or object_id(receipt_path) != parent_receipt_blob):
                raise PublicationError("Graph or receipt changed since extension started; refusing stale overwrite")
            worktree = Path(tempfile.mkdtemp(prefix="hs-git-revision-"))
            worktree.rmdir()
            try:
                self._git("worktree", "add", "--detach", str(worktree), base)
                destination = worktree / target
                shutil.rmtree(destination)
                shutil.copytree(bundle, destination)
                atomic_json(worktree / receipt_path, campaign_doc)
                self._git("add", "--all", "--", target, receipt_path, cwd=worktree)
                # Check staged bytes against the intended graph manifest before push.
                for path in sorted(destination.rglob("*")):
                    if path.is_file():
                        rel = path.relative_to(worktree).as_posix()
                        staged = self._git("show", f":{rel}", cwd=worktree).stdout
                        if hashlib.sha256(staged).hexdigest() != sha256(path):
                            raise PublicationError(f"Git changed staged bytes: {rel}")
                self._git("config", "user.name", os.environ.get("HS_GIT_AUTHOR_NAME", "Hyperplane-Sweep Worker"), cwd=worktree)
                self._git("config", "user.email", os.environ.get("HS_GIT_AUTHOR_EMAIL", "hyperplane-sweep-worker@users.noreply.github.com"), cwd=worktree)
                self._git("commit", "--no-gpg-sign", "-m", f"experiment: extend {target}", cwd=worktree)
                commit = self._git("rev-parse", "HEAD", cwd=worktree).stdout.decode().strip()
                push = self._git("push", self.remote, f"HEAD:refs/heads/{self.branch}", cwd=worktree, check=False)
                if push.returncode == 0:
                    verified = self.verify_remote_graph(target, marker["graph_identity_sha256"])
                    if self.get_remote_json(receipt_path) != campaign_doc:
                        raise PublicationError("Published revision receipt does not match")
                    return {"status": "published", "commit": commit, "parent_commit": parent_commit,
                            "path": target, "remote_verification": verified}
                stderr = push.stderr.decode("utf-8", errors="replace").lower()
                if not any(term in stderr for term in ("non-fast-forward", "fetch first", "rejected")):
                    raise PublicationError("Revision push failed; check Git write permission")
            finally:
                self._git("worktree", "remove", "--force", str(worktree), check=False)
                self._git("worktree", "prune", check=False)
        raise PublicationError("Revision push retries exhausted")

    def verify_remote_graph(self, target: str, graph_identity_sha256: str) -> dict:
        """Fetch a committed graph bundle and verify every SHA-256 entry."""
        target = _safe_relative(target)
        ref = self._fetch_ref(self.branch)
        worktree = Path(tempfile.mkdtemp(prefix="hs-git-verify-"))
        worktree.rmdir()
        try:
            self._git("worktree", "add", "--detach", str(worktree), ref)
            folder = worktree / target
            marker_path = folder / "COMPLETED.json"
            if not marker_path.is_file():
                raise PublicationError(f"Remote graph completion marker is missing: {target}")
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("graph_identity_sha256") != graph_identity_sha256:
                raise PublicationError(f"Remote graph identity mismatch: {target}")
            manifest = verify_artifact_manifest(folder, marker)
            restore_chunked_files(folder)  # also validate each reconstructed original SHA-256
            return {"status": "passed", "artifact_count": manifest["artifact_count"],
                    "total_size_bytes": manifest["total_size_bytes"],
                    "commit": self._git("rev-parse", "HEAD", cwd=worktree).stdout.decode().strip()}
        finally:
            self._git("worktree", "remove", "--force", str(worktree), check=False)
            self._git("worktree", "prune", check=False)

    def _publish_payload(self, payload_dir: Path, target: str, *, marker_name: str,
                         expected_identity: str, identity_key: str, message: str) -> dict:
        target = _safe_relative(target)
        if marker_name:
            self._check_local_blob_sizes(payload_dir)
        last_error = None
        for attempt in range(1, self.retries + 1):
            base_ref = self._base_ref()
            remote_state = self._check_existing(base_ref, target, marker_name,
                                                expected_identity, identity_key)
            if remote_state == "same":
                return {"status": "already_published", "branch": self.branch,
                        "path": target, "attempts": attempt - 1}

            worktree = Path(tempfile.mkdtemp(prefix="hs-git-publish-"))
            worktree.rmdir()
            try:
                self._git("worktree", "add", "--detach", str(worktree), base_ref)
                destination = worktree / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                if marker_name:
                    if destination.exists():
                        raise PublicationError(f"Publication target already exists locally in remote tree: {target}")
                    shutil.copytree(payload_dir, destination)
                else:
                    if destination.exists():
                        existing = self._read_remote_json(base_ref, target)
                        if existing and existing.get(identity_key) == expected_identity:
                            return {"status": "already_published", "branch": self.branch,
                                    "path": target, "attempts": attempt - 1}
                        raise PublicationError(f"Campaign manifest path already exists with different identity: {target}")
                    shutil.copy2(next(payload_dir.iterdir()), destination)

                relative_paths = [p.relative_to(worktree).as_posix() for p in destination.rglob("*") if p.is_file()] if destination.is_dir() else [destination.relative_to(worktree).as_posix()]
                for rel in relative_paths:
                    attr = self._git("check-attr", "filter", "--", rel, cwd=worktree, check=False)
                    attr_text = attr.stdout.decode("utf-8", errors="replace").lower()
                    if "filter: lfs" in attr_text:
                        raise PublicationError(f"Git LFS is configured for {rel}; results must be ordinary Git blobs")
                self._git("add", "--all", "--", target, cwd=worktree)
                diff = self._git("diff", "--cached", "--quiet", check=False, cwd=worktree)
                if diff.returncode == 0:
                    raise PublicationError(f"No staged publication changes for {target}")
                self._git("config", "user.name", os.environ.get("HS_GIT_AUTHOR_NAME", "Hyperplane-Sweep Worker"), cwd=worktree)
                self._git("config", "user.email", os.environ.get("HS_GIT_AUTHOR_EMAIL", "hyperplane-sweep-worker@users.noreply.github.com"), cwd=worktree)
                self._git("commit", "--no-gpg-sign", "-m", message, cwd=worktree)

                # Keep the temporary worktree alive across retries. Six VMs may
                # push different graph directories at nearly the same time.
                for push_attempt in range(1, self.retries + 1):
                    local_commit = self._git("rev-parse", "HEAD", cwd=worktree).stdout.decode().strip()
                    push = self._git("push", self.remote, f"HEAD:refs/heads/{self.branch}", cwd=worktree, check=False)
                    if push.returncode == 0:
                        verify_ref = self._fetch_ref(self.branch)
                        state = self._check_existing(verify_ref, target, marker_name,
                                                     expected_identity, identity_key)
                        if state != "same":
                            raise PublicationError("Push returned success but the remote completion marker could not be verified")
                        return {"status": "published", "branch": self.branch, "path": target,
                                "commit": local_commit, "attempts": attempt,
                                "push_attempts": push_attempt}

                    last_error = push.stderr.decode("utf-8", errors="replace")[-2000:]
                    if not any(term in last_error.lower() for term in ("non-fast-forward", "fetch first", "rejected")):
                        raise PublicationError(
                            "GitHub push failed. Check repository write permission, branch protection and credential setup. "
                            f"Git reported: {last_error}"
                        )

                    # Refresh target branch. If another worker has already
                    # published this exact graph, accept its immutable result.
                    if not self._remote_ref(self.branch):
                        continue
                    refreshed = self._fetch_ref(self.branch)
                    state = self._check_existing(refreshed, target, marker_name,
                                                 expected_identity, identity_key)
                    if state == "same":
                        return {"status": "already_published", "branch": self.branch,
                                "path": target, "attempts": attempt,
                                "push_attempts": push_attempt}
                    rebase = self._git("rebase", refreshed, cwd=worktree, check=False)
                    if rebase.returncode != 0:
                        self._git("rebase", "--abort", cwd=worktree, check=False)
                        latest = self._fetch_ref(self.branch)
                        state = self._check_existing(latest, target, marker_name,
                                                     expected_identity, identity_key)
                        if state == "same":
                            return {"status": "already_published", "branch": self.branch,
                                    "path": target, "attempts": attempt,
                                    "push_attempts": push_attempt}
                        raise PublicationError(f"Concurrent publication conflict at {target}; refusing overwrite")
                raise PublicationError(f"GitHub push remained non-fast-forward after {self.retries} retries: {last_error}")
            finally:
                self._git("worktree", "remove", "--force", str(worktree), check=False)
                self._git("worktree", "prune", check=False)
        raise PublicationError(f"Could not publish {target} after {self.retries} attempts: {last_error}")

    def _check_local_blob_sizes(self, directory: Path) -> None:
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise PublicationError(f"Artifact bundles must not contain symlinks: {path}")
            if not path.is_file():
                continue
            size = path.stat().st_size
            if size > self.max_blob_bytes:
                raise PublicationError(
                    f"Artifact {path.name} is {size:,} bytes, above the configured "
                    f"{self.max_blob_bytes:,}-byte ordinary-Git limit. Reduce/split the artifact; Git LFS is disabled."
                )
            if size <= 256:
                prefix = path.read_bytes()[:128]
                if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise PublicationError(f"Git LFS pointer files are forbidden in published bundles: {path.name}")


def build_graph_bundle(local_campaign_dir: str | Path, graph_relative_dir: str,
                       destination: str | Path, *, campaign_id: str,
                       worker_id: str, worker_index: int, worker_count: int,
                       verification: dict, campaign_identity_sha256: str,
                       graph_identity_sha256: str | None = None,
                       worker_attempt_started_at_utc: str | None = None) -> dict:
    """Create a self-contained, compressed graph evidence bundle.

    Retain one final G-Set factor and compact method terminal receipts. Active
    checkpoint slots and duplicate trajectory arrays remain local.
    """
    import numpy as np

    local_root = Path(local_campaign_dir).resolve()
    graph_root = local_root / graph_relative_dir
    out = Path(destination).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    def copy_file(source: Path, relative: str):
        if source.is_file():
            target = out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    # Campaign-level provenance is copied into each graph package so a graph
    # remains interpretable if the rest of the VM or campaign directory is lost.
    for filename in ("protocol.yaml", "dataset_manifest.json", "dataset_registry.csv",
                     "hardware.json", "hardware_final.json", "environment.json",
                     "environment-lock.txt", "conda-explicit-lock.txt", "execution.json", "resource_usage.json",
                     "events.jsonl", "events.jsonl.sha256"):
        copy_file(local_root / filename, filename)
    for path in sorted(local_root.glob("execution-attempt*.json")):
        copy_file(path, path.name)
    for path in sorted(local_root.glob("resource_usage-attempt*.json")):
        copy_file(path, path.name)

    for filename in ("graph.json", "identity.json", "coverage.json", "backend_selection.json"):
        copy_file(graph_root / filename, filename)

    eva_summary_path = graph_root / "eva_summary.json"
    if eva_summary_path.exists():
        eva_summary = json.loads(eva_summary_path.read_text(encoding="utf-8"))
        eva_summary.pop("trace", None)  # full trace is stored losslessly in NPZ
        atomic_json(out / "eva_summary.json", eva_summary)
    copy_file(graph_root / "eva" / "trajectory.npz", "eva/trajectory.npz")
    factor_ref_path = graph_root / "factor_reference.json"
    if factor_ref_path.exists():
        factor_ref = json.loads(factor_ref_path.read_text(encoding="utf-8"))
        source_factor = factor_ref.pop("path", None)
        graph_doc = json.loads((graph_root / "graph.json").read_text(encoding="utf-8"))
        if graph_doc.get("benchmark") == "gset" and source_factor:
            source_path = graph_root / source_factor
            if sha256(source_path) != factor_ref["sha256"]:
                raise PublicationError("Final G-Set factor checksum mismatch")
            copy_file(source_path, "eva/factor.npy")
            factor_ref["path"] = "eva/factor.npy"
        atomic_json(out / "factor_reference.json", factor_ref)

    trajectory_publication_transforms = []
    for seed_dir in sorted(graph_root.glob("seed-*")):
        if not seed_dir.is_dir():
            continue
        copy_file(seed_dir / "seed.json", f"{seed_dir.name}/seed.json")
        copy_file(seed_dir / "initial_normal.npy", f"{seed_dir.name}/initial_normal.npy")
        copy_file(seed_dir / "initial_partition.bin", f"{seed_dir.name}/initial_partition.bin")
        for method_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
            receipt_path = method_dir / "receipt.json"
            trajectory_path = method_dir / "trajectory.npz"
            if trajectory_path.exists():
                # NumPy Unicode strings use four bytes per character. Store
                # 64-character SHA-256 traces as fixed-width ASCII bytes to
                # reduce Git blob size without losing any hash information.
                with np.load(trajectory_path, allow_pickle=False) as arrays:
                    published_arrays = {}
                    for key in arrays.files:
                        value = arrays[key]
                        if value.dtype.kind == "U":
                            value = np.char.encode(value, "ascii")
                        published_arrays[key] = value
                target = out / seed_dir.name / method_dir.name / "trajectory.npz"
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, **published_arrays)
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                local_trajectory_sha = receipt.get("trajectory_sha256")
                receipt["local_trajectory_sha256"] = local_trajectory_sha
                if trajectory_path.exists():
                    receipt["trajectory_sha256"] = sha256(target)
                receipt["published_hash_encoding"] = "fixed_width_ascii_bytes"
                atomic_json(out / seed_dir.name / method_dir.name / "receipt.json", receipt)
                trajectory_publication_transforms.append({
                    "seed_id": int(seed_dir.name.split("-", 1)[1]),
                    "method": method_dir.name,
                    "local_trajectory_sha256": local_trajectory_sha,
                    "published_trajectory_sha256": receipt.get("trajectory_sha256"),
                    "encoding": receipt["published_hash_encoding"],
                })

    verification_doc = dict(verification)
    verification_doc["publication_transforms"] = {
        "hash_arrays": "fixed_width_ascii_bytes",
        "trajectory_count": len(trajectory_publication_transforms),
        "trajectories": trajectory_publication_transforms,
        "note": "Scientific trace values and SHA-256 strings are preserved; Unicode SHA-256 arrays are re-encoded as fixed-width ASCII bytes for smaller ordinary-Git blobs. local and published NPZ hashes are both retained in each receipt.",
    }
    atomic_json(out / "verification.json", verification_doc)
    copy_file(local_root / "reports" / "trajectories.csv", "reports/trajectories.csv")
    copy_file(local_root / "reports" / "graph_method_summary.csv", "reports/graph_method_summary.csv")

    # Aggregate the graph lifecycle separately from algorithm wall time.
    # Graph calendar time spans the earliest EVA/rounding start to the last
    # method finish, including any VM shutdown/resume downtime.
    eva_state = json.loads((out / "eva_summary.json").read_text(encoding="utf-8"))
    hardware_start = json.loads((out / "hardware.json").read_text(encoding="utf-8"))
    hardware_finish_path = out / "hardware_final.json"
    hardware_finish = json.loads(hardware_finish_path.read_text(encoding="utf-8")) if hardware_finish_path.is_file() else {}
    clock_start = hardware_start.get("clock", {})
    clock_finish = hardware_finish.get("clock", {})
    lifecycle_starts = [eva_state.get("first_started_at_utc"), worker_attempt_started_at_utc]
    lifecycle_finishes = [eva_state.get("finished_at_utc")]
    rounding_wall_ns = rounding_cpu_ns = rounding_active_wall_ns = 0
    rounding_checkpoint_io_ns = 0
    rounding_warmup_wall_ns = 0
    rounding_calendar_seconds = 0.0
    rounding_count = 0
    for seed_dir in sorted(out.glob("seed-*")):
        for method_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
            receipt_path = method_dir / "receipt.json"
            if not receipt_path.is_file():
                continue
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            lifecycle_starts.append(receipt.get("first_started_at_utc"))
            lifecycle_finishes.append(receipt.get("finished_at_utc"))
            rounding_wall_ns += int(receipt.get("algorithm_wall_ns", 0))
            rounding_cpu_ns += int(receipt.get("algorithm_cpu_ns", 0))
            rounding_active_wall_ns += int(receipt.get("active_wall_ns_excluding_resume_downtime", 0))
            rounding_checkpoint_io_ns += int(receipt.get("checkpoint_io_wall_ns", 0))
            rounding_warmup_wall_ns += int(receipt.get("warmup_wall_ns", 0))
            rounding_calendar_seconds += float(receipt.get("calendar_elapsed_seconds", 0.0))
            rounding_count += 1
    from datetime import datetime
    valid_starts = [x for x in lifecycle_starts if x]
    valid_finishes = [x for x in lifecycle_finishes if x]
    graph_started = min(valid_starts, key=lambda x: datetime.fromisoformat(x)) if valid_starts else None
    graph_finished = max(valid_finishes, key=lambda x: datetime.fromisoformat(x)) if valid_finishes else None
    graph_calendar = ((datetime.fromisoformat(graph_finished) - datetime.fromisoformat(graph_started)).total_seconds()
                      if graph_started and graph_finished else None)
    eva_wall_ns = int(eva_state.get("algorithm_wall_ns", 0))
    eva_cpu_ns = int(eva_state.get("algorithm_cpu_ns", 0))
    graph_execution = {
        "graph_started_at_utc": graph_started,
        "worker_attempt_started_at_utc": worker_attempt_started_at_utc,
        "graph_finished_at_utc": graph_finished,
        "clock_sync_status_at_start": clock_start.get("ntp_sync_status", "unknown"),
        "clock_sync_source_at_start": clock_start.get("ntp_source"),
        "clock_sync_status_at_finish": clock_finish.get("ntp_sync_status", "unknown"),
        "clock_sync_source_at_finish": clock_finish.get("ntp_source"),
        "graph_calendar_elapsed_seconds_including_resume_downtime": graph_calendar,
        "eva_algorithm_wall_ns": eva_wall_ns,
        "eva_algorithm_cpu_ns": eva_cpu_ns,
        "eva_setup_wall_ns": int(eva_state.get("setup_wall_ns_total", 0)),
        "eva_checkpoint_io_wall_ns": int(eva_state.get("checkpoint_io_wall_ns", 0)),
        "rounding_algorithm_wall_ns": rounding_wall_ns,
        "rounding_algorithm_cpu_ns": rounding_cpu_ns,
        "total_algorithm_wall_ns_sum_of_serial_phases": eva_wall_ns + rounding_wall_ns,
        "total_algorithm_cpu_ns_sum_of_serial_phases": eva_cpu_ns + rounding_cpu_ns,
        "rounding_active_wall_ns_excluding_resume_downtime": rounding_active_wall_ns,
        "rounding_checkpoint_io_wall_ns": rounding_checkpoint_io_ns,
        "rounding_warmup_wall_ns": rounding_warmup_wall_ns,
        "total_active_wall_ns_excluding_resume_downtime": (
            eva_wall_ns + int(eva_state.get("setup_wall_ns_total", 0))
            + int(eva_state.get("checkpoint_io_wall_ns", 0)) + rounding_active_wall_ns
            + rounding_checkpoint_io_ns + rounding_warmup_wall_ns
        ),
        "sum_of_individual_rounding_calendar_seconds": rounding_calendar_seconds,
        "rounding_trajectory_count": rounding_count,
        "timing_semantics": "algorithm wall/CPU sums serial EVA and rounding phases; graph calendar is earliest start to latest finish and includes shutdown/resume downtime; individual trajectory calendar durations must not be summed as graph wall time",
    }
    atomic_json(out / "graph_execution.json", graph_execution)
    atomic_json(out / "worker.json", {
        "worker_id": worker_id, "worker_index": int(worker_index),
        "worker_count": int(worker_count), "campaign_id": campaign_id,
        "worker_attempt_started_at_utc": worker_attempt_started_at_utc,
        "bundle_staged_at_utc": datetime.now(timezone.utc).isoformat(),
    })

    # Split any oversized trace/artifact into checksummed ordinary-Git chunks.
    chunk_large_files(out)

    # Manifest excludes itself and COMPLETED.json to avoid self-reference.
    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in ("artifact_manifest.json", "COMPLETED.json"):
            entries.append({"path": path.relative_to(out).as_posix(),
                            "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    artifact_manifest = {
        "schema_version": 1, "algorithm": "SHA-256",
        "artifact_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "artifacts": entries,
        "excluded": ["non-G-Set EVA factor arrays", "EVA working/checkpoint arrays",
                     "rounding checkpoint slots (compact terminal state is in receipt.json)"],
    }
    atomic_json(out / "artifact_manifest.json", artifact_manifest)
    manifest_sha = sha256(out / "artifact_manifest.json")
    graph = json.loads((out / "graph.json").read_text(encoding="utf-8"))
    identity = json.loads((out / "identity.json").read_text(encoding="utf-8"))
    completion = {
        "schema_version": 1, "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_id": campaign_id,
        "campaign_identity_sha256": campaign_identity_sha256,
        "benchmark": graph.get("benchmark"), "graph_id": graph.get("graph_id"),
        "graph_name": graph.get("graph_name"),
        "raw_graph_sha256": graph.get("raw_graph_sha256"),
        "canonical_graph_sha256": graph.get("canonical_graph_sha256"),
        "protocol_sha256": identity.get("protocol_sha256"),
        "source_sha256": identity.get("source_sha256"),
        "factor_sha256": json.loads((out / "factor_reference.json").read_text()).get("sha256") if (out / "factor_reference.json").exists() else None,
        "seed_ids": identity.get("seed_ids"), "methods": ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"],
        "verification_status": verification.get("status"),
        "selected_backend": identity.get("eva", {}).get("backend"),
        "hardware_fingerprint": identity.get("hardware_fingerprint"),
        "graph_started_at_utc": graph_execution["graph_started_at_utc"],
        "worker_attempt_started_at_utc": worker_attempt_started_at_utc,
        "graph_finished_at_utc": graph_execution["graph_finished_at_utc"],
        "clock_sync_status_at_start": graph_execution["clock_sync_status_at_start"],
        "clock_sync_status_at_finish": graph_execution["clock_sync_status_at_finish"],
        "graph_calendar_elapsed_seconds_including_resume_downtime": graph_execution["graph_calendar_elapsed_seconds_including_resume_downtime"],
        "total_algorithm_wall_ns_sum_of_serial_phases": graph_execution["total_algorithm_wall_ns_sum_of_serial_phases"],
        "total_active_wall_ns_excluding_resume_downtime": graph_execution["total_active_wall_ns_excluding_resume_downtime"],
        "artifact_manifest_sha256": manifest_sha,
        "artifact_count": len(entries), "total_size_bytes": artifact_manifest["total_size_bytes"],
    }
    if graph_identity_sha256 is None:
        canonical = json.dumps({k: completion[k] for k in (
            "campaign_id", "benchmark", "graph_id", "graph_name", "raw_graph_sha256",
            "canonical_graph_sha256", "protocol_sha256", "source_sha256",
            "seed_ids", "methods")}, sort_keys=True, separators=(",", ":")).encode()
        graph_identity_sha256 = hashlib.sha256(canonical).hexdigest()
    completion["graph_identity_sha256"] = graph_identity_sha256
    atomic_json(out / "COMPLETED.json", completion)
    verify_artifact_manifest(out, completion)
    return completion


def make_graph_identity(campaign_identity_sha256: str, benchmark: str, graph_id: int,
                        graph_name: str, raw_graph_sha256: str | None,
                        canonical_graph_sha256: str, protocol_sha256: str,
                        seed_ids: list[int], master_seed: int, methods: list[str]) -> str:
    """Stable identity of a graph experiment, independent of the worker machine."""
    payload = {
        "campaign_identity_sha256": campaign_identity_sha256,
        "benchmark": benchmark, "graph_id": int(graph_id), "graph_name": graph_name,
        "raw_graph_sha256": raw_graph_sha256,
        "canonical_graph_sha256": canonical_graph_sha256,
        "protocol_sha256": protocol_sha256, "seed_ids": [int(x) for x in seed_ids],
        "master_seed": int(master_seed), "methods": list(methods),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_artifact_manifest(directory: str | Path, completion: dict | None = None) -> dict:
    root = Path(directory)
    manifest_path = root / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise PublicationError("Published graph bundle is missing artifact_manifest.json")
    if completion and completion.get("artifact_manifest_sha256") != sha256(manifest_path):
        raise PublicationError("Published artifact manifest checksum differs from COMPLETED.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts", [])
    if len(entries) != int(manifest.get("artifact_count", -1)):
        raise PublicationError("Artifact manifest count is inconsistent")
    total = 0
    listed_paths = {_safe_relative(entry["path"]) for entry in entries}
    if len(listed_paths) != len(entries):
        raise PublicationError("Artifact manifest contains duplicate paths")
    declared_reassembled_paths = set()
    for entry in entries:
        relative = _safe_relative(entry["path"])
        path = root / relative
        if path.is_symlink():
            raise PublicationError(f"Published artifacts must not be symlinks: {relative}")
        if not path.is_file():
            raise PublicationError(f"Published artifact is missing: {relative}")
        size = path.stat().st_size
        if size != int(entry["size_bytes"]) or sha256(path) != entry["sha256"]:
            raise PublicationError(f"Published artifact checksum/size mismatch: {relative}")
        total += size
        if relative.endswith(".chunks.json"):
            chunk_doc = json.loads(path.read_text(encoding="utf-8"))
            original = _safe_relative(chunk_doc.get("original_path", ""))
            if original in listed_paths:
                raise PublicationError(f"Chunked original path is also listed as a stored artifact: {original}")
            declared_reassembled_paths.add(original)
    if total != int(manifest.get("total_size_bytes", -1)):
        raise PublicationError("Artifact manifest total size is inconsistent")
    if completion and completion.get("artifact_count") is not None and int(completion["artifact_count"]) != len(entries):
        raise PublicationError("COMPLETED.json artifact count differs from artifact manifest")
    if completion and completion.get("total_size_bytes") is not None and int(completion["total_size_bytes"]) != total:
        raise PublicationError("COMPLETED.json total size differs from artifact manifest")
    if completion and completion.get("verification_status") != "passed":
        raise PublicationError("A graph bundle cannot be published without passing local verification")
    required_paths = set(listed_paths) | {"artifact_manifest.json"}
    if completion is not None:
        required_paths.add("COMPLETED.json")
    symlinks = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_symlink()]
    if symlinks:
        raise PublicationError(f"Bundle contains symlinks: {sorted(symlinks)}")
    actual_paths = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    missing_paths = required_paths - actual_paths
    unexpected_paths = actual_paths - required_paths - declared_reassembled_paths
    if missing_paths:
        raise PublicationError(f"Bundle is missing files required by its manifest: {sorted(missing_paths)}")
    if unexpected_paths:
        raise PublicationError(f"Bundle contains unmanifested files: {sorted(unexpected_paths)}")
    return manifest
