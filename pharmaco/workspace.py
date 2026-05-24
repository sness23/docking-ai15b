"""The run workspace: a directory plus a JSON manifest shared by all stages."""

import json
import logging
import os
import urllib.error
import urllib.request

log = logging.getLogger("pharmaco")

MANIFEST_NAME = "manifest.json"


class Workspace:
    """A run directory holding stage artifacts and a ``manifest.json``.

    Each stage reads what it needs from ``manifest`` and writes its results
    back under a key named after the stage. The manifest is persisted after
    every stage so a run is fully inspectable and restartable.
    """

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.manifest = {}

    # -- directory layout ------------------------------------------------
    @property
    def structures_dir(self):
        return self._subdir("structures")

    @property
    def aligned_dir(self):
        return self._subdir("aligned")

    @property
    def ligands_dir(self):
        return self._subdir("ligands")

    @property
    def output_dir(self):
        return self._subdir("output")

    def _subdir(self, name):
        d = os.path.join(self.path, name)
        os.makedirs(d, exist_ok=True)
        return d

    # -- manifest --------------------------------------------------------
    @property
    def _manifest_path(self):
        return os.path.join(self.path, MANIFEST_NAME)

    def create(self):
        os.makedirs(self.path, exist_ok=True)
        self.save()
        return self

    def load(self):
        if not os.path.exists(self._manifest_path):
            raise FileNotFoundError(
                f"No manifest in {self.path} — run an earlier stage first "
                f"(e.g. `pharmaco query`)."
            )
        with open(self._manifest_path) as fh:
            self.manifest = json.load(fh)
        return self

    def save(self):
        os.makedirs(self.path, exist_ok=True)
        with open(self._manifest_path, "w") as fh:
            json.dump(self.manifest, fh, indent=2, sort_keys=True)
        return self

    def get(self, stage, default=None):
        return self.manifest.get(stage, default)

    def require(self, stage):
        if stage not in self.manifest:
            raise RuntimeError(
                f"Stage '{stage}' has not run yet in {self.path}."
            )
        return self.manifest[stage]

    def set(self, stage, data):
        self.manifest[stage] = data
        self.save()
        return data


def http_get(url, timeout=30):
    """GET ``url`` and return the response body as ``bytes``, or ``None``."""
    req = urllib.request.Request(url, headers={"User-Agent": "pharmaco/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        log.warning("HTTP GET failed for %s: %s", url, exc)
        return None


def http_get_json(url, timeout=30):
    """GET ``url`` and parse the response as JSON, or return ``None``."""
    body = http_get(url, timeout=timeout)
    if body is None:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        log.warning("Bad JSON from %s: %s", url, exc)
        return None
