"""registry.py -- the released models (models.json) and where their weights come from.

models.json, shipped inside the package, has one entry per released model. A model is
picked by dataset ("fafb" or "banc"), domain ("soma" or "cell") and version; "latest"
means the newest release date among the entries whose role is "production" (cross-
validation fold models are listed for the regression test but are never a default).

Schema 2 (dcvdetect 2.0). An entry serves either one dataset ("dataset": "fafb", the v2
models) or several ("datasets": ["fafb", "banc"], joint_fafb_banc_v1). A several-dataset
entry keeps what differs by dataset under "per_dataset": {"fafb": {threshold, voxel_size_nm,
input, metrics, ...}, ...}. select_model() always returns a RESOLVED entry: a copy with
"dataset" set to the dataset asked for and that dataset's "per_dataset" values in place, so
code reading entry["threshold"] or entry["voxel_size_nm"] works for both kinds. Schema-1
entries (one dataset) read unchanged.

Weights are found in this order, and the first that exists is used:
  1. an explicit path given by the caller (weights=...);
  2. $DCVDETECT_WEIGHTS/<filename>, a directory you fill yourself (offline machines);
  3. ~/.cache/dcvdetect/<filename> (or $DCVDETECT_CACHE), filled by a previous download;
  4. a download from the GitHub release named in the entry. The repository is public, so
     the download works anonymously; a token ($GITHUB_TOKEN / $GH_TOKEN or `gh auth token`)
     is optional, is sent when there is one, and only raises GitHub's API rate limit.
Every file's sha256 is checked against the registry before it is used.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from importlib import resources
from pathlib import Path

from ._warnings import warn

RELEASE_REPO = "htem/dcvdetect"


def load_registry():
    """The registry shipped with this version of dcvdetect.

    Returns
    -------
    dict with "models": a list of entries (see README "Models and versions").

    Example
    -------
    >>> [m["name"] for m in load_registry()["models"]][:2]
    ['joint_fafb_banc_v1', 'dcv-fafb-v2']
    """
    text = resources.files("dcvdetect").joinpath("models.json").read_text()
    return json.loads(text)


def entry_datasets(entry):
    """The datasets a registry entry serves, e.g. ['fafb', 'banc'] or ['fafb']."""
    if entry.get("datasets"):
        return list(entry["datasets"])
    return [entry["dataset"]] if entry.get("dataset") is not None else []


def resolve_entry(entry, dataset=None):
    """A copy of a registry entry for one dataset: "dataset" set and its per_dataset values in place.

    A one-dataset entry is returned as a copy (dataset is not checked, as before 2.0). A
    several-dataset entry needs dataset.

    Example
    -------
    >>> resolve_entry(load_registry()["models"][0], "banc")["threshold"]
    0.6
    """
    import copy

    resolved = copy.deepcopy(entry)
    per_dataset = resolved.pop("per_dataset", None)
    if not per_dataset:
        return resolved
    datasets = entry_datasets(entry)
    if dataset is None:
        raise ValueError(f"{entry['name']} serves {' and '.join(datasets)}: pass dataset= one of {datasets}")
    if dataset not in per_dataset:
        raise ValueError(f"{entry['name']} serves {datasets}, not {dataset!r}")
    resolved.update(copy.deepcopy(per_dataset[dataset]))
    resolved["dataset"] = dataset
    resolved["datasets"] = datasets
    return resolved


def list_models(include_cv_folds=False, include_third_party=False):
    """The released models, one dict (registry entry, as stored) each.

    Parameters
    ----------
    include_cv_folds : also list the cross-validation fold models (for tests, never defaults)
    include_third_party : also list third-party models (VesiclePy), never defaults

    Returns
    -------
    list of registry entries, newest first (then by dataset). A several-dataset entry is listed
    once, unresolved: its thresholds and metrics are under "per_dataset".

    Example
    -------
    >>> [(m["name"], m["version"]) for m in list_models()]
    [('joint_fafb_banc_v1', '1.0.0'), ('dcv-fafb-v2', '2.0.0'), ('dcv-banc-v2', '2.0.0')]
    """
    entries = load_registry()["models"]
    keep = (
        {"production"}
        | ({"cross_validation_fold"} if include_cv_folds else set())
        | ({"third_party"} if include_third_party else set())
    )
    entries = [e for e in entries if e.get("role", "production") in keep]
    return sorted(entries, key=lambda e: (e["release_date"], entry_datasets(e)), reverse=True)


def _version_key(version):
    return tuple(int(part) for part in str(version).split("."))


def select_model(dataset=None, domain="soma", version="latest", name=None):
    """The registry entry for (dataset, domain, version), or for an exact name, resolved for the dataset.

    Parameters
    ----------
    dataset : 'banc' or 'fafb'. With name, it picks the dataset of a model that serves several
        (required then); a one-dataset model named by name ignores it.
    domain : 'soma' or 'cell'
    version : 'latest' (the newest production model for that dataset and domain whose weights are
        released; a newer model with pending weights is skipped with a warning) or a version
    name : an exact model name instead (returned even when its weights are pending: loading it
        then needs weights= a local file)

    Returns
    -------
    dict, the resolved registry entry (see resolve_entry; no weights are loaded).

    Example
    -------
    >>> select_model("fafb")["name"], select_model("fafb")["threshold"]
    ('joint_fafb_banc_v1', 0.4)
    >>> select_model(name="dcv-fafb-v2")["threshold"]
    0.8
    """
    entries = load_registry()["models"]
    if name is not None:
        hits = [e for e in entries if e["name"] == name]
        if not hits:
            raise KeyError(f"no model named {name!r}; known: {[e['name'] for e in entries]}")
        return resolve_entry(hits[0], dataset)
    if dataset not in ("fafb", "banc"):
        raise ValueError(f"dataset must be 'fafb' or 'banc', not {dataset!r}")
    if domain not in ("soma", "cell"):
        raise ValueError(f"domain must be 'soma' or 'cell', not {domain!r}")
    candidates = [
        e
        for e in entries
        if dataset in entry_datasets(e)
        and domain in e["domains"]
        and e.get("role", "production") == "production"
    ]
    if not candidates:
        raise KeyError(f"no released model for dataset={dataset} domain={domain}")
    if version == "latest":
        newest = max(candidates, key=_release_key)
        released = [e for e in candidates if not weights_pending(e)]
        if weights_pending(newest) and released:
            chosen = max(released, key=_release_key)
            _warn_pending_once(newest, chosen)
            return resolve_entry(chosen, dataset)
        return resolve_entry(newest, dataset)
    hits = [e for e in candidates if str(e["version"]) == str(version)]
    if not hits:
        raise KeyError(
            f"no {dataset}/{domain} model with version {version}; "
            f"available: {[(e['name'], e['version']) for e in candidates]}"
        )
    return resolve_entry(hits[0], dataset)


def weights_pending(entry):
    """True when a registry entry's weights are not released yet (no sha256 in the registry)."""
    return entry.get("weights", {}).get("sha256") is None


def _release_key(entry):
    return (entry["release_date"], _version_key(entry["version"]))


_WARNED_PENDING: set = set()


def _warn_pending_once(pending, chosen):
    """Say once per session that the newest model is skipped because its weights are pending."""
    key = (pending["name"], chosen["name"])
    if key in _WARNED_PENDING:
        return
    _WARNED_PENDING.add(key)
    warn(
        f"the newest model, {pending['name']}, is not released yet (its weights are pending), so the "
        f"newest released one is used: {chosen['name']}. To use {pending['name']} with a local weights "
        f"file, load it by name: load_model(name={pending['name']!r}, dataset=..., weights=...)"
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_dir():
    return Path(os.environ.get("DCVDETECT_CACHE", Path.home() / ".cache" / "dcvdetect"))


def _github_token():
    """A GitHub token from the environment or the gh CLI, or None."""
    for key in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(key):
            return os.environ[key]
    try:
        result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=20)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _download_release_asset(entry, destination):
    """Download one release asset to destination through the GitHub API, with a token if there is one."""
    weights = entry["weights"]
    repo, tag, filename = weights.get("repo", RELEASE_REPO), weights["release_tag"], weights["filename"]
    token = _github_token()
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "dcvdetect"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        warn(
            "no GitHub token found ($GITHUB_TOKEN, $GH_TOKEN or `gh auth token`); downloading "
            "anonymously, which works for this public repository but shares GitHub's lower "
            "rate limit for unauthenticated API requests"
        )
    # find the asset id of this file in the release, then fetch it as a binary stream
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=headers
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    assets = [a for a in release.get("assets", []) if a["name"] == filename]
    if not assets:
        raise FileNotFoundError(f"release {tag} of {repo} has no asset {filename}")
    asset_headers = dict(headers, Accept="application/octet-stream")
    request = urllib.request.Request(assets[0]["url"], headers=asset_headers)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        with urllib.request.urlopen(request, timeout=600) as response:
            shutil.copyfileobj(response, tmp)
        tmp_path = Path(tmp.name)
    tmp_path.replace(destination)


def resolve_weights(entry, weights=None, download=True):
    """Path to a verified weights file for a registry entry (see the module docstring)."""
    expected = entry["weights"]["sha256"]
    if weights is not None and not Path(weights).exists():
        raise FileNotFoundError(f"weights file {weights} does not exist")
    if expected is None:
        pending = entry["weights"].get("pending", "its weights are not released yet")
        if weights is not None:
            warn(f"{entry['name']}: {pending}; using {weights} unchecked because you asked for this file")
            return Path(weights)
        raise FileNotFoundError(
            f"the weights of {entry['name']} are not released yet ({pending}). Use a released model "
            "instead, e.g. load_model(name='dcv-banc-v2'), or pass weights= a local file"
        )
    filename = entry["weights"]["filename"]
    candidates = []
    if weights is not None:
        candidates.append(("explicit path", Path(weights)))
    if os.environ.get("DCVDETECT_WEIGHTS"):
        candidates.append(("$DCVDETECT_WEIGHTS", Path(os.environ["DCVDETECT_WEIGHTS"]) / filename))
    cached = cache_dir() / filename
    candidates.append(("cache", cached))

    for label, path in candidates:
        if not path.exists():
            if label == "explicit path":
                raise FileNotFoundError(f"weights file {path} does not exist")
            continue
        actual = sha256_file(path)
        if actual == expected:
            return path
        message = (
            f"{label} {path} has sha256 {actual[:12]}..., but the registry expects "
            f"{expected[:12]}... for {entry['name']}"
        )
        if label == "explicit path":
            # an explicit file is the user's choice (e.g. a fine-tuned model): use it, loudly
            warn(message + "; using it anyway because you asked for this file")
            return path
        warn(message + "; ignoring it")

    if not download:
        raise FileNotFoundError(f"weights {filename} not found locally and download=False")
    _download_release_asset(entry, cached)
    actual = sha256_file(cached)
    if actual != expected:
        cached.unlink()
        raise RuntimeError(f"downloaded {filename} has sha256 {actual}, expected {expected}")
    return cached
