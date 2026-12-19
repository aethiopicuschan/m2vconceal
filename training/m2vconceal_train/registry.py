"""Registry of the recordings used for training and evaluation.

A recording is identified by ``rec_id``, the 12-digit date-time prefix of its
file name. The registry holds only metadata; the recordings themselves live
under ``DATA/rec`` (or ``DATA/rec-real``, or a path of their own, for the
real-damage recordings used for visual checks only).

The recordings are private, so the registry is not part of the repository:
it is read from ``DATA/registry.json`` (``registry_path()``), whose format
the "Registry" section of training/README.md describes. It lists the
broadcasters by original_network_id, the recordings, the evaluation folds as
declarative selectors and the definition of the threshold study. ``load``
reads and checks a file, ``current`` returns the registry in use (loaded
lazily and cached), and ``using`` installs another one for a block, which
the self-tests do with ``synthetic()``, a fictional registry.

Run ``python -m m2vconceal_train.registry`` to list the recordings, whether
their files are present, and the fold assignment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import common

# REGISTRY_FILE is the name of the registry file in the data directory.
REGISTRY_FILE = "registry.json"
# FORMAT is the value of "format" in a registry file.
FORMAT = "m2vconceal registry 1"
# RESERVED_FOLDS are fold names that a registry must not define ("all" trains on every recording).
RESERVED_FOLDS = ("all",)

# Recording roles.
ROLE_CLEAN = "clean"  # the recorder reported no drop
ROLE_SLIGHT = "slight"  # a few small drops (0.003-0.006% of video packets)
ROLE_REAL = "real"  # heavily damaged; visual checks only, never labelled

ROLES = (ROLE_CLEAN, ROLE_SLIGHT, ROLE_REAL)
TRAINING_ROLES = (ROLE_CLEAN, ROLE_SLIGHT)

# Number of injected realisations per recording (k = 0 .. REALISATIONS-1).
REALISATIONS = 2

# REC_ID matches a rec_id: 12 digits (date and time, YYYYMMDDhhmm).
REC_ID = re.compile(r"[0-9]{12}")
# NAME matches a fold name or a series tag (they appear in file names).
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class RegistryError(ValueError):
    """RegistryError reports a registry file that is missing or does not follow the format."""


@dataclass(frozen=True)
class Recording:
    """Recording is one registered recording."""

    # rec_id is the 12-digit date-time prefix of the file name.
    rec_id: str
    # series is a short ASCII tag of the programme series.
    series: str
    # network is the original_network_id of the broadcaster.
    network: int
    # role is one of ROLE_CLEAN, ROLE_SLIGHT, ROLE_REAL.
    role: str
    # location is the directory under DATA holding the file ("rec" or
    # "rec-real"), or an absolute path to the file itself.
    location: str = "rec"

    @property
    def network_name(self) -> str:
        """network_name returns the human-readable broadcaster name."""
        return network_name(self.network)

    @property
    def glob(self) -> str:
        """glob returns the file-name pattern of the recording."""
        return f"{self.rec_id}*.ts"

    def path(self, data: Path | None = None) -> Path | None:
        """path returns the recording file, or None if it is not present.

        A rec_id must match exactly one file; several matches are an error
        because the pipeline must never guess which file it labels.
        """
        if self.location.startswith("/") or self.location.startswith("~"):
            p = Path(self.location).expanduser()
            return p if p.exists() else None
        root = (data or common.data_dir()) / self.location
        matches = sorted(root.glob(self.glob))
        if not matches:
            return None
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise RuntimeError(f"rec_id {self.rec_id} matches several files: {names}")
        return matches[0]


@dataclass(frozen=True)
class Selector:
    """Selector selects the recordings of a series, optionally only those of one network."""

    # series is the series tag.
    series: str
    # network is the original_network_id, or None for every network.
    network: int | None = None

    def matches(self, r: Recording) -> bool:
        """matches reports whether r is selected."""
        return r.series == self.series and (self.network is None or r.network == self.network)


def _any(selectors: tuple[Selector, ...], r: Recording) -> bool:
    """_any reports whether any selector selects r."""
    return any(s.matches(r) for s in selectors)


@dataclass(frozen=True)
class Fold:
    """Fold is an evaluation fold.

    Its test recordings are the training recordings that a test selector
    selects; it trains on the training recordings that neither a test nor
    an exclude selector selects (exclude keeps related content, such as
    the held-out series on other networks, out of training).
    """

    # name names the fold in options and file names.
    name: str
    # test select the test recordings.
    test: tuple[Selector, ...]
    # exclude select recordings kept out of training in addition to the test recordings.
    exclude: tuple[Selector, ...] = ()
    # primary is the rec_id reported separately by evaluate.py, or None.
    primary: str | None = None


@dataclass(frozen=True)
class Study:
    """Study defines the recordings of the blind threshold study (viz.py threshold-sheets)."""

    # fold is the fold whose training recordings the study draws from.
    fold: str
    # exclude select training recordings of that fold left out of the study.
    exclude: tuple[Selector, ...] = ()


@dataclass(frozen=True)
class Registry:
    """Registry is the content of a registry file."""

    # networks maps original_network_id to the broadcaster name.
    networks: dict[int, str]
    # recordings are the registered recordings in file order.
    recordings: tuple[Recording, ...]
    # folds are the evaluation folds in file order; the first is the default.
    folds: tuple[Fold, ...]
    # study defines the threshold study, or None.
    study: Study | None = None
    # source is where the registry came from (for messages).
    source: str = "<registry>"

    def training(self) -> list[Recording]:
        """training returns the recordings that get labels (clean and slight)."""
        return [r for r in self.recordings if r.role in TRAINING_ROLES]

    def fold(self, name: str) -> Fold:
        """fold returns the fold of the given name; it raises KeyError for an unknown one."""
        for f in self.folds:
            if f.name == name:
                return f
        raise KeyError(f"unknown fold {name!r} (the registry {self.source} has {[f.name for f in self.folds]})")

    def fold_test(self, name: str) -> list[Recording]:
        """fold_test returns the test recordings of a fold."""
        f = self.fold(name)
        return [r for r in self.training() if _any(f.test, r)]

    def fold_train(self, name: str) -> list[Recording]:
        """fold_train returns the training recordings of a fold."""
        f = self.fold(name)
        return [r for r in self.training() if not _any(f.test, r) and not _any(f.exclude, r)]

    def study_recordings(self) -> list[Recording]:
        """study_recordings returns the recordings of the threshold study."""
        if self.study is None:
            raise RegistryError(f"{self.source}: no threshold study defined")
        return [r for r in self.fold_train(self.study.fold) if not _any(self.study.exclude, r)]

    def private_names(self) -> list[str]:
        """private_names returns the names that must never be published: series, folds, networks and their IDs."""
        names = {r.series for r in self.recordings} | {f.name for f in self.folds}
        names |= set(self.networks.values()) | {str(n) for n in self.networks}
        names |= {str(r.network) for r in self.recordings}
        return sorted(names)


# --- parsing ------------------------------------------------------------------------


def _fail(source: str, msg: str) -> RegistryError:
    """_fail returns the error of a registry that does not follow the format."""
    return RegistryError(f"registry {source}: {msg}")


def _object(source: str, where: str, v: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    """_object checks that v is an object with the required keys and no keys outside required and optional."""
    if not isinstance(v, dict):
        raise _fail(source, f"{where} is not an object")
    missing = [k for k in required if k not in v]
    if missing:
        raise _fail(source, f"{where} lacks {missing}")
    unknown = sorted(set(v) - set(required) - set(optional))
    if unknown:
        raise _fail(source, f"{where} has unknown keys {unknown}")
    return v


def _network_id(source: str, where: str, v: Any) -> int:
    """_network_id checks an original_network_id (an integer of 16 bits)."""
    if type(v) is not int or not 0 <= v <= 0xFFFF:
        raise _fail(source, f"{where}: network {v!r} is not an original_network_id (0-65535)")
    return v


def _selectors(source: str, where: str, v: Any, networks: dict[int, str], series: set[str]) -> tuple[Selector, ...]:
    """_selectors parses a list of selectors."""
    if not isinstance(v, list):
        raise _fail(source, f"{where} is not a list")
    out = []
    for i, s in enumerate(v):
        w = f"{where}[{i}]"
        _object(source, w, s, ("series",), ("network",))
        if s["series"] not in series:
            raise _fail(source, f"{w}: series {s['series']!r} has no recording")
        net = s.get("network")
        if net is not None:
            _network_id(source, w, net)
            if net not in networks:
                raise _fail(source, f"{w}: unknown network {net}")
        out.append(Selector(s["series"], net))
    return tuple(out)


def parse(doc: Any, source: str = "<registry>") -> Registry:
    """parse checks a decoded registry document and returns the registry; see the module doc."""
    _object(source, "the document", doc, ("format", "networks", "recordings", "folds"), ("study",))
    if doc["format"] != FORMAT:
        raise _fail(source, f"format {doc['format']!r}, want {FORMAT!r}")
    if not isinstance(doc["networks"], dict) or not doc["networks"]:
        raise _fail(source, "networks is not a non-empty object")
    networks: dict[int, str] = {}
    for k, name in doc["networks"].items():
        if not re.fullmatch(r"[0-9]+", k):
            raise _fail(source, f"network key {k!r} is not a decimal original_network_id")
        net = _network_id(source, "networks", int(k))
        if not isinstance(name, str) or not name:
            raise _fail(source, f"network {k} has no name")
        networks[net] = name
    if not isinstance(doc["recordings"], list) or not doc["recordings"]:
        raise _fail(source, "recordings is not a non-empty list")
    recs: list[Recording] = []
    seen: set[str] = set()
    for i, e in enumerate(doc["recordings"]):
        w = f"recordings[{i}]"
        _object(source, w, e, ("rec_id", "series", "network", "role"), ("location",))
        rec_id = e["rec_id"]
        if not isinstance(rec_id, str) or not REC_ID.fullmatch(rec_id):
            raise _fail(source, f"{w}: rec_id {rec_id!r} is not 12 digits")
        if rec_id in seen:
            raise _fail(source, f"{w}: duplicate rec_id {rec_id}")
        seen.add(rec_id)
        if not isinstance(e["series"], str) or not NAME.fullmatch(e["series"]):
            raise _fail(source, f"{w}: series {e['series']!r} is not a tag of [A-Za-z0-9_.-]")
        net = _network_id(source, w, e["network"])
        if net not in networks:
            raise _fail(source, f"{w}: unknown network {net}")
        if e["role"] not in ROLES:
            raise _fail(source, f"{w}: unknown role {e['role']!r} (want one of {list(ROLES)})")
        location = e.get("location", "rec")
        if not isinstance(location, str) or not location:
            raise _fail(source, f"{w}: location {location!r} is not a path")
        recs.append(Recording(rec_id, e["series"], net, e["role"], location))
    series = {r.series for r in recs}
    training = [r for r in recs if r.role in TRAINING_ROLES]
    if not isinstance(doc["folds"], list) or not doc["folds"]:
        raise _fail(source, "folds is not a non-empty list")
    folds: list[Fold] = []
    for i, e in enumerate(doc["folds"]):
        w = f"folds[{i}]"
        _object(source, w, e, ("name", "test"), ("exclude", "primary"))
        name = e["name"]
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise _fail(source, f"{w}: fold name {name!r} is not a name of [A-Za-z0-9_.-]")
        if name in RESERVED_FOLDS:
            raise _fail(source, f"{w}: fold name {name!r} is reserved")
        if any(f.name == name for f in folds):
            raise _fail(source, f"{w}: duplicate fold {name!r}")
        w = f"fold {name}"
        test = _selectors(source, f"{w} test", e["test"], networks, series)
        exclude = _selectors(source, f"{w} exclude", e.get("exclude", []), networks, series)
        fold = Fold(name, test, exclude, e.get("primary"))
        tests = [r for r in training if _any(test, r)]
        if not tests:
            raise _fail(source, f"{w}: no training recording to test on")
        if not [r for r in training if not _any(test, r) and not _any(exclude, r)]:
            raise _fail(source, f"{w}: no training recording to train on")
        if fold.primary is not None and fold.primary not in {r.rec_id for r in tests}:
            raise _fail(source, f"{w}: primary {fold.primary!r} is not one of its test recordings")
        folds.append(fold)
    reg = Registry(networks, tuple(recs), tuple(folds), None, source)
    if "study" in doc:
        e = _object(source, "study", doc["study"], ("fold",), ("exclude",))
        if not isinstance(e["fold"], str) or e["fold"] not in {f.name for f in folds}:
            raise _fail(source, f"study: unknown fold {e['fold']!r}")
        study = Study(e["fold"], _selectors(source, "study exclude", e.get("exclude", []), networks, series))
        reg = Registry(networks, tuple(recs), tuple(folds), study, source)
        if not reg.study_recordings():
            raise _fail(source, "study: no recording left")
    return reg


def registry_path(data: Path | None = None) -> Path:
    """registry_path returns the path of the registry file in the data directory."""
    return (data or common.data_dir()) / REGISTRY_FILE


# _loaded caches the registries read by load, by resolved path.
_loaded: dict[Path, Registry] = {}
# _installed holds the registries installed by using (the last one is in use).
_installed: list[Registry] = []


def load(path: Path | None = None) -> Registry:
    """load reads and checks the registry file at path (default: registry_path()); results are cached."""
    path = (path or registry_path()).expanduser()
    key = path.resolve()
    if key in _loaded:
        return _loaded[key]
    if not path.exists():
        raise RegistryError(
            f"registry {path} not found: the recordings, folds and networks are private and live in this file "
            f"outside the repository (see the 'Registry' section of training/README.md for its format; "
            f"${common.DATA_ENV} selects another data directory)"
        )
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, ValueError) as e:
        raise RegistryError(f"registry {path}: {e}") from e
    reg = parse(doc, str(path))
    _loaded[key] = reg
    return reg


def current() -> Registry:
    """current returns the registry in use: the one installed by using, else load()."""
    return _installed[-1] if _installed else load()


def available() -> Registry | None:
    """available returns the registry in use, or None if there is none (no file and nothing installed).

    A registry file that exists but does not follow the format is an error.
    """
    if _installed:
        return _installed[-1]
    if not registry_path().exists():
        return None
    return load()


@contextlib.contextmanager
def using(reg: Registry) -> Iterator[Registry]:
    """using makes reg the registry in use for the duration of the block."""
    _installed.append(reg)
    try:
        yield reg
    finally:
        _installed.remove(reg)


# SYNTHETIC is a fictional registry document for self-tests: every id, series,
# network and fold name is made up.
SYNTHETIC: dict[str, Any] = {
    "format": FORMAT,
    "networks": {"101": "Network One", "102": "Network Two", "103": "Network Three"},
    "recordings": [
        {"rec_id": "202001011200", "series": "alpha", "network": 101, "role": "clean"},
        {"rec_id": "202001021200", "series": "alpha", "network": 101, "role": "slight"},
        {"rec_id": "202001031200", "series": "bravo", "network": 102, "role": "clean"},
        {"rec_id": "202001041200", "series": "bravo", "network": 103, "role": "slight"},
        {"rec_id": "202001051200", "series": "charlie", "network": 103, "role": "clean"},
        {"rec_id": "202001061200", "series": "delta", "network": 102, "role": "slight"},
        {"rec_id": "202001071200", "series": "alpha", "network": 101, "role": "real", "location": "rec-real"},
    ],
    "folds": [
        {"name": "north", "test": [{"series": "alpha"}], "primary": "202001011200"},
        {"name": "south", "test": [{"series": "charlie"}, {"series": "bravo", "network": 103}],
         "exclude": [{"series": "bravo"}], "primary": None},
    ],
    "study": {"fold": "north", "exclude": [{"series": "charlie"}, {"series": "bravo", "network": 103}]},
}


def synthetic() -> Registry:
    """synthetic returns the fictional registry of SYNTHETIC."""
    return parse(json.loads(json.dumps(SYNTHETIC)), "<synthetic>")


# --- access to the registry in use ---------------------------------------------------


def recordings() -> tuple[Recording, ...]:
    """recordings returns every registered recording in registry order."""
    return current().recordings


def network_name(network: int) -> str:
    """network_name returns the broadcaster name of an original_network_id."""
    return current().networks.get(network, str(network))


def by_id(rec_id: str) -> Recording:
    """by_id returns the recording with the given rec_id."""
    for r in recordings():
        if r.rec_id == rec_id:
            return r
    raise KeyError(f"unknown rec_id {rec_id}")


def training_recordings() -> list[Recording]:
    """training_recordings returns the recordings that get labels (clean and slight)."""
    return current().training()


def real_recordings() -> list[Recording]:
    """real_recordings returns the heavily damaged recordings for visual checks."""
    return [r for r in recordings() if r.role == ROLE_REAL]


def folds() -> tuple[str, ...]:
    """folds returns the fold names in registry order."""
    return tuple(f.name for f in current().folds)


def default_fold() -> str:
    """default_fold returns the first fold of the registry, the default of the fold options."""
    return folds()[0]


def fold_index(fold: str) -> int:
    """fold_index returns the position of a fold in the registry (a name-free reference for published files)."""
    names = folds()
    if fold not in names:
        raise KeyError(f"unknown fold {fold!r} (the registry has {list(names)})")
    return names.index(fold)


def fold_test(fold: str) -> list[Recording]:
    """fold_test returns the test recordings of a fold."""
    return current().fold_test(fold)


def fold_train(fold: str) -> list[Recording]:
    """fold_train returns the training recordings of a fold.

    A fold trains on every labelled recording that neither its test nor its
    exclude selectors select, so neither a held-out series nor related
    content (the same series on another network) leaks into training.
    """
    return current().fold_train(fold)


def primary(fold: str) -> str | None:
    """primary returns the primary recording of a fold (reported separately by evaluate.py), or None."""
    return current().fold(fold).primary


def study_recordings() -> list[Recording]:
    """study_recordings returns the recordings of the blind threshold study."""
    return current().study_recordings()


def seed(rec_id: str) -> int:
    """seed returns the injection seed of a recording.

    The same seed is used for every realisation of a recording; inject.py
    combines it with the realisation number, so the content segments stay
    aligned across realisations (Latin-square pattern rotation).
    """
    return int(rec_id)


# --- self-test and command line -------------------------------------------------------


def selftest() -> None:
    """selftest checks the fold rules on the synthetic registry and the validation of registry files."""
    reg = synthetic()
    with using(reg):
        assert current() is reg and folds() == ("north", "south") and default_fold() == "north"
        assert [r.rec_id for r in training_recordings()] == [f"2020010{d}1200" for d in range(1, 7)]
        assert [r.rec_id for r in real_recordings()] == ["202001071200"]
        assert [r.rec_id for r in fold_test("north")] == ["202001011200", "202001021200"]
        assert [r.rec_id for r in fold_train("north")] == ["202001031200", "202001041200", "202001051200",
                                                           "202001061200"]
        # The fold south tests charlie and bravo of network 103; bravo of network 102 is excluded from both.
        assert [r.rec_id for r in fold_test("south")] == ["202001041200", "202001051200"]
        assert [r.rec_id for r in fold_train("south")] == ["202001011200", "202001021200", "202001061200"]
        assert primary("north") == "202001011200" and primary("south") is None
        assert [r.rec_id for r in study_recordings()] == ["202001031200", "202001061200"]
        assert fold_index("south") == 1 and by_id("202001031200").network_name == "Network Two"
        assert seed("202001011200") == 202001011200
        for bad in ("all", "west"):
            for f in (fold_test, fold_train, primary, fold_index):
                try:
                    f(bad)
                except KeyError:
                    pass
                else:
                    raise AssertionError(f"{f.__name__}({bad!r}) accepted")
        assert {"alpha", "north", "Network One", "101"} <= set(reg.private_names())
    # Invalid documents.

    def edit(f) -> dict[str, Any]:
        doc = json.loads(json.dumps(SYNTHETIC))
        f(doc)
        return doc

    cases = {
        "format": lambda d: d.update(format="other"),
        "unknown key": lambda d: d.update(extra=1),
        "rec_id digits": lambda d: d["recordings"][0].update(rec_id="20200101120"),
        "rec_id letters": lambda d: d["recordings"][0].update(rec_id="20200101120x"),
        "duplicate rec_id": lambda d: d["recordings"][1].update(rec_id="202001011200"),
        "role": lambda d: d["recordings"][0].update(role="broken"),
        "network": lambda d: d["recordings"][0].update(network=999),
        "network key": lambda d: d["networks"].update(x="X"),
        "recording key": lambda d: d["recordings"][0].update(channel=1),
        "reserved fold": lambda d: d["folds"][0].update(name="all"),
        "duplicate fold": lambda d: d["folds"][1].update(name="north"),
        "fold name": lambda d: d["folds"][0].update(name="a b"),
        "selector series": lambda d: d["folds"][0]["test"][0].update(series="echo"),
        "selector key": lambda d: d["folds"][0]["test"][0].update(role="clean"),
        "selector network": lambda d: d["folds"][1]["test"][1].update(network=999),
        "empty test": lambda d: d["folds"][0].update(test=[]),
        "nothing to train": lambda d: d["folds"][0].update(exclude=[{"series": s} for s in ("bravo", "charlie",
                                                                                              "delta")]),
        "primary": lambda d: d["folds"][0].update(primary="202001031200"),
        "study fold": lambda d: d["study"].update(fold="west"),
        "no folds": lambda d: d.update(folds=[]),
    }
    for name, f in cases.items():
        try:
            parse(edit(f), name)
        except RegistryError:
            continue
        raise AssertionError(f"registry case {name!r} accepted")
    # Files: a missing file names its path and the README; a valid one loads and is cached.
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / REGISTRY_FILE
        try:
            load(path)
        except RegistryError as e:
            assert str(path) in str(e) and "training/README.md" in str(e), e
        else:
            raise AssertionError("missing registry accepted")
        path.write_text(json.dumps(SYNTHETIC))
        assert load(path) is load(path) and load(path).folds == reg.folds
        _loaded.pop(path.resolve())
    print("registry selftest: passed")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List the registered recordings and folds.")
    parser.add_argument("--data", type=Path, default=None, help="data directory (default: common.DATA)")
    parser.add_argument("--registry", type=Path, default=None, help="registry file (default: DATA/registry.json)")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    data = args.data.expanduser() if args.data else common.data_dir()
    with using(load(args.registry or registry_path(data))):
        for r in recordings():
            try:
                p = r.path(data)
                state = "present" if p else "missing"
            except RuntimeError as e:
                state = f"error: {e}"
            print(f"{r.rec_id}  {r.role:6s}  {r.series:7s}  {r.network_name:9s}  {state}")
        for f in folds():
            print(f"fold {f}: test={[r.rec_id for r in fold_test(f)]}")
            print(f"fold {f}: train={[r.rec_id for r in fold_train(f)]}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
