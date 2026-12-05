"""Pin read-only artifacts for the isolated quantum encoding comparison."""

from pathlib import Path

from .config import METHODS, TABULAR, Config, VQNN_METHODS
from .data import sha256_file
from .operating_point import study_runs
from .reference import REFERENCE_FILE, capture, file_reference, pinned_json
from .study import completed, read_json


RUN_FILES = ("config.json", "environment.json", "status.json", "dataset.json", "splits.json",
             "observation_splits.csv", "clients.json", "transform.json", "comparison.csv")


def verify_files(files: list[dict]) -> None:
    for file in files:
        path = Path(file["path"])
        if sha256_file(path) != file["sha256"]:
            raise ValueError(f"A frozen reference file changed at {path}.")


def run_artifacts(run: Path, methods: tuple[str, ...]) -> dict:
    if not completed(run):
        raise ValueError(f"The archived run is missing or incomplete at {run}.")
    config = Config.load(run / "config.json")
    artifacts = [file_reference(run / filename) for filename in RUN_FILES]
    for method in methods:
        folder = run / method
        checkpoint = "model.joblib" if method in TABULAR else "model.pt"
        read_json(folder / "metrics.json")
        artifacts.extend(file_reference(folder / filename) for filename in (checkpoint, "metrics.json", "predictions.csv"))
        artifacts.extend(file_reference(file) for file in sorted(folder.glob("*.csv"))
                         if file.name != "predictions.csv")
    environment = read_json(run / "environment.json")
    return {"run_dir": str(run), "seed": config.seed, "methods": list(methods),
            "git_commit": environment.get("git_commit"), "files": sorted(artifacts, key=lambda entry: entry["path"])}


def audit_classical(
    quantum_reference: Path, study_dir: Path | None, reports: tuple[Path, ...], extra_runs: tuple[Path, ...],
) -> dict:
    """Record the canonical archive when present and the available original files otherwise."""
    training_runs = {quantum_reference, *extra_runs}
    protected = set(training_runs)
    archive_files = set(reports)
    archive = None
    if study_dir is not None:
        archive = capture(study_dir)
        manifest = study_dir / REFERENCE_FILE
        if manifest.exists():
            if read_json(manifest) != archive:
                raise ValueError(f"The saved classical reference differs from the archival files at {manifest}.")
            archive_files.add(manifest)
        archive_files.add(study_dir / "protocol.json")
        for variant in ("baseline", "ablation"):
            folder = study_dir / variant
            if (folder / "per_seed.csv").is_file():
                archive_files.update(folder.glob("*.csv"))
                for saved in study_runs(study_dir, variant).values():
                    training_runs.add(saved.run_dir.resolve())
                    protected.add(saved.external_dir.resolve())
                    archive_files.update(path for path in saved.external_dir.rglob("*") if path.is_file())
        for name in ("classical-studies", "matched-sensitivity", "uncertainty", "posterior-sweep"):
            folder = study_dir / name
            archive_files.update(path for path in folder.rglob("*") if path.is_file())
            if name == "classical-studies":
                training_runs.update(path.parent.resolve() for path in folder.rglob("config.json")
                                     if (path.parent / "status.json").is_file() and completed(path.parent))
        # Include earlier classical training runs beside the canonical paired study.
        training_runs.update(path.parent.resolve() for path in (study_dir.parent / "mitdb").glob("*/config.json")
                             if completed(path.parent) and Config.load(path).vqnn_profile is None)

    runs = []
    for run in sorted(training_runs):
        config = Config.load(run / "config.json")
        methods = tuple(method for method in config.methods if method in METHODS)
        if methods:
            runs.append(run_artifacts(run, methods))
            protected.add(run)
            for path in (run / "external").rglob("*"):
                if path.is_file():
                    archive_files.add(path)

    source = Path(__file__).resolve().parent
    source_files = [file_reference(source / name) for name in (
        "config.py", "data.py", "experiment.py", "external.py", "models.py", "multidomain.py", "training.py",
    )]
    return {
        "scope": "canonical_classical_study" if archive is not None else "available_saved_artifacts",
        "canonical_study": str(study_dir) if study_dir is not None else None,
        "canonical_reference": archive,
        "missing": [] if archive is not None else ["Canonical five-seed classical run directories and checkpoints"],
        "runs": runs, "protected_directories": sorted(map(str, protected)),
        "files": [file_reference(path) for path in sorted(archive_files)], "source_files": source_files,
    }


def classical_files(manifest: dict) -> list[dict]:
    files = manifest["files"] + manifest["source_files"]
    return files + [file for run in manifest["runs"] for file in run["files"]]


def audit_quantum(run: Path) -> dict:
    config = Config.load(run / "config.json")
    methods = tuple(method for method in config.methods if method in VQNN_METHODS)
    if (config.dataset, config.vqnn_profile, config.vqnn_angle_mapping) != ("mitdb", "q6-l4", "pi_times_tanh") or not methods:
        raise ValueError("Supply an archived full-angle Q6–L4 MIT-BIH quantum run.")
    artifacts = run_artifacts(run, methods)
    artifacts["backend"] = config.vqnn_backend
    artifacts["rounds"] = config.rounds
    artifacts["local_epochs"] = config.local_epochs
    artifacts["central_epochs"] = config.central_epochs
    artifacts["evaluation_split"] = read_json(run / "status.json").get("evaluation_split", "test")
    artifacts["files"].append(file_reference(run / "circuit.json"))
    return artifacts


def archived_schedules(source: Path, classic: dict, config: Config, seeds: tuple[int, ...]) -> dict:
    clients = read_json(source / "clients.json")
    archive = classic["canonical_reference"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct training seeds.")
    if archive is None:
        if seeds != (config.seed,):
            raise ValueError("Supply --study-dir with the archived client schedule for additional training seeds.")
        return {str(config.seed): file_reference(source / "clients.json")}

    if archive["observation_splits"]["sha256"] != sha256_file(source / "observation_splits.csv"):
        raise ValueError("The archived classical and quantum splits or client assignments disagree.")
    source_clients = archive["runs"][str(config.seed)]["clients"]
    original = pinned_json(source_clients)
    if clients["clients"] != original["clients"] or clients["schedule"] != original["schedule"][:config.rounds]:
        raise ValueError("The quantum reference used a different archived client schedule.")
    if set(seeds) - set(archive["training_seeds"]):
        raise ValueError("Choose training seeds with saved schedules in the classical archive.")
    return {str(seed): archive["runs"][str(seed)]["clients"] for seed in seeds}
