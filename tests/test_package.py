"""Packaging: the version, the metadata of the distributions and the workflows."""

import importlib.util
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest
import yaml

import metreco

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
# a source distribution carries the tests but not .github
needs_workflows = pytest.mark.skipif(not WORKFLOWS, reason="no .github/workflows here")


def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def workflow(name):
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))


def test_the_version_is_written_only_in_the_package():
    config = project()
    assert "version" not in config["project"]
    assert "version" in config["project"]["dynamic"]
    assert config["tool"]["hatch"]["version"]["path"] == "src/metreco/__init__.py"
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", metreco.__version__)


@pytest.fixture(scope="module")
def distributions(tmp_path_factory):
    """(METADATA of the wheel, file names in the sdist), built from this tree."""
    if importlib.util.find_spec("hatchling") is None:
        pytest.skip("hatchling is not installed")
    readme = project()["project"].get("readme")
    if readme and not (ROOT / readme).is_file():
        pytest.skip(f"{readme} is not in this tree")
    out = tmp_path_factory.mktemp("dist")
    code = ("import sys\nfrom hatchling.build import build_sdist, build_wheel\n"
            "build_sdist(sys.argv[1]); build_wheel(sys.argv[1])")
    run = subprocess.run([sys.executable, "-B", "-c", code, str(out)], cwd=ROOT,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    [wheel] = out.glob("*.whl")
    [sdist] = out.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as archive:
        [name] = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = Parser().parsestr(archive.read(name).decode("utf-8"))
    with tarfile.open(sdist) as archive:
        prefix = f"metreco-{metreco.__version__}/"
        files = {n.removeprefix(prefix) for n in archive.getnames()}
    return metadata, files


def test_metadata_has_the_version_description_and_classifiers(distributions):
    metadata, _ = distributions
    assert metadata["Version"] == metreco.__version__
    assert metadata["Description-Content-Type"] == "text/markdown"
    assert metadata.get_payload().lstrip().startswith("#")
    classifiers = metadata.get_all("Classifier")
    for minor in (12, 13, 14):
        assert f"Programming Language :: Python :: 3.{minor}" in classifiers
    assert metadata.get_all("Provides-Extra") == ["cpu", "cuda12", "cuda13", "dev", "sim"]


def test_metadata_has_the_project_urls(distributions):
    metadata, _ = distributions
    urls = dict(line.split(", ", 1) for line in metadata.get_all("Project-URL"))
    assert set(urls) == {"Homepage", "Source", "Documentation", "Issues", "Changelog"}
    assert all(url.startswith("https://") for url in urls.values())


def test_sdist_holds_the_top_level_files_and_nothing_hidden(distributions):
    _, files = distributions
    expected = {"LICENSE", "pyproject.toml", "src/metreco/__init__.py", "tests/test_package.py"}
    # the other top-level files, where the tree has them
    expected |= {n for n in ("README.md", "CHANGELOG.md", "CITATION.cff") if (ROOT / n).is_file()}
    assert expected <= files
    # hatchling always adds .gitignore
    assert [f for f in files if Path(f).name.startswith(".")] == [".gitignore"]


def test_sdist_holds_what_the_readme_links_to(distributions):
    _, files = distributions
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paths = re.findall(r"\]\(https://github\.com/MatteoNeelColombo/metreco/(?:blob|tree)/main/"
                       r"([^)#\s]+)", readme)
    assert paths
    # a link to a file that is not in the tree is for test_docs to judge
    missing = [p for p in paths if (ROOT / p).exists()
               and not any(f == p.rstrip("/") or f.startswith(p.rstrip("/") + "/") for f in files)]
    assert missing == []


def test_sdist_lists_the_citation_file():
    assert "CITATION.cff" in project()["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]


@pytest.mark.skipif(not (ROOT / "CITATION.cff").is_file(), reason="no CITATION.cff here")
def test_citation_names_the_release_of_this_version():
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    release = re.match(r"\d+\.\d+\.\d+", metreco.__version__).group()
    assert str(citation["version"]) == release


@needs_workflows
def test_tests_run_on_every_supported_python():
    matrix = workflow("tests.yml")["jobs"]["tests"]["strategy"]["matrix"]
    assert matrix["python"] == ["3.12", "3.13", "3.14"]


@needs_workflows
def test_every_action_is_pinned_to_a_commit():
    uses = [line.split("uses:", 1)[1].strip()
            for path in WORKFLOWS for line in path.read_text(encoding="utf-8").splitlines()
            if "uses:" in line]
    external = [u for u in uses if not u.startswith("./")]
    assert external
    for use in external:
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}  # v\d+\.\d+\.\d+", use), use


@needs_workflows
@pytest.mark.parametrize("tag, published", [
    ("v1.2.3rc1", True), ("v1.2.3", False), ("v1.2.3rc2", False), ("1.2.3rc1", False),
])
def test_release_stops_when_the_tag_is_not_the_built_version(tag, published, tmp_path):
    steps = workflow("release.yml")["jobs"]["build"]["steps"]
    names = [s.get("name", s.get("uses", "")) for s in steps]
    [check] = [i for i, n in enumerate(names) if n.startswith("Check that the tag")]
    [upload] = [i for i, n in enumerate(names) if n.startswith("actions/upload-artifact")]
    assert names.index("Build the sdist and the wheel") < check < upload
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "metreco-1.2.3rc1-py3-none-any.whl").touch()
    (tmp_path / "dist" / "metreco-1.2.3rc1.tar.gz").touch()
    run = subprocess.run(["bash", "-e", "-c", steps[check]["run"]], cwd=tmp_path,
                         env={"GITHUB_REF_NAME": tag, "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True)
    assert (run.returncode == 0) is published, run.stdout + run.stderr


@needs_workflows
@pytest.mark.parametrize("tag, final", [
    ("v1.0.0", "true"), ("v12.3.45", "true"), ("v1.0.0a1", "false"), ("v1.0.0b2", "false"),
    ("v1.0.0rc1", "false"), ("v1.0.0.dev1", "false"), ("v1.0.0.post1", "false"),
    ("v1.0", "false"),
])
def test_release_takes_only_a_final_version_to_pypi(tag, final, tmp_path):
    jobs = workflow("release.yml")["jobs"]
    [step] = [s for s in jobs["build"]["steps"] if s.get("id") == "release"]
    output = tmp_path / "output"
    subprocess.run(["bash", "-e", "-c", step["run"]], check=True,
                   env={"GITHUB_REF_NAME": tag, "GITHUB_OUTPUT": str(output),
                        "PATH": "/usr/bin:/bin"})
    assert output.read_text() == f"final={final}\n"
    assert jobs["build"]["outputs"] == {"final": "${{ steps.release.outputs.final }}"}
    assert jobs["publish-pypi"]["if"] == "needs.build.outputs.final == 'true'"
    assert jobs["publish-testpypi"]["if"] == "needs.build.outputs.final == 'false'"
    assert "build" in jobs["publish-pypi"]["needs"]
    assert "build" in jobs["publish-testpypi"]["needs"]
