"""The documentation against the code."""
import dataclasses
import re
from pathlib import Path

import pytest

from metreco.common.io.extraction_config import SECTIONS, TOP_LEVEL
from metreco.compton.coresi.main import _IGNORED_KEYS as COMPTON_IGNORED_KEYS
from metreco.compton.coresi.main import _REFUSED_KEYS as COMPTON_REFUSED_KEYS
from metreco.compton.coresi.main import KNOWN_KEYS as COMPTON_KEYS
from metreco.pet.reconstruction.config import EXTRA_KEYS, ReconConfig
from metreco.pet.sinogram.config import SinogramConfig
from metreco.simulation.campaign import KNOWN_KEYS as SIMULATION_KEYS
from metreco.simulation.campaign import LEGACY_DIGITIZER_KEYS

ROOT = Path(__file__).resolve().parent.parent

# Files that the documentation links to and that are not in the repository yet.
EXPECTED_MISSING: set[str] = set()

CONFIG_KEYS = {
    "Simulation": [*SIMULATION_KEYS, *LEGACY_DIGITIZER_KEYS],
    "Extraction": [*TOP_LEVEL, *(key for keys in SECTIONS.values() for key in keys)],
    "PET": [*(field.name for field in dataclasses.fields(ReconConfig)), *EXTRA_KEYS],
    "Sinogram": [field.name for field in dataclasses.fields(SinogramConfig)],
    "Compton": sorted(set().union(
        *COMPTON_KEYS.values(), *COMPTON_IGNORED_KEYS.values(),
        *COMPTON_REFUSED_KEYS.values())),
}


def documented_keys(section: str) -> set[str]:
    """Names between backticks in one section of configuration.md."""
    text = (ROOT / "docs" / "configuration.md").read_text()
    body = re.split(r"^## ", text, flags=re.M)
    body = next(part for part in body if part.startswith(section + "\n"))
    body = re.sub(r"^```.*?^```", "", body, flags=re.M | re.S)
    names = set(re.findall(r"`([^`\n]+)`", body))
    return names | {name.rsplit(".", 1)[-1] for name in names}


@pytest.mark.parametrize("section", CONFIG_KEYS)
def test_every_config_key_is_documented(section):
    assert sorted(set(CONFIG_KEYS[section]) - documented_keys(section)) == []


# The README is also the page of the package on PyPI, where relative links do
# not work: it links to the files on GitHub.
ON_GITHUB = re.compile(
    r"https://(github\.com/MatteoNeelColombo/metreco/(blob|tree)"
    r"|raw\.githubusercontent\.com/MatteoNeelColombo/metreco)/main/")


def test_readme_has_no_relative_link():
    links = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text())
    assert [link for link in links if not re.match(r"[a-z]+:|#", link)] == []


def anchors(page: Path) -> set[str]:
    """The anchors that GitHub makes from the headings of a page."""
    headings = re.findall(r"^#+ (.+)$", page.read_text(), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize(
    "page", [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))],
    ids=lambda page: page.name)
def test_links_into_the_tree_exist(page):
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
        inside = ON_GITHUB.sub("", link)
        base = ROOT if inside != link else page.parent
        if re.match(r"[a-z]+:", inside):
            continue
        path, _, anchor = inside.partition("#")
        target = (base / path).resolve() if path else page
        if not target.exists():
            if target.relative_to(ROOT).as_posix() not in EXPECTED_MISSING:
                broken.append(link)
        elif anchor and anchor not in anchors(target):
            broken.append(link)
    assert broken == []
