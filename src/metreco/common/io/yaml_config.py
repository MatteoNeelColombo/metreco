"""Reading and checking of YAML configuration files."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import yaml

from metreco.errors import ConfigError


def load_yaml_mapping(path: str | Path) -> dict:
    """The mapping stored in the YAML file ``path``.

    Raises ``FileNotFoundError`` if there is no such file and ``ConfigError``
    if it cannot be read, is not valid YAML or is not a mapping.
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path}: cannot be read: {error}") from error
    except yaml.YAMLError as error:
        detail = " ".join(str(error).split())
        raise ConfigError(f"{path}: not valid YAML: {detail}") from error
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: not a YAML mapping")
    return data


def as_number(value, where: str, key: str, *, integer: bool = False):
    """``value`` of the key ``key`` as a number; ``ConfigError`` if it is not one.

    PyYAML reads numbers such as ``1e6`` or ``5e-9`` as text, so text that
    spells a number is converted. A number is returned unchanged, unless
    ``integer`` is set and it is a float with a whole value.
    """
    kind = "an integer" if integer else "a number"
    error = ConfigError(f"{where}: {key} must be {kind}, got {value!r}")
    number = value
    if isinstance(value, str):
        try:
            number = int(value)
        except ValueError:
            try:
                number = float(value)
            except ValueError:
                raise error from None
    if isinstance(number, bool) or not isinstance(number, (int, float)):
        raise error
    if isinstance(number, float):
        if not math.isfinite(number) or (integer and not number.is_integer()):
            raise error
        if integer:
            number = int(number)
    return number


def typed_value(field, value, where: str):
    """``value`` of a configuration key, checked against the type of its field.

    For the fields of a configuration dataclass annotated int, float, bool, str
    or a list of three numbers. Text that spells a number is converted, and a
    key left blank means "" for a text field whose default is "".
    """
    name, kind = field.name, field.type
    if kind in ("int", "float"):
        return as_number(value, where, name, integer=kind == "int")
    if kind.startswith("list"):
        if not isinstance(value, list) or len(value) != 3:
            raise ConfigError(f"{where}: {name} must be a list of 3 numbers, got {value!r}")
        return [as_number(v, where, name, integer=kind == "list[int]") for v in value]
    if kind == "str" and value is None and field.default == "":
        return ""
    expected = {"str": str, "bool": bool}[kind]
    if not isinstance(value, expected):
        what = "text" if expected is str else "true or false"
        raise ConfigError(f"{where}: {name} must be {what}, got {value!r}")
    return value


def check_keys(got: dict, known: Iterable[str], where: str) -> None:
    """Raise ``ConfigError`` if ``got`` has a key that is not in ``known``.

    A key that nothing reads has no effect, so a misspelled one would silently
    leave the default in place.
    """
    known = set(known)
    unknown = sorted((key for key in got if key not in known), key=str)
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {unknown}. Known keys: {sorted(known)}")
