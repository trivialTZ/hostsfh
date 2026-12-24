"""Summary tables of many fits: reading, checking and counting.

The tables are CSV files that you write yourself from your own fits, one row per
fit or per galaxy. No command of this package writes them.
"""
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re

from ._errors import UserError

CASE_COLUMNS = ("catalog_index", "source_id", "family")
RUN_COLUMNS = CASE_COLUMNS + ("seed",)
RUN_FLAGS = ("products_valid", "numerical_targets_met")
FAMILY_COLUMNS = CASE_COLUMNS + ("quality_label",)
TABLE_NAMES = ("HOSTS", "PHYSICAL", "EVENT_FUNCTIONALS", "HELD", "HELD_COVARIANCE")

INSPECT_HELP = f"""\
The tables are files that you write yourself from your own fits; no hostsfh
command writes them. DIR holds:

RUNS.csv       one row per fit. Required columns: {', '.join(RUN_COLUMNS)}:
               the number and the name of the galaxy in your list, the form of
               its history, and the seed.
               Optional, true or false: {', '.join(RUN_FLAGS)}.
FAMILIES.csv   one row per galaxy and family of histories. Required columns:
               {', '.join(FAMILY_COLUMNS)} (your own words).
               Optional: measurement_assessment_status.
SUMMARY.json   a JSON object; snapshot_id and target_revision are shown if given.

Other columns are ignored. A count is null when its column is absent.
"""


@dataclass
class CohortResults:
    """The tables of one folder, see ``hostsfh inspect --help`` for the columns.

    Rows are dictionaries of the text in the files, unknown columns included.
    Nothing is left out or changed, whatever the quality labels say.
    """
    directory: Path
    metadata: dict
    runs: tuple[dict, ...]
    families: tuple[dict, ...]

    @classmethod
    def open(cls, directory):
        """Read ``SUMMARY.json``, ``RUNS.csv`` and ``FAMILIES.csv`` of a folder."""
        directory = Path(directory).resolve()
        metadata = read_json_object(directory / "SUMMARY.json")
        tables = []
        for name, columns, keys in (("RUNS.csv", RUN_COLUMNS, RUN_COLUMNS),
                                    ("FAMILIES.csv", FAMILY_COLUMNS, CASE_COLUMNS)):
            rows = read_table(directory / name, columns)
            count = Counter(row_key(row, keys) for row in rows)
            repeated = [key for key, n in count.items() if n > 1]
            if repeated:
                raise UserError(f"{directory / name} has more than one row for "
                                f"{describe_key(keys, repeated[0])}")
            tables.append(rows)
        return cls(directory, metadata, *tables)

    def overview(self):
        """Counts over all rows, as a dictionary.

        A fit that reached its numerical targets can still rest on bad photometry;
        the counts say nothing about that.
        """
        return dict(
            snapshot=self.metadata.get("snapshot_id"),
            target_revision=self.metadata.get("target_revision"),
            hosts=len({row_key(row, CASE_COLUMNS[:2]) for row in self.runs}),
            runs=len(self.runs),
            valid_products=self._count("products_valid"),
            numerical_targets_met=self._count("numerical_targets_met"),
            family_quality=dict(Counter(row["quality_label"] for row in self.families)),
            measurement_assessment=dict(Counter(
                row.get("measurement_assessment_status") or "not_supplied"
                for row in self.families)),
        )

    def table(self, name):
        """Rows of another table of the folder: one of ``TABLE_NAMES``, without ".csv"."""
        if name not in TABLE_NAMES:
            raise ValueError(f"Unknown table {name!r}; use one of {', '.join(TABLE_NAMES)}")
        return read_table(self.directory / (name + ".csv"))

    def _count(self, column):
        if self.runs and column not in self.runs[0]:
            return None
        path = self.directory / "RUNS.csv"
        return sum(parse_flag(row[column], f"{path}, column {column}") is True
                   for row in self.runs)


def read_table(path, required=()):
    """Rows of a CSV file as a tuple of dictionaries of text.

    A file without any content is a table without rows. A missing column, or a
    line with more cells than the header, is an error.
    """
    path = Path(path)
    # utf-8-sig drops the byte-order mark that spreadsheet programs write.
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            return ()
        missing = [column for column in required if column not in reader.fieldnames]
        if missing:
            raise UserError(f"{path}: missing column {', '.join(missing)}")
        rows = []
        for row in reader:
            if None in row:
                raise UserError(f"{path}, line {reader.line_num}: more cells than the header")
            rows.append(row)
    return tuple(rows)


def read_json_object(path):
    """A JSON file that holds one object, as a dictionary."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise UserError(f"{path} is not a JSON file: {error}") from error
    if not isinstance(value, dict):
        raise UserError(f"{path} must hold one JSON object")
    return value


def row_key(row, columns):
    """Values that identify a row. ``1.0``, as pandas writes integers, equals ``1``."""
    return tuple(_integer_text(row.get(column)) if column == "catalog_index"
                 else str(row.get(column) or "") for column in columns)


def describe_key(columns, key):
    return ", ".join(f"{column}={value!r}" for column, value in zip(columns, key))


def parse_flag(value, where):
    """True, False, or None for an empty cell; any other text is an error."""
    text = str("" if value is None else value).strip().lower()
    if text in ("true", "1", "1.0", "yes"):
        return True
    if text in ("false", "0", "0.0", "no"):
        return False
    if text in ("", "nan", "none", "null"):
        return None
    raise UserError(f"{where}: {value!r} is neither true nor false")


def _integer_text(value):
    text = str("" if value is None else value).strip()
    return text.partition(".")[0] if re.fullmatch(r"-?\d+\.0+", text) else text
