"""Read compact cohort products while preserving all original quality rows."""
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def _rows(path):
    with Path(path).open(newline="") as stream:
        return tuple(dict(row) for row in csv.DictReader(stream))


def _true(value):
    return value is True or str(value).lower() == "true"


@dataclass
class CohortResults:
    """A snapshot of existing CSV/JSON products; never fits or filters hosts.

    Rows keep their original string representation and unknown columns.
    Arrays and posterior paths are references only and are not opened.
    """
    directory: Path
    metadata: dict
    runs: tuple[dict, ...]
    families: tuple[dict, ...]

    @classmethod
    def open(cls, directory):
        directory = Path(directory).resolve()
        metadata = json.loads((directory / "SUMMARY.json").read_text())
        runs, families = _rows(directory / "RUNS.csv"), _rows(directory / "FAMILIES.csv")
        for rows, fields in ((runs, ("catalog_index", "source_id", "family", "seed")),
                             (families, ("catalog_index", "source_id", "family"))):
            keys = [tuple(row[f] for f in fields) for row in rows]
            if len(keys) != len(set(keys)):
                raise ValueError("Duplicate original case identity in cohort tables")
        return cls(directory, metadata, runs, families)

    def overview(self):
        """Counts from actual rows; numerical success is not measurement quality."""
        return dict(
            snapshot=self.metadata.get("snapshot_id"),
            target_revision=self.metadata.get("target_revision"),
            hosts=len({(r["catalog_index"], r["source_id"]) for r in self.runs}),
            runs=len(self.runs),
            valid_products=sum(_true(r.get("products_valid")) for r in self.runs),
            numerical_targets_met=sum(_true(r.get("numerical_targets_met")) for r in self.runs),
            family_quality=dict(Counter(r["quality_label"] for r in self.families)),
            measurement_assessment=dict(Counter(r.get("measurement_assessment_status") or "not_supplied"
                                               for r in self.families)),
            rows_excluded=0,
        )

    def table(self, name):
        """Read an additional named compact product table without joining/filtering."""
        if name not in {"HOSTS", "PHYSICAL", "EVENT_FUNCTIONALS", "HELD", "HELD_COVARIANCE"}:
            raise ValueError("Unknown compact product table")
        return _rows(self.directory / (name + ".csv"))
