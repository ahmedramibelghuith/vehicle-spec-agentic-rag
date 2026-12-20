"""Configuration for a catalog of independently indexed vehicle manuals."""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VehicleManual(BaseModel):
    """One explicitly identified local manual."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    year: int = Field(ge=1886, le=9999)
    variant: str | None = Field(default=None, min_length=1)
    pdf: Path

    @property
    def label(self) -> str:
        variant = f" ({self.variant})" if self.variant else ""
        return f"{self.year} {self.make} {self.model}{variant} [{self.id}]"

    def index_path(self, default_index: Path) -> Path:
        # Keep each manual outside the default index and other manual indexes.
        return default_index.with_name(f"{default_index.name}-manuals") / self.id


class ManualCatalog(BaseModel):
    """Vehicle manuals available for explicit selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manuals: tuple[VehicleManual, ...] = ()

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({manual.id for manual in self.manuals}) != len(self.manuals):
            raise ValueError("manual IDs must be unique")
        return self

    def get(self, manual_id: str) -> VehicleManual:
        for manual in self.manuals:
            if manual.id == manual_id:
                return manual
        raise ValueError(f"Unknown manual {manual_id!r}. Run vehicle-specs catalog.")


def load_catalog(path: Path) -> ManualCatalog:
    """Load a local catalog, resolving PDF paths relative to its directory."""
    if not path.exists():
        return ManualCatalog()
    catalog = ManualCatalog.model_validate_json(path.read_bytes())
    return ManualCatalog(
        manuals=tuple(
            manual.model_copy(update={"pdf": path.parent / manual.pdf})
            for manual in catalog.manuals
        )
    )
