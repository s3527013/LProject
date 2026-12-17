"""Pure Python standard library schemas and JSON grammar generation (no evidence validation)."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

class SchemaValidationError(Exception):
    """Raised only if raw LLM output cannot be parsed into the required JSON keys."""

class FindingStatus(str, Enum):
    """Allowed clinical extraction labels."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNCERTAIN = "UNCERTAIN"
    NOT_MENTIONED = "NOT_MENTIONED"

ALLOWED_LEVELS = ("L3-L4", "L4-L5", "L5-S1")
ALLOWED_CONDITIONS = ("disc_herniation", "disc_bulge", "lumbar_spinal_stenosis")

@dataclass
class ConditionFinding:
    """Represents a single condition status and its supporting text span."""

    status: FindingStatus
    evidence: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            try:
                self.status = FindingStatus(self.status.strip())
            except ValueError:
                self.status = FindingStatus.NOT_MENTIONED
        elif not isinstance(self.status, FindingStatus):
            self.status = FindingStatus.NOT_MENTIONED

        self.evidence = self.evidence.strip() if isinstance(self.evidence, str) else ""
        if self.status == FindingStatus.NOT_MENTIONED:
            self.evidence = ""

    @classmethod
    def from_dict(cls, data: Any) -> "ConditionFinding":
        if not isinstance(data, dict):
            return cls(status=FindingStatus.NOT_MENTIONED, evidence="")
        return cls(
            status=data.get("status", "NOT_MENTIONED"),
            evidence=data.get("evidence", ""),
        )

@dataclass
class LevelFindings:
    """Represents the three target pathologies at a specific intervertebral disc level."""

    disc_herniation: ConditionFinding
    disc_bulge: ConditionFinding
    lumbar_spinal_stenosis: ConditionFinding

    @classmethod
    def from_dict(cls, data: Any) -> "LevelFindings":
        if not isinstance(data, dict):
            raise SchemaValidationError(f"Expected object for level, got {type(data).__name__}.")
        return cls(
            disc_herniation=ConditionFinding.from_dict(data.get("disc_herniation")),
            disc_bulge=ConditionFinding.from_dict(data.get("disc_bulge")),
            lumbar_spinal_stenosis=ConditionFinding.from_dict(data.get("lumbar_spinal_stenosis")),
        )

@dataclass
class LumbarExtractionResult:
    """Root structured schema returned by the local LLM."""

    L3_L4: LevelFindings
    L4_L5: LevelFindings
    L5_S1: LevelFindings

    @classmethod
    def from_dict(cls, data: Any) -> "LumbarExtractionResult":
        """Parse a JSON dictionary into LumbarExtractionResult."""
        if not isinstance(data, dict):
            raise SchemaValidationError(f"Root JSON must be an object, got {type(data).__name__}.")
        for level in ALLOWED_LEVELS:
            if level not in data:
                raise SchemaValidationError(f"Missing spinal level '{level}'.")
        return cls(
            L3_L4=LevelFindings.from_dict(data["L3-L4"]),
            L4_L5=LevelFindings.from_dict(data["L4-L5"]),
            L5_S1=LevelFindings.from_dict(data["L5-S1"]),
        )

    @staticmethod
    def json_schema() -> Dict[str, Any]:
        """Return standard JSON Schema for llama-cpp-python constrained decoding."""
        finding_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "evidence"],
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["PRESENT", "ABSENT", "UNCERTAIN", "NOT_MENTIONED"],
                },
                "evidence": {"type": "string"},
            },
        }
        level_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["disc_herniation", "disc_bulge", "lumbar_spinal_stenosis"],
            "properties": {
                "disc_herniation": finding_schema,
                "disc_bulge": finding_schema,
                "lumbar_spinal_stenosis": finding_schema,
            },
        }
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["L3-L4", "L4-L5", "L5-S1"],
            "properties": {
                "L3-L4": level_schema,
                "L4-L5": level_schema,
                "L5-S1": level_schema,
            },
        }

    def to_flat_dict(self) -> Dict[str, Optional[str]]:
        """Flatten extraction into the 18 output columns."""
        return {
            "L3_L4_Disc_Herniation": self.L3_L4.disc_herniation.status.value,
            "L3_L4_Disc_Herniation_Evidence": self.L3_L4.disc_herniation.evidence,
            "L3_L4_Disc_Bulge": self.L3_L4.disc_bulge.status.value,
            "L3_L4_Disc_Bulge_Evidence": self.L3_L4.disc_bulge.evidence,
            "L3_L4_Lumbar_Spinal_Stenosis": self.L3_L4.lumbar_spinal_stenosis.status.value,
            "L3_L4_Lumbar_Spinal_Stenosis_Evidence": self.L3_L4.lumbar_spinal_stenosis.evidence,
            "L4_L5_Disc_Herniation": self.L4_L5.disc_herniation.status.value,
            "L4_L5_Disc_Herniation_Evidence": self.L4_L5.disc_herniation.evidence,
            "L4_L5_Disc_Bulge": self.L4_L5.disc_bulge.status.value,
            "L4_L5_Disc_Bulge_Evidence": self.L4_L5.disc_bulge.evidence,
            "L4_L5_Lumbar_Spinal_Stenosis": self.L4_L5.lumbar_spinal_stenosis.status.value,
            "L4_L5_Lumbar_Spinal_Stenosis_Evidence": self.L4_L5.lumbar_spinal_stenosis.evidence,
            "L5_S1_Disc_Herniation": self.L5_S1.disc_herniation.status.value,
            "L5_S1_Disc_Herniation_Evidence": self.L5_S1.disc_herniation.evidence,
            "L5_S1_Disc_Bulge": self.L5_S1.disc_bulge.status.value,
            "L5_S1_Disc_Bulge_Evidence": self.L5_S1.disc_bulge.evidence,
            "L5_S1_Lumbar_Spinal_Stenosis": self.L5_S1.lumbar_spinal_stenosis.status.value,
            "L5_S1_Lumbar_Spinal_Stenosis_Evidence": self.L5_S1.lumbar_spinal_stenosis.evidence,
        }

ALL_EXTRACTION_COLUMNS: List[str] = [
    "L3_L4_Disc_Herniation",
    "L3_L4_Disc_Herniation_Evidence",
    "L3_L4_Disc_Bulge",
    "L3_L4_Disc_Bulge_Evidence",
    "L3_L4_Lumbar_Spinal_Stenosis",
    "L3_L4_Lumbar_Spinal_Stenosis_Evidence",
    "L4_L5_Disc_Herniation",
    "L4_L5_Disc_Herniation_Evidence",
    "L4_L5_Disc_Bulge",
    "L4_L5_Disc_Bulge_Evidence",
    "L4_L5_Lumbar_Spinal_Stenosis",
    "L4_L5_Lumbar_Spinal_Stenosis_Evidence",
    "L5_S1_Disc_Herniation",
    "L5_S1_Disc_Herniation_Evidence",
    "L5_S1_Disc_Bulge",
    "L5_S1_Disc_Bulge_Evidence",
    "L5_S1_Lumbar_Spinal_Stenosis",
    "L5_S1_Lumbar_Spinal_Stenosis_Evidence",
]

def empty_flat_dict() -> Dict[str, Optional[str]]:
    """Return a dictionary of all extraction columns populated with None."""
    return {col: None for col in ALL_EXTRACTION_COLUMNS}
