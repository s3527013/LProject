"""Flat JSON Schema definition and native json.loads() parser (binary: PRESENT, ABSENT)."""

import json
from typing import Any, Dict, List, Optional

CODE_TO_STATUS: Dict[str, str] = {
    "P": "PRESENT",
    "A": "ABSENT",
}

KEY_TO_COLUMN: Dict[str, str] = {
    "L3_L4_H": "L3_L4_Disc_Herniation",
    "L3_L4_B": "L3_L4_Disc_Bulge",
    "L3_L4_S": "L3_L4_Lumbar_Spinal_Stenosis",
    "L4_L5_H": "L4_L5_Disc_Herniation",
    "L4_L5_B": "L4_L5_Disc_Bulge",
    "L4_L5_S": "L4_L5_Lumbar_Spinal_Stenosis",
    "L5_S1_H": "L5_S1_Disc_Herniation",
    "L5_S1_B": "L5_S1_Disc_Bulge",
    "L5_S1_S": "L5_S1_Lumbar_Spinal_Stenosis",
}

SLOT_COLUMNS: List[str] = list(KEY_TO_COLUMN.values())

CLASSIFICATION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": list(KEY_TO_COLUMN.keys()),
    "properties": {
        key: {"type": "string", "enum": ["P", "A"]}
        for key in KEY_TO_COLUMN
    },
}


def parse_classification_json(raw_output: str) -> Dict[str, Optional[str]]:
    """Parse grammar-enforced JSON string into the 9 named lumbar pathology columns."""
    start = raw_output.find("{")
    end = raw_output.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in output: {raw_output!r}")

    data = json.loads(raw_output[start : end + 1])
    return {
        col_name: CODE_TO_STATUS[data[short_key]]
        for short_key, col_name in KEY_TO_COLUMN.items()
    }


def empty_classification_dict() -> Dict[str, Optional[str]]:
    """Return a fallback dictionary with all 9 classification columns set to None."""
    return {col: None for col in SLOT_COLUMNS}
