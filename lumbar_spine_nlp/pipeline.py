import json
import time
import pandas as pd
from .config import AppConfig
from .engines import BaseLLMEngine, build_engine

DEFAULT_SYSTEM_PROMPT = (
    "You are a clinical NLP assistant extracting structured lumbar spine findings "
    "from radiology reports. Return valid JSON only."
)


class ClinicalExtractionPipeline:
    def __init__(
        self,
        config: AppConfig,
        engine: BaseLLMEngine | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.config = config
        self.engine = engine or build_engine(config)
        self.system_prompt = system_prompt

    def _extract_single(self, report_text: str) -> dict | str:
        last_error = None
        for attempt in range(self.config.max_retries + 1):
            try:
                raw = self.engine.generate(
                    prompt=report_text,
                    system_prompt=self.system_prompt,
                )
                cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
                return json.loads(cleaned)
            except Exception as exc:
                last_error = exc
                time.sleep(0.5 * (attempt + 1))
        return {"error": str(last_error), "raw_text": report_text}

    def run(self, text_column: str | None = None) -> list[dict]:
        df = pd.read_excel(self.config.input_excel_path)
        col = text_column or df.columns[0]

        results = []
        self.config.output_json_path.parent.mkdir(parents=True, exist_ok=True)

        for idx, row in df.iterrows():
            report_text = str(row[col])
            extracted = self._extract_single(report_text)
            results.append({"row_index": int(idx), "extraction": extracted})

            if (idx + 1) % self.config.checkpoint_interval == 0:
                self._save(results)

        self._save(results)
        return results

    def _save(self, results: list[dict]) -> None:
        with open(self.config.output_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
