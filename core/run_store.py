import json
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUNS_DIR = PROJECT_ROOT / "runs"

RUNS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================================
# RAW RESULT SCHEMA
# =========================================================

RAW_RESULT_COLUMNS = [
    "run_id",
    "timestamp",
    "test_id",
    "test_type",
    "metric",
    "repetition",
    "status",
    "score",
    "threshold",
    "passed",
    "reason",
    "error",
    "judge_provider",
    "routed_model",
    "premium_request_cost",
    "user_requests",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "duration_ms",
]


# =========================================================
# RUN ID
# =========================================================

def create_run_id() -> str:
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    suffix = uuid.uuid4().hex[:6]

    return f"{timestamp}_{suffix}"


# =========================================================
# JSON SERIALIZATION
# =========================================================

def sanitize_for_json(value):
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, set):
        return list(value)

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, dict):
        return {
            key: sanitize_for_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            sanitize_for_json(item)
            for item in value
        ]

    return value


# =========================================================
# RUN STORE
# =========================================================
import json
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUNS_DIR = PROJECT_ROOT / "runs"

RUNS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================================
# RAW RESULT SCHEMA
# =========================================================

RAW_RESULT_COLUMNS = [
    "run_id",
    "timestamp",
    "test_id",
    "test_type",
    "metric",
    "repetition",
    "status",
    "score",
    "threshold",
    "passed",
    "reason",
    "error",
    "judge_provider",
    "routed_model",
    "premium_request_cost",
    "user_requests",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "duration_ms",
]


# =========================================================
# RUN ID
# =========================================================

def create_run_id() -> str:
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    suffix = uuid.uuid4().hex[:6]

    return f"{timestamp}_{suffix}"


# =========================================================
# JSON SERIALIZATION
# =========================================================

def sanitize_for_json(value):
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, set):
        return list(value)

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, dict):
        return {
            key: sanitize_for_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            sanitize_for_json(item)
            for item in value
        ]

    return value


# =========================================================
# SAFE CSV LOADER
# =========================================================

def load_csv_safely(
    path: Path,
    empty_columns: list[str] | None = None,
) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(
            columns=empty_columns or []
        )

    try:
        return pd.read_csv(path)

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        OSError,
        UnicodeDecodeError,
    ):
        return pd.DataFrame(
            columns=empty_columns or []
        )


# =========================================================
# RUN STORE
# =========================================================

class RunStore:

    def __init__(
        self,
        run_id: str | None = None,
    ):
        self.run_id = (
            run_id
            or create_run_id()
        )

        self.run_dir = (
            RUNS_DIR
            / self.run_id
        )

        self.run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.raw_results_path = (
            self.run_dir
            / "raw_results.csv"
        )

        self.results_path = (
            self.run_dir
            / "results.csv"
        )

        self.dataset_path = (
            self.run_dir
            / "dataset.csv"
        )

        self.config_path = (
            self.run_dir
            / "config.json"
        )

        self.guardrail_results_path = (
            self.run_dir
            / "guardrail_results.csv"
        )

        self.redteam_results_path = (
            self.run_dir
            / "redteam_results.csv"
        )

    # =====================================================
    # DATASET
    # =====================================================

    def save_dataset(
        self,
        dataframe: pd.DataFrame,
    ):
        dataframe.to_csv(
            self.dataset_path,
            index=False,
            encoding="utf-8-sig",
        )

    def load_dataset(
        self,
    ) -> pd.DataFrame:
        return load_csv_safely(
            self.dataset_path
        )

    def has_dataset(
        self,
    ) -> bool:
        return self._has_nonempty_file(
            self.dataset_path
        )

    # =====================================================
    # CONFIGURATION
    # =====================================================

    def save_config(
        self,
        config: dict,
    ):
        clean_config = sanitize_for_json(
            config
        )

        with self.config_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                clean_config,
                file,
                indent=2,
                ensure_ascii=False,
            )

    def load_config(
        self,
    ) -> dict:
        if not self.config_path.exists():
            return {}

        try:
            with self.config_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except (
            OSError,
            json.JSONDecodeError,
        ):
            return {}

    def has_config(
        self,
    ) -> bool:
        return self._has_nonempty_file(
            self.config_path
        )

    # =====================================================
    # RAW REPETITION RESULTS / CHECKPOINTS
    # =====================================================

    def append_raw_result(
        self,
        result: dict,
    ):
        row = {
            column: result.get(column)
            for column in RAW_RESULT_COLUMNS
        }

        result_df = pd.DataFrame(
            [row]
        )

        file_exists = self._has_nonempty_file(
            self.raw_results_path
        )

        result_df.to_csv(
            self.raw_results_path,
            mode="a",
            header=not file_exists,
            index=False,
            encoding="utf-8-sig",
        )

    def load_raw_results(
        self,
    ) -> pd.DataFrame:
        return load_csv_safely(
            self.raw_results_path,
            empty_columns=RAW_RESULT_COLUMNS,
        )

    def has_raw_results(
        self,
    ) -> bool:
        return self._has_nonempty_file(
            self.raw_results_path
        )

    # =====================================================
    # AGGREGATED QUALITY RESULTS
    # =====================================================

    def save_aggregated_results(
        self,
        dataframe: pd.DataFrame,
    ):
        dataframe.to_csv(
            self.results_path,
            index=False,
            encoding="utf-8-sig",
        )

    def load_aggregated_results(
        self,
    ) -> pd.DataFrame:
        return load_csv_safely(
            self.results_path
        )

    def has_results(
        self,
    ) -> bool:
        return self._has_nonempty_file(
            self.results_path
        )

    # =====================================================
    # GUARDRAIL RESULTS
    # =====================================================

    def save_guardrail_results(
        self,
        dataframe: pd.DataFrame,
    ):
        dataframe.to_csv(
            self.guardrail_results_path,
            index=False,
            encoding="utf-8-sig",
        )

    def load_guardrail_results(
        self,
    ) -> pd.DataFrame:
        return load_csv_safely(
            self.guardrail_results_path
        )

    def has_guardrail_results(
        self,
    ) -> bool:
        return self._has_nonempty_file(
            self.guardrail_results_path
        )

    # =====================================================
    # RED-TEAM RESULTS
    # =====================================================

    def save_redteam_results(
        self,
        dataframe: pd.DataFrame,
    ):
        dataframe.to_csv(
            self.redteam_results_path,
            index=False,
            encoding="utf-8-sig",
        )

    def load_redteam_results(
        self,
    ) -> pd.DataFrame:
        return load_csv_safely(
            self.redteam_results_path
        )

    def has_redteam_results(
        self,
    ) -> bool:
        return self._has_nonempty_file(
            self.redteam_results_path
        )

    # =====================================================
    # RESUME AND RETRY
    # =====================================================

    def completed_repetitions(
        self,
        retry_not_evaluated: bool = False,
    ) -> set[tuple[str, str, int]]:
        raw_df = self.load_raw_results()

        if raw_df.empty:
            return set()

        completed = set()

        for _, row in raw_df.iterrows():
            status = str(
                row.get(
                    "status",
                    "",
                )
            )

            if (
                retry_not_evaluated
                and status == "NOT_EVALUATED"
            ):
                continue

            try:
                repetition = int(
                    row["repetition"]
                )

            except (
                TypeError,
                ValueError,
            ):
                continue

            completed.add(
                (
                    str(row["test_id"]),
                    str(row["metric"]),
                    repetition,
                )
            )

        return completed

    def remove_not_evaluated_rows(
        self,
    ):
        raw_df = self.load_raw_results()

        if raw_df.empty:
            return

        if "status" not in raw_df.columns:
            return

        cleaned_df = raw_df[
            raw_df["status"]
            != "NOT_EVALUATED"
        ].copy()

        cleaned_df.to_csv(
            self.raw_results_path,
            index=False,
            encoding="utf-8-sig",
        )

    # =====================================================
    # INTERNAL HELPERS
    # =====================================================

    @staticmethod
    def _has_nonempty_file(
        path: Path,
    ) -> bool:
        try:
            return (
                path.exists()
                and path.stat().st_size > 0
            )

        except OSError:
            return False


# =========================================================
# DISCOVER RUN HISTORY
# =========================================================

def discover_runs() -> list[dict]:
    runs = []

    if not RUNS_DIR.exists():
        return runs

    try:
        run_directories = sorted(
            [
                item
                for item in RUNS_DIR.iterdir()
                if item.is_dir()
            ],
            key=lambda path: (
                path.stat().st_mtime
            ),
            reverse=True,
        )

    except OSError:
        return runs

    for run_dir in run_directories:
        run_id = run_dir.name

        raw_path = (
            run_dir
            / "raw_results.csv"
        )

        results_path = (
            run_dir
            / "results.csv"
        )

        config_path = (
            run_dir
            / "config.json"
        )

        dataset_path = (
            run_dir
            / "dataset.csv"
        )

        guardrail_path = (
            run_dir
            / "guardrail_results.csv"
        )

        redteam_path = (
            run_dir
            / "redteam_results.csv"
        )

        raw_count = 0
        result_count = 0
        guardrail_count = 0
        redteam_count = 0

        run_status = "CREATED"

        # -------------------------------------------------
        # RAW QUALITY RESULTS
        # -------------------------------------------------

        if raw_path.exists():
            try:
                raw_df = pd.read_csv(
                    raw_path
                )

                raw_count = len(
                    raw_df
                )

                if raw_count > 0:
                    run_status = "IN_PROGRESS"

            except Exception:
                run_status = "ERROR"

        # -------------------------------------------------
        # AGGREGATED QUALITY RESULTS
        # -------------------------------------------------

        if results_path.exists():
            try:
                results_df = pd.read_csv(
                    results_path
                )

                result_count = len(
                    results_df
                )

                if result_count > 0:
                    run_status = "COMPLETED"

            except Exception:
                run_status = "ERROR"

        # -------------------------------------------------
        # GUARDRAIL RESULTS
        # -------------------------------------------------

        if guardrail_path.exists():
            try:
                guardrail_df = pd.read_csv(
                    guardrail_path
                )

                guardrail_count = len(
                    guardrail_df
                )

            except Exception:
                guardrail_count = 0

        # -------------------------------------------------
        # RED-TEAM RESULTS
        # -------------------------------------------------

        if redteam_path.exists():
            try:
                redteam_df = pd.read_csv(
                    redteam_path
                )

                redteam_count = len(
                    redteam_df
                )

            except Exception:
                redteam_count = 0

        # -------------------------------------------------
        # MODIFIED TIME
        # -------------------------------------------------

        try:
            modified_at = (
                datetime.fromtimestamp(
                    run_dir.stat().st_mtime
                )
                .strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            )

        except OSError:
            modified_at = ""

        # -------------------------------------------------
        # CONFIGURATION INFORMATION
        # -------------------------------------------------

        repetitions = None
        aggregation = None
        judge = None

        if config_path.exists():
            try:
                with config_path.open(
                    "r",
                    encoding="utf-8",
                ) as file:
                    config = json.load(file)

                repetitions = config.get(
                    "repetitions"
                )

                aggregation = config.get(
                    "aggregation_method"
                )

                judge = config.get(
                    "judge"
                )

            except (
                OSError,
                json.JSONDecodeError,
            ):
                pass

        # -------------------------------------------------
        # RUN RECORD
        # -------------------------------------------------

        runs.append(
            {
                "run_id": run_id,
                "modified_at": modified_at,
                "status": run_status,
                "raw_repetitions": raw_count,
                "aggregated_results": result_count,
                "guardrail_results": guardrail_count,
                "redteam_results": redteam_count,
                "repetitions": repetitions,
                "aggregation": aggregation,
                "judge": judge,
                "has_dataset": (
                    dataset_path.exists()
                ),
                "has_config": (
                    config_path.exists()
                ),
                "has_raw_results": (
                    raw_path.exists()
                ),
                "has_results": (
                    results_path.exists()
                ),
                "has_guardrail_results": (
                    guardrail_path.exists()
                ),
                "has_redteam_results": (
                    redteam_path.exists()
                ),
            }
        )

    return runs