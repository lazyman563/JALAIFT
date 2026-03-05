"""
jalaift/training/pipeline.py
-----------------------------
TrainingPipeline — A customizable data pipeline for training your AI.

JALAIFT doesn't train models itself. Instead, it gives you:
- A structured way to define training stages
- Dataset loading, preprocessing, and splitting utilities
- Hook points to plug in your training framework (PyTorch, TF, sklearn...)
- Experiment tracking via a simple log system

Think of it as a directed graph of stages you define.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import json
import time
import logging
import random

logger = logging.getLogger("jalaift.training")


# ------------------------------------------------------------------ #
#  DATASET                                                             #
# ------------------------------------------------------------------ #

class Dataset:
    """
    A simple wrapper around training data.

    Supports:
    - Loading from list of dicts
    - Train/val/test splitting
    - Shuffling and batching
    - Simple preprocessing transforms

    Example
    -------
    >>> data = [{"input": "Hi", "output": "Hello!"}, ...]
    >>> ds = Dataset(data)
    >>> train, val, test = ds.split(0.8, 0.1, 0.1)
    """

    def __init__(self, data: List[Dict[str, Any]], name: str = "dataset"):
        self.data = data
        self.name = name
        self._transforms: List[Callable] = []

    def add_transform(self, fn: Callable[[Dict], Dict]) -> "Dataset":
        """Add a preprocessing function applied to each sample."""
        self._transforms.append(fn)
        return self

    def apply_transforms(self) -> "Dataset":
        """Apply all registered transforms to the dataset."""
        for transform in self._transforms:
            self.data = [transform(sample) for sample in self.data]
        logger.info(f"[Dataset] Applied {len(self._transforms)} transforms.")
        return self

    def shuffle(self, seed: Optional[int] = None) -> "Dataset":
        if seed is not None:
            random.seed(seed)
        random.shuffle(self.data)
        return self

    def split(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
    ) -> Tuple["Dataset", "Dataset", "Dataset"]:
        """Split into train / val / test datasets."""
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"

        n = len(self.data)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        return (
            Dataset(self.data[:train_end], f"{self.name}_train"),
            Dataset(self.data[train_end:val_end], f"{self.name}_val"),
            Dataset(self.data[val_end:], f"{self.name}_test"),
        )

    def batch(self, batch_size: int) -> List[List[Dict]]:
        """Yield batches of size batch_size."""
        return [
            self.data[i:i + batch_size]
            for i in range(0, len(self.data), batch_size)
        ]

    @classmethod
    def from_jsonl(cls, path: str, name: str = "dataset") -> "Dataset":
        """Load a .jsonl file where each line is a JSON object."""
        with open(path, "r") as f:
            data = [json.loads(line) for line in f if line.strip()]
        logger.info(f"[Dataset] Loaded {len(data)} samples from {path}")
        return cls(data, name)

    @classmethod
    def from_pairs(cls, inputs: List[str], outputs: List[str]) -> "Dataset":
        """Build from parallel input/output lists."""
        assert len(inputs) == len(outputs), "inputs and outputs must be same length"
        data = [{"input": i, "output": o} for i, o in zip(inputs, outputs)]
        return cls(data)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"<Dataset name='{self.name}' size={len(self.data)}>"


# ------------------------------------------------------------------ #
#  PIPELINE STAGE                                                      #
# ------------------------------------------------------------------ #

class Stage:
    """A single step in the training pipeline."""

    def __init__(self, name: str, fn: Callable, config: Optional[Dict] = None):
        self.name = name
        self.fn = fn
        self.config = config or {}
        self.enabled = True

    def run(self, data: Any) -> Any:
        if not self.enabled:
            logger.info(f"[Stage] '{self.name}' skipped (disabled).")
            return data
        logger.info(f"[Stage] Running '{self.name}'...")
        return self.fn(data, **self.config)


# ------------------------------------------------------------------ #
#  TRAINING PIPELINE                                                   #
# ------------------------------------------------------------------ #

class TrainingPipeline:
    """
    A composable pipeline for training JALAIFT-based AIs.

    Define stages sequentially. Each stage receives the output
    of the previous one, making it easy to chain preprocessing,
    training, evaluation, and export steps.

    Example
    -------
    >>> pipeline = TrainingPipeline(name="MyTraining")
    >>> pipeline.add_stage("preprocess", my_preprocess_fn)
    >>> pipeline.add_stage("train",      my_train_fn, config={"epochs": 5})
    >>> pipeline.add_stage("evaluate",   my_eval_fn)
    >>> results = pipeline.run(dataset)
    """

    def __init__(self, name: str = "jalaift-pipeline"):
        self.name = name
        self.stages: List[Stage] = []
        self.logs: List[Dict[str, Any]] = []
        self._on_stage_complete: List[Callable] = []

    def add_stage(
        self,
        name: str,
        fn: Callable,
        config: Optional[Dict] = None,
    ) -> "TrainingPipeline":
        """Add a stage to the pipeline."""
        self.stages.append(Stage(name, fn, config))
        logger.info(f"[Pipeline] Stage '{name}' added.")
        return self  # chainable

    def disable_stage(self, name: str) -> None:
        """Disable a stage without removing it."""
        for stage in self.stages:
            if stage.name == name:
                stage.enabled = False

    def on_stage_complete(self, fn: Callable) -> None:
        """Register a callback called after each stage."""
        self._on_stage_complete.append(fn)

    def run(self, initial_data: Any) -> Any:
        """
        Execute the pipeline sequentially.

        Parameters
        ----------
        initial_data : any
            Typically a Dataset, but can be anything.

        Returns
        -------
        any
            The output of the final stage.
        """
        data = initial_data
        run_log = {
            "pipeline": self.name,
            "started_at": time.time(),
            "stages": [],
        }

        logger.info(f"[Pipeline] '{self.name}' starting with {len(self.stages)} stages.")

        for stage in self.stages:
            t0 = time.time()
            try:
                data = stage.run(data)
                elapsed = round((time.time() - t0) * 1000, 2)
                entry = {"stage": stage.name, "status": "ok", "ms": elapsed}
                logger.info(f"[Pipeline] '{stage.name}' done in {elapsed}ms")
            except Exception as e:
                elapsed = round((time.time() - t0) * 1000, 2)
                entry = {"stage": stage.name, "status": "error", "error": str(e), "ms": elapsed}
                logger.error(f"[Pipeline] '{stage.name}' failed: {e}")
                run_log["stages"].append(entry)
                run_log["status"] = "failed"
                self.logs.append(run_log)
                raise

            run_log["stages"].append(entry)

            for cb in self._on_stage_complete:
                cb(stage.name, data)

        run_log["status"] = "completed"
        run_log["finished_at"] = time.time()
        self.logs.append(run_log)

        logger.info(f"[Pipeline] '{self.name}' completed successfully.")
        return data

    def summary(self) -> str:
        lines = [f"Pipeline: {self.name}", f"Stages ({len(self.stages)}):"]
        for i, s in enumerate(self.stages, 1):
            status = "✓" if s.enabled else "✗ (disabled)"
            lines.append(f"  {i}. {s.name} [{status}]")
        return "\n".join(lines)
