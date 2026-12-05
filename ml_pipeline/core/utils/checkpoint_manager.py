"""
src/core/utils/checkpoint_manager.py
-----------------------------------
[Cụm Core > Utils: Quản lý Checkpoint]
Lõi quản lý trạng thái tải dữ liệu, ghi nguyên tử và chống trùng lặp.
"""

import os
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

from ml_pipeline.core.config.settings import DEFAULT_CHECKPOINT_FILE


class CheckpointManager:
    """Quản lý trạng thái checkpoint cho quá trình crawl dữ liệu."""

    def __init__(self, checkpoint_path: Optional[Path] = None):
        self.path = checkpoint_path or DEFAULT_CHECKPOINT_FILE
        self.state: Dict[str, Any] = {
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "tasks": {},
            "summary": {
                "total_completed": 0,
                "total_records": 0,
                "total_bytes": 0,
            }
        }
        self.load()

    def load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.state = json.load(f)
            except Exception as e:
                print(f"[!] Warning reading checkpoint: {e}")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_at"] = datetime.utcnow().isoformat()
        temp_file = self.path.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
        shutil.move(temp_file, self.path)

    def is_completed(self, task_key: str) -> bool:
        task = self.state.get("tasks", {}).get(task_key)
        if task and task.get("status") == "completed":
            file_path = task.get("filepath")
            if file_path and os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                return True
        return False

    def mark_started(self, task_key: str, metadata: dict):
        if "tasks" not in self.state:
            self.state["tasks"] = {}
        self.state["tasks"][task_key] = {
            **metadata,
            "status": "in_progress",
            "started_at": datetime.utcnow().isoformat(),
        }
        self.save()

    def mark_completed(self, task_key: str, filepath: str, records: int, bytes_size: int, metadata: dict = None):
        metadata = metadata or {}
        self.state["tasks"][task_key] = {
            **self.state["tasks"].get(task_key, {}),
            **metadata,
            "status": "completed",
            "filepath": str(filepath),
            "records": records,
            "bytes_size": bytes_size,
            "completed_at": datetime.utcnow().isoformat(),
        }
        completed_tasks = [t for t in self.state["tasks"].values() if t.get("status") == "completed"]
        self.state["summary"]["total_completed"] = len(completed_tasks)
        self.state["summary"]["total_records"] = sum(t.get("records", 0) for t in completed_tasks)
        self.state["summary"]["total_bytes"] = sum(t.get("bytes_size", 0) for t in completed_tasks)
        self.save()

    def mark_failed(self, task_key: str, error: str):
        if task_key in self.state.get("tasks", {}):
            self.state["tasks"][task_key]["status"] = "failed"
            self.state["tasks"][task_key]["error"] = str(error)
            self.state["tasks"][task_key]["failed_at"] = datetime.utcnow().isoformat()
            self.save()

    def get_summary(self) -> dict:
        return self.state.get("summary", {})
