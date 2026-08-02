"""
PaddleOCR Local File Processor
===========================================
Utility module: Configuration Loader
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional


# Default config values (used when config.yaml is not found)
_DEFAULTS: Dict[str, Any] = {
    "ocr": {
        "language": "en",
        "use_angle_cls": True,
        "use_gpu": False,
        "confidence_threshold": 0.5,
        "det_model_dir": None,
        "rec_model_dir": None,
        "cls_model_dir": None,
        "show_log": False,
    },
    "pdf": {
        "dpi": 300,
        "page_range": None,
        "image_format": "png",
    },
    "preprocessing": {
        "enabled": True,
        "grayscale": True,
        "denoise": False,
        "deskew": False,
        "contrast_enhance": False,
        "resize_factor": 1.0,
    },
    "postprocessing": {
        "enabled": True,
        "remove_extra_whitespace": True,
        "remove_empty_lines": True,
        "min_line_length": 2,
    },
    "output": {
        "formats": ["txt", "json"],
        "include_confidence": True,
        "include_bounding_boxes": False,
        "encoding": "utf-8",
        "overwrite": True,
    },
    "batch": {
        "max_workers": 4,
        "supported_extensions": [".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"],
    },
    "paths": {
        "input_dir": "input",
        "output_dir": "output",
        "temp_dir": None,
    },
    "logging": {
        "level": "INFO",
        "log_file": "logs/ocr-processor.log",
        "max_size_mb": 10,
        "backup_count": 5,
        "console_output": True,
    },
}


class Config:
    """
    Configuration manager - loads from YAML file and merges with defaults.
    Access values using dot notation: config.ocr.language
    """

    def __init__(self, config_path: Optional[str] = None):
        self._data = self._deep_copy(_DEFAULTS)
        if config_path:
            self._load_yaml(config_path)
        else:
            # Search for config.yaml in project root
            auto_path = self._find_config_file()
            if auto_path:
                self._load_yaml(auto_path)

    def _find_config_file(self) -> Optional[str]:
        """Walk up directories to find config.yaml"""
        search_dir = Path(__file__).parent
        for _ in range(4):  # search up to 4 levels up
            candidate = search_dir / "config.yaml"
            if candidate.exists():
                return str(candidate)
            search_dir = search_dir.parent
        return None

    def _load_yaml(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        self._data = self._deep_merge(self._data, user_config)

    @staticmethod
    def _deep_copy(d: Dict) -> Dict:
        import copy
        return copy.deepcopy(d)

    @staticmethod
    def _deep_merge(base: Dict, override: Dict) -> Dict:
        result = dict(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Config._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def get(self, *keys: str, default: Any = None) -> Any:
        """Get nested config value: config.get('ocr', 'language')"""
        node = self._data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    # Convenience accessors
    @property
    def ocr(self) -> Dict:
        return self._data.get("ocr", {})

    @property
    def pdf(self) -> Dict:
        return self._data.get("pdf", {})

    @property
    def preprocessing(self) -> Dict:
        return self._data.get("preprocessing", {})

    @property
    def postprocessing(self) -> Dict:
        return self._data.get("postprocessing", {})

    @property
    def output(self) -> Dict:
        return self._data.get("output", {})

    @property
    def batch(self) -> Dict:
        return self._data.get("batch", {})

    @property
    def paths(self) -> Dict:
        return self._data.get("paths", {})

    @property
    def logging_cfg(self) -> Dict:
        return self._data.get("logging", {})


# Singleton instance
_config_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """Get or create the global Config singleton."""
    global _config_instance
    if _config_instance is None or config_path:
        _config_instance = Config(config_path)
    return _config_instance

