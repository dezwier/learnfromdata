"""Settings an admin changes without a deploy (see learnfromdata shared/config/SPEC.md)."""
from .config import Config, ConfigError, Setting, config_tables, min_app_version

__all__ = ["Config", "ConfigError", "Setting", "config_tables", "min_app_version"]
