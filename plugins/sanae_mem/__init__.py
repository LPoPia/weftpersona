from datetime import datetime as datetime, timedelta as timedelta
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence


class _PublicPackageFinder(MetaPathFinder):
    def __init__(self, parent: Path) -> None:
        self.parent = parent

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname != "sanae_mem" or path is not None:
            return None
        return PathFinder.find_spec(fullname, [str(self.parent)], target)


def import_public_package(plugin_dir: Path) -> None:
    # The host loads under its own namespace and keeps the plugin parent off
    # sys.path. Let Python perform one ordinary import under the public name.
    finder = _PublicPackageFinder(plugin_dir.parent)
    sys.meta_path.append(finder)
    try:
        import_module("sanae_mem")
    finally:
        sys.meta_path.remove(finder)


if __name__ != "sanae_mem":
    import_public_package(Path(__file__).resolve().parent)

from .bilibili_history import BILIBILI_SOURCE
from .infra.source_descriptors import install_builtin_sources

install_builtin_sources(BILIBILI_SOURCE)

from .governance.source_intake import _bind_source_intake_worker, submit_source_material
from .plugin_entry import SanaeMemProvider, known_inbound_images, register
from . import integrations as integrations
from .integrations import SourceIntakeBadge, register_source_intake
from .infra.textutil import _owner_key as _owner_key

_bind_source_intake_worker(SanaeMemProvider)

__all__ = [
    "SanaeMemProvider", "SourceIntakeBadge", "known_inbound_images",
    "register", "register_source_intake", "submit_source_material",
]
