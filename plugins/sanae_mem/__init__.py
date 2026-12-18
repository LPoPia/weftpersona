import sys
from datetime import datetime as datetime
from datetime import timedelta as timedelta
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .runtime.provider import SanaeMemProvider as SanaeMemProvider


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


def _public_package(plugin_dir: Path) -> ModuleType | None:
    # The host loads under its own namespace and keeps the plugin parent off
    # sys.path. Let Python perform one ordinary import under the public name.
    finder = _PublicPackageFinder(plugin_dir.parent)
    sys.meta_path.insert(0, finder)
    try:
        public = import_module("sanae_mem")
    finally:
        sys.meta_path.remove(finder)

    public_path = getattr(public, "__file__", None)
    return (
        public
        if public_path and Path(public_path).resolve().parent == plugin_dir
        else None
    )


_public = (
    _public_package(Path(__file__).resolve().parent)
    if __name__ != "sanae_mem"
    else None
)
if _public is not None:
    if not TYPE_CHECKING:
        SanaeMemProvider = _public.SanaeMemProvider
    SourceIntakeBadge = _public.SourceIntakeBadge
    integrations = _public.integrations
    known_inbound_images = _public.known_inbound_images
    register = _public.register
    register_source_intake = _public.register_source_intake
    register_source_plugin = _public.register_source_plugin
    submit_source_material = _public.submit_source_material
    _owner_key = _public._owner_key
else:
    from . import integrations as integrations
    from .infra.host_bridge import PluginRegistration
    from .infra.textutil import _owner_key as _owner_key
    from .integrations import (
        SourceIntakeBadge,
        register_source_intake,
        register_source_plugin,
    )
    from .runtime.hooks import register_runtime_hooks
    from .runtime.provider import SanaeMemProvider as _Provider
    from .runtime.provider import known_inbound_images
    from .source_intake import submit_source_material

    if not TYPE_CHECKING:
        SanaeMemProvider = _Provider

    def register(ctx: PluginRegistration[_Provider]) -> None:
        provider = _Provider()
        ctx.register_memory_provider(provider)
        register_runtime_hooks(ctx, provider)


__all__ = [
    "SanaeMemProvider",
    "SourceIntakeBadge",
    "known_inbound_images",
    "register",
    "register_source_intake",
    "register_source_plugin",
    "submit_source_material",
]
