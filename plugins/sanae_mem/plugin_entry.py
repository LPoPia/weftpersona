from sanae_mem.governance.runtime_registry import resolve_active_provider as resolve_active_provider
from sanae_mem.runtime.hooks import register_home_policies
from .config_schema import CONFIG_SCHEMA as CONFIG_SCHEMA
from .infra.host_bridge import PluginRegistration
from .runtime.provider_wiring import known_inbound_images as known_inbound_images
from .provider import SanaeMemProvider as SanaeMemProvider
from .runtime.hooks import register_runtime_hooks
from .governance.source_intake import submit_source_material as submit_source_material


def register(ctx: PluginRegistration[SanaeMemProvider]) -> None:
    provider = SanaeMemProvider()
    ctx.register_memory_provider(provider)
    # Both discovery and the public import share one home policy registry.
    register_runtime_hooks(ctx, provider, register_home_policies)
