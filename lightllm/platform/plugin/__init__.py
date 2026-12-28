from lightllm.platform.plugin.loader import load_plugins, plugin_registration
from lightllm.utils.envs_utils import get_env_start_args


def configure_plugins() -> None:
    start_args = get_env_start_args()
    with plugin_registration():
        load_plugins(
            plugin_kind="ops",
            entry_point_group="lightllm.ops_plugin",
            raw_names=start_args.extra_ops,
        )
        load_plugins(
            plugin_kind="att",
            entry_point_group="lightllm.att_plugin",
            raw_names=start_args.extra_att,
        )
