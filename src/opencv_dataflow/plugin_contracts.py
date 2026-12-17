"""Compatibility declarations for trusted Python block plugins."""

PLUGIN_API_VERSION = 1


def validate_contract_version(version, label):
    if type(version) is not int or version < 1:
        raise ValueError(f"{label} must be a positive integer")
    return version


def require_host_plugin_api(module):
    if module is not None and hasattr(module, "DATAFLOW_PLUGIN_API"):
        required = validate_contract_version(
            module.DATAFLOW_PLUGIN_API, "DATAFLOW_PLUGIN_API"
        )
        if required != PLUGIN_API_VERSION:
            location = getattr(module, "__file__", None) or module.__name__
            raise ValueError(
                f"Plugin {location} requires Dataflow plugin API {required}; "
                f"this application provides API {PLUGIN_API_VERSION}."
            )
