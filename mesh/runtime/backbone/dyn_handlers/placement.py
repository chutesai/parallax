"""Q placement lifecycle hook. No new RPC (a descriptor would be a WIRE ask).

Discovery imports this module and calls ``register``. A process without a
placement service leaves the hook unmounted. ``server.py`` and
``run_backbone.py`` are not edited.
"""


def register(dispatcher, context):
    from .control_services import register_service_lifecycle
    service = getattr(context, "placement_service", None)
    if service is None and not hasattr(dispatcher, "context"):
        return
    register_service_lifecycle(dispatcher, context, "placement_service")
