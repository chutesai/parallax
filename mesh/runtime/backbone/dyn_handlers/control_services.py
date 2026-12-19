"""J lifecycle discovery hook. No new authority RPC or legacy registration."""


def register(dispatcher, context):
    # Discovery runs only in the positive dynamic instance path, including
    # --dyn-enable with no process env. Close direct SQLite writers as well.
    store = getattr(context, "store", None)
    if store is not None:
        store.dyn_enable = True
    # The relay composition owner supplies the read-only observer and planner
    # election with certified candidate guards and E/I dependencies. Missing dependencies
    # leave the services unmounted; no legacy authority is substituted.
    for name in ("supervisor_service", "planner_service", "opening_service"):
        register_service_lifecycle(dispatcher, context, name)


def register_service_lifecycle(dispatcher, context, name):
    """Resolve at start, after R0 composition, and stop the same instance.

    R0's graph already owns its services. Explicit E0 embeddings retain this
    lifecycle seam, including dependencies supplied after discovery.
    """
    owned = None

    def start():
        nonlocal owned
        if getattr(context, "service_composition", None) is not None:
            return
        service = getattr(context, name, None)
        if service is not None:
            owned = service
            try:
                service.start()
            except BaseException:
                stop()
                raise

    def stop():
        nonlocal owned
        if owned is not None:
            service, owned = owned, None
            service.stop()

    dispatcher.register_lifecycle(start, stop)
