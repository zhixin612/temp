from importlib import import_module


def autopatch_all() -> None:
    try:
        import_module("cuda_memory.integration.autopatch")
    except Exception:
        print(Exception)
        exit(0)


autopatch_all()