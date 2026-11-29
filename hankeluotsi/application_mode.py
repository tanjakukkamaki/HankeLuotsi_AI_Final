"""Per-script provider policy; legacy applications and CLI tools keep their defaults."""
from contextlib import contextmanager
from contextvars import ContextVar


_mistral_only = ContextVar("hankeluotsi_mistral_only", default=False)


def mistral_only_active():
    return _mistral_only.get()


@contextmanager
def mistral_only_prototype():
    """Do not mutate process environment or another Streamlit session's policy."""
    token = _mistral_only.set(True)
    try:
        yield
    finally:
        _mistral_only.reset(token)


def resolve_provider(provider=None):
    if provider is None:
        provider = "mistral" if mistral_only_active() else "local"
    if provider not in {"local", "mistral"}:
        raise ValueError("Unknown provider")
    if mistral_only_active() and provider != "mistral":
        raise ValueError("This prototype uses Mistral only. Local generation is unavailable.")
    return provider
