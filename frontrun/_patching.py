"""Shared helpers for monkey-patching methods and restoring originals."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PatchRecord = tuple[Any, str, Any]

_INHERITED: Any = object()


def wrap_method_metadata(wrapper: Any, original: Any, *, name: str | None = None) -> Any:
    """Copy method metadata from *original* onto *wrapper*.

    The project only relies on ``__name__`` and ``__qualname__`` staying stable
    for introspection and tests, so we keep the helper minimal.
    """
    wrapper.__name__ = name or getattr(original, "__name__", getattr(wrapper, "__name__", "patched"))
    wrapper.__qualname__ = getattr(original, "__qualname__", wrapper.__name__)
    return wrapper


def patch_method(
    target: Any,
    attr_name: str,
    *,
    originals: dict[tuple[Any, str], Any],
    patches: list[PatchRecord],
    make_wrapper: Callable[[Any], Any],
) -> bool:
    """Patch ``target.attr_name`` once and remember the original.

    Preserves inherited attributes (restored via ``delattr`` so subclasses are
    not permanently polluted) and raw descriptors (``classmethod``,
    ``staticmethod``) stored directly in ``target.__dict__``.

    Returns ``True`` when a patch was installed and ``False`` when the target
    was missing or already patched.
    """
    key = (target, attr_name)
    if key in originals:
        return False

    own_dict = getattr(target, "__dict__", None)
    if own_dict is not None and attr_name in own_dict:
        raw_original = own_dict[attr_name]
        wrapped_input = raw_original
    else:
        resolved = getattr(target, attr_name, None)
        if resolved is None:
            return False
        raw_original = _INHERITED
        wrapped_input = resolved

    setattr(target, attr_name, make_wrapper(wrapped_input))
    originals[key] = wrapped_input
    patches.append((target, attr_name, raw_original))
    return True


def restore_patches(patches: list[PatchRecord]) -> None:
    """Restore a sequence of ``(target, attr_name, original)`` patches in LIFO order."""
    for target, attr_name, original in reversed(patches):
        if original is _INHERITED:
            try:
                delattr(target, attr_name)
            except AttributeError:
                pass
        else:
            setattr(target, attr_name, original)
