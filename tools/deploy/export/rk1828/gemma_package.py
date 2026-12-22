"""Compatibility entry for gemma4.package."""

from .gemma4.package import main, moe_history_shape, pack, place_fixed_kv

__all__ = ["moe_history_shape", "place_fixed_kv", "pack", "main"]

if __name__ == "__main__":
    main()
