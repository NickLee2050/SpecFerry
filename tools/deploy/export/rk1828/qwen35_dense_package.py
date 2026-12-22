"""Compatibility entry for qwen35.dense_package."""

from .qwen35.dense_package import main, pack, read_base, validate_layer

__all__ = ["read_base", "validate_layer", "pack", "main"]

if __name__ == "__main__":
    main()
