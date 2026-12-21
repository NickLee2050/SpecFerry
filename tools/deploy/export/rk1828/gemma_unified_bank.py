"""Compatibility entry for gemma4.unified_bank."""

from .gemma4.unified_bank import main, pack, pair_cost, split_head_cost, validate_layer

__all__ = ["validate_layer", "split_head_cost", "pair_cost", "pack", "main"]

if __name__ == "__main__":
    main()
