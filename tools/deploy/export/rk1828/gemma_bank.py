"""Compatibility entry for gemma4.bank."""

from .gemma4.bank import e4b_packed, main, paired_plan, reuse_base, reuse_wide_ple, stage_bank

__all__ = ["paired_plan", "e4b_packed", "reuse_base", "reuse_wide_ple", "stage_bank", "main"]

if __name__ == "__main__":
    main()
