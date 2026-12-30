# Bootstrap independently of build/specferry, including versioned distribution toolchains.
SHELL := /bin/bash
RUST_BIN ?= $(shell if command -v cargo >/dev/null && command -v rustc >/dev/null; then \
  dirname "$$(command -v cargo)"; else \
  for dir in $$(printf '%s\n' /usr/lib/rust-*/bin | sort -Vr); do \
    if [[ -x $$dir/cargo && -x $$dir/rustc ]]; then echo "$$dir"; break; fi; done; fi)
ifneq ($(RUST_BIN),)
export PATH := $(RUST_BIN):$(PATH)
endif
ifneq ($(wildcard .cache/specferry/cargo/registry),)
export CARGO_HOME ?= $(CURDIR)/.cache/specferry/cargo
endif

export FILTER
.PHONY: cli cli-debug test-cli
cli cli-debug test-cli:
	@for d in build build/intermediate build/intermediate/cargo; do \
	  if [[ -L $$d ]]; then echo "Refusing linked build path: $$d" >&2; exit 1; fi; done
	@cargo run --quiet --release --locked -p specferry-build -- $@
