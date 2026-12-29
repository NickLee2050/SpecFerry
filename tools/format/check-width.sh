#!/usr/bin/env bash
# Formatters may leave long literals, macros and shell commands intact.
set -eu
cd "$(git rev-parse --show-toplevel)"

git_options=()
if (( $# )); then
  git_options=(--literal-pathspecs)
else
  set -- '*.c' '*.cc' '*.cpp' '*.cxx' '*.h' '*.hh' '*.hpp' '*.hxx' '*.ipp' '*.tpp' \
    '*.rs' '*.py' '*.sh' '*.cmake' 'CMakeLists.txt'
fi
if git "${git_options[@]}" grep --untracked -nI -E '.{101}' -- "$@"
then
  echo "Source lines exceed 100 characters." >&2
  exit 1
else
  status=$?
  # Git returns 1 when there are no matches. Preserve actual errors.
  if [[ $status != 1 ]]; then
    exit "$status"
  fi
fi
