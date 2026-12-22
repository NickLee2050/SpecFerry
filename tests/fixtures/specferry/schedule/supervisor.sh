#!/bin/sh
set -eu
cd "$1"
test "$3" = qwen4-w6
test "$7" = --independent-prompts
if [ "$2" = 30 ]; then
  test "$8" = --request-caps
  test "$9" = 16,6,16
fi
echo fixture > deployment
echo 0 > status
touch pass released
echo "precision=W6A16 input_tokens=1 prepare_s=1" > stdout.log
i=0
while read -r token; do
  i=$((i+1))
  if [ "$i" = 3 ] && [ -n "${CORRUPT:-}" ]; then token=0; fi
  {
    printf 'request=%s input_tokens=1\nrepeat=1 output_tokens=2 ttft_s=1 wall_s=1.1\n' "$i"
    printf 'reset_s=0.1\nids %s 9\nstop_reason=eos\n' "$token"
  } >> stdout.log
done < "$4"
