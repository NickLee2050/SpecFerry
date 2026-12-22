#!/usr/bin/env bash
# Prepare the exact text-only packages whose port layouts and memory plans
# were checked offline. The caller must supply a fresh output directory.
set -euo pipefail
if [[ $# != 3 || ! -d $2 || ( $1 != gemma4-e4b && $1 != gemma4-12b && $1 != qwen35-9b ) ]]; then
    echo 'Usage: rk1828_session.sh {gemma4-e4b|gemma4-12b|qwen35-9b} SOURCE NEW_DIRECTORY' >&2
    exit 2
fi
source_dir=$(realpath "$2")
mkdir -- "$3"
destination=$(realpath "$3")

# Deployment verification is once per package. Do not hash during generation.
verify() {
    printf '%s  %s\n' "$1" "$2" | (cd "$source_dir" && sha256sum --check --strict -)
}
link_verified() {
    verify "$1" "$2"
    ln -s -- "$source_dir/$2" "$destination/$2"
}
split_verified() {
    local digest=$1 file=$2 prefix=$3
    verify "$digest" "$file"
    split --bytes=512M --numeric-suffixes=0 --suffix-length=1 \
        "$source_dir/$file" "$destination/$prefix-"
}

if [[ $1 == gemma4-e4b ]]; then
    # t-firefly/gemma4-e4b-rknn3-rk1828 at 277a5816f549ac95b1706c845096f704e8ba88c0
    link_verified edc057b9de842df7ce0f0ecb16763e1dec2b38a16b688f106c4519030b46d192 \
        llm_gemma-4-e4b-it-16384.rknn
    link_verified 61a55dc2d855867730ea0eee5dde0894eebd13e05a59cea615e325349cabe4aa \
        gemma-4-e4b-it.embed.bin
    link_verified 8abc9b2300b5d132392ec248c38ee52e784c5a53606fc5d5c9c6ebc9e5df9975 \
        gemma-4-e4b-it_per_layer_inputs.embed.bin
    tables=gemma-4-e4b-it.safetensors
    verify 9ccc82ba892b55f577f760b5884a87e465a1958c19953d22b5e3fc0419cc01b6 "$tables"
    # Only this verified file has the 816-byte header and cosine-first order.
    # Each table is [1, channels/16, 1, 16384, 16] in FP16.
    offset=824
    for kind in cos sin; do
        for group in 0 1; do
            bytes=$((8388608 << group))
            dd if="$source_dir/$tables" of="$destination/rope_${kind}_cache_$group.f16" \
                bs=1M skip="${offset}B" count="${bytes}B" status=none
            offset=$((offset + bytes))
        done
    done
    split_verified 07343510be651d8c4d271241e771c5f2e4ab9729c1554eed3bf96dcf9944d64d \
        llm_gemma-4-e4b-it-16384.weight weights
elif [[ $1 == gemma4-12b ]]; then
    # t-firefly/gemma4-12b-rknn3-rk1828 at a52b10b05fb4fc409b6aa4753c4fc5101a6176b0
    link_verified 4704875fd57b5cb559315a7efa3e7a52f5fb0c39d91a29db1c0475f463456e7d \
        gemma-4-12b-it-40960_seg0.rknn
    link_verified c92deb59f55fc7f44a4de9bc3fad3173986a5e8d09074002375de8e97d8c800a \
        gemma-4-12b-it_seg1.rknn
    link_verified 0de60fde8da529916f44f4801013ec588980ffffd0c426b6295cad55d76b1c1d \
        gemma-4-12b-it.embed.bin
    verify 3927357464a178fac70e3f20f3761a01af6723c2a40b87fcfe01cba23f97b028 \
        gemma-4-12b-it_seg0.safetensors
    verify 158570452371f0b2d9941cc51e2fe4941a3279c7bd35018f9f6443e2dcd5d524 \
        gemma-4-12b-it_seg1.safetensors
    # The two stages have separate rotary inputs. Both pinned tensor files use
    # an 824-byte safetensors header after the 8-byte length and cosine-first order.
    for stage in seg0 seg1; do
        mkdir "$destination/$stage"
        offset=832
        for kind in cos sin; do
            for group in 0 1; do
                bytes=$((20971520 << group))
                dd if="$source_dir/gemma-4-12b-it_${stage}.safetensors" \
                    of="$destination/$stage/rope_${kind}_cache_$group.f16" \
                    bs=1M skip="${offset}B" count="${bytes}B" status=none
                offset=$((offset + bytes))
            done
        done
    done
    split_verified fc2342b0dfd633a3ece2e0a6783e6081ff7d115e64100d537e9e39c65dbaa6f3 \
        gemma-4-12b-it_seg0.weight seg0/weights
    split_verified b343c8982e5f5caa8b343f80d42d87925d2f28d7190ac094aebbfdd4f5e1b4cb \
        gemma-4-12b-it_seg1.weight seg1/weights
else
    # RKNNAI/RK1828-VLM-Qwen3.5-9B at 7d500fdf1be0733076f3a1597672733d07bc3ea0
    link_verified 7d87bcd3dbacdc2ab33fff49adaa4c4f35691d829c8aae75670bcf8792a10242 \
        Qwen3.5-9B-llm.embed.bin
    link_verified 1cb48973af477c122da255b656457dd285d1fd1f14c7157ca22c3e205661e92b \
        Qwen3.5-9B-llm_seg0.rknn
    link_verified 3fd48c7b09410b85b4869936ab88c7b8a6cea5253d9900cf7e7836dbe944bdd3 \
        Qwen3.5-9B-llm_seg1.rknn
    split_verified 37341f59140ea98c6822df06f0bf3b65172c99bd4334889634a7609b8449923c \
        Qwen3.5-9B-llm_seg0.weight Qwen3.5-9B-llm_seg0
    split_verified 29deef014cde88e6c7690fd61bc0012633fbe84d0217bb303c530a67b944253a \
        Qwen3.5-9B-llm_seg1.weight Qwen3.5-9B-llm_seg1
fi
(
    cd "$destination"
    if [[ $1 == gemma4-12b ]]; then
        stat -L -c '%s %y %n' -- *.rknn *.bin seg{0,1}/*
    else
        stat -L -c '%s %y %n' -- *
    fi
) > "$destination/.deployment"
