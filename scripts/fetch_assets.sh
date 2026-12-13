#!/usr/bin/env bash
set -euo pipefail

KNOWN_ASSETS=(intel-sponza intel-sponza-curtains intel-sponza-ivy intel-sponza-trees commercial-refrigerator cesium-man)
NAMES=("$@")
if [[ ${#NAMES[@]} -eq 0 ]]; then
    NAMES=("${KNOWN_ASSETS[@]}")
fi
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SCENES_DIR="${BLUTMOND_SCENES_DIR:-$ROOT/assets/scenes}"
MIN_FREE_KB="${BLUTMOND_MIN_FREE_KB:-$((8 * 1024 * 1024))}"

for tool in curl unzip; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: '$tool' is required but not installed" >&2; exit 1; }
done

zip_ok() {
    local out rc=0
    out="$(unzip -tq "$1" 2>&1)" || rc=$?
    [[ $rc -eq 0 ]] && return 0
    [[ $rc -eq 1 ]] || return 1
    [[ -z "$(grep -vE 'mismatching "local" filename|continuing with "central" filename|At least one warning-error|^[[:space:]]*$' <<<"$out")" ]]
}

fetch_package() {
    local name="$1" url="$2" zipname="$3" top="$4" approx="$5" min_free_kb="$6" textures="$7"
    local dir="$SCENES_DIR/$name"
    local zip="$dir/$zipname"
    mkdir -p "$dir"

    if [[ -L "$dir/scene.gltf" && -e "$dir/scene.gltf" ]]; then
        echo "$name: already present ($(readlink "$dir/scene.gltf"))"
        return 0
    fi

    if [[ -f "$zip" ]] && ! zip_ok "$zip"; then
        echo "$name: existing $zip is corrupt, deleting it"
        rm -f "$zip"
    fi

    if [[ ! -f "$zip" ]]; then
        local free_kb rc
        free_kb="$(df -Pk "$dir" | awk 'NR==2 {print $4}')"
        if [[ -n "$free_kb" && "$free_kb" -lt "$min_free_kb" ]]; then
            echo "error: only $((free_kb / 1024 / 1024)) GB free in $dir, need at least $((min_free_kb / 1024 / 1024)) GB" >&2
            return 1
        fi
        echo "$name: downloading $url ($approx)"
        # -C - resumes a partial .part file; --fail turns HTTP errors into a non-zero exit.
        rc=0
        curl -L --fail -C - -o "$zip.part" "$url" || rc=$?
        if [[ $rc -eq 33 && -s "$zip.part" ]]; then
            echo "$name: nothing left to resume, treating $zip.part as complete"
        elif [[ $rc -ne 0 ]]; then
            echo "error: download failed (curl exit $rc); rerun to resume" >&2
            return 1
        fi
        mv "$zip.part" "$zip"
        if ! zip_ok "$zip"; then
            echo "error: downloaded zip failed verification; deleted it, rerun to download again" >&2
            rm -f "$zip"
            return 1
        fi
    fi

    echo "$name: extracting the glTF scene"
    # unzip exits 11 when some pattern matches nothing (e.g. no licence file); a missing .gltf is caught below.
    local rc=0
    if [[ "$textures" == all ]]; then
        unzip -qo "$zip" "$top/*.gltf" "$top/*.bin" "$top/textures/*" "$top/credits_license.txt" -d "$dir" || rc=$?
    else
        unzip -qo "$zip" "$top/*.gltf" "$top/*.bin" "$top/credits_license.txt" -d "$dir" || rc=$?
    fi
    if [[ $rc -ne 0 && $rc -ne 1 && $rc -ne 11 ]]; then
        echo "error: unzip failed (exit $rc)" >&2
        return 1
    fi

    local gltf
    gltf="$(find "$dir/$top" -maxdepth 1 -name '*.gltf' | sort | head -n 1)"
    if [[ -z "$gltf" ]]; then
        echo "error: no .gltf found in $zip" >&2
        return 1
    fi

    if [[ "$textures" == referenced ]]; then
        local uri n=0
        while IFS= read -r uri; do
            uri="${uri#./}"
            [[ "$uri" == data:* || -z "$uri" ]] && continue
            rc=0
            unzip -qo "$zip" "$top/$uri" -d "$dir" || rc=$?
            if [[ $rc -ne 0 && $rc -ne 1 ]]; then
                echo "warning: $top/$uri (referenced by the glTF) is not in the zip (unzip exit $rc)" >&2
            else
                n=$((n + 1))
            fi
        done < <(grep -oE '"uri" *: *"[^"]+"' "$gltf" | sed -E 's/^"uri" *: *"([^"]+)"$/\1/' | grep -v '\.bin$' | sort -u)
        echo "$name: extracted $n referenced texture(s)"
    fi

    ln -sfn "${gltf#"$dir"/}" "$dir/scene.gltf"
    echo "$name: scene.gltf -> ${gltf#"$dir"/}"
}

fetch_glb() {
    local name="$1" dirname="$2" url="$3" file="$4" min_free_kb="$5"
    local dir="$SCENES_DIR/$dirname"
    local dest="$dir/$file"
    mkdir -p "$dir"

    if [[ -f "$dest" && "$(head -c 4 "$dest" 2>/dev/null)" == "glTF" ]]; then
        echo "$name: already present ($dest)"
        return 0
    fi

    local free_kb rc
    free_kb="$(df -Pk "$dir" | awk 'NR==2 {print $4}')"
    if [[ -n "$free_kb" && "$free_kb" -lt "$min_free_kb" ]]; then
        echo "error: only $((free_kb / 1024)) MB free in $dir, need at least $((min_free_kb / 1024)) MB" >&2
        return 1
    fi

    echo "$name: downloading $url"
    rc=0
    curl -L --fail -C - -o "$dest.part" "$url" || rc=$?
    if [[ $rc -eq 33 && -s "$dest.part" ]]; then
        echo "$name: nothing left to resume, treating $dest.part as complete"
    elif [[ $rc -ne 0 ]]; then
        echo "error: download failed (curl exit $rc); rerun to resume" >&2
        return 1
    fi
    mv "$dest.part" "$dest"
    if [[ "$(head -c 4 "$dest" 2>/dev/null)" != "glTF" ]]; then
        echo "error: downloaded file failed verification; deleted it, rerun to download again" >&2
        rm -f "$dest"
        return 1
    fi
    echo "$name: $dest"
}

fetch_commercial_refrigerator() {
    fetch_glb commercial-refrigerator CommercialRefrigerator \
        "${BLUTMOND_FRIDGE_URL:-https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CommercialRefrigerator/glTF-Binary/CommercialRefrigerator.glb}" \
        CommercialRefrigerator.glb "$((1024 * 1024))"
}

fetch_cesium_man() {
    fetch_glb cesium-man CesiumMan \
        "${BLUTMOND_CESIUMMAN_URL:-https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/master/2.0/CesiumMan/glTF-Binary/CesiumMan.glb}" \
        CesiumMan.glb "$((1024 * 1024))"
}

fetch_intel_sponza() {
    fetch_package intel-sponza "${BLUTMOND_SPONZA_URL:-https://cdrdv2.intel.com/v1/dl/getContent/830833}" main_sponza.zip main_sponza "~4 GB" "$MIN_FREE_KB" all
}

fetch_intel_sponza_curtains() {
    fetch_package intel-sponza-curtains "${BLUTMOND_CURTAINS_URL:-https://cdrdv2.intel.com/v1/dl/getContent/726650}" pkg_a_curtains.zip pkg_a_curtains "~0.8 GB" \
        "${BLUTMOND_MIN_FREE_KB_ADDON:-$((4 * 1024 * 1024))}" referenced
}

fetch_intel_sponza_ivy() {
    fetch_package intel-sponza-ivy "${BLUTMOND_IVY_URL:-https://cdrdv2.intel.com/v1/dl/getContent/726656}" pkg_b_ivy1.zip pkg_b_ivy "~1.4 GB" \
        "${BLUTMOND_MIN_FREE_KB_ADDON:-$((6 * 1024 * 1024))}" referenced
}

fetch_intel_sponza_trees() {
    fetch_package intel-sponza-trees "${BLUTMOND_TREES_URL:-https://cdrdv2.intel.com/v1/dl/getContent/726662}" pkg_c_trees.zip pkg_c_trees "~0.9 GB" \
        "${BLUTMOND_MIN_FREE_KB_ADDON:-$((4 * 1024 * 1024))}" referenced
}

for NAME in "${NAMES[@]}"; do
    found=0
    for known in "${KNOWN_ASSETS[@]}"; do
        if [[ "$NAME" == "$known" ]]; then
            found=1
            break
        fi
    done
    if ((!found)); then
        echo "error: unknown asset '$NAME' (known: ${KNOWN_ASSETS[*]})" >&2
        exit 2
    fi
done

for NAME in "${NAMES[@]}"; do
    case "$NAME" in
        intel-sponza) fetch_intel_sponza ;;
        intel-sponza-curtains) fetch_intel_sponza_curtains ;;
        intel-sponza-ivy) fetch_intel_sponza_ivy ;;
        intel-sponza-trees) fetch_intel_sponza_trees ;;
        commercial-refrigerator) fetch_commercial_refrigerator ;;
        cesium-man) fetch_cesium_man ;;
    esac
done
