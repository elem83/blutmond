#!/usr/bin/env python3
import http.client
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

KNOWN_ASSETS = (
    "intel-sponza",
    "intel-sponza-curtains",
    "intel-sponza-ivy",
    "intel-sponza-trees",
    "intel-sponza-candles",
    "commercial-refrigerator",
    "cesium-man",
    "nvidia-bistro",
)
ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = Path(os.environ.get("BLUTMOND_SCENES_DIR", ROOT / "assets" / "scenes"))
MIN_FREE_KB = int(os.environ.get("BLUTMOND_MIN_FREE_KB", 8 * 1024 * 1024))


def addon_min(default_kb):
    return int(os.environ.get("BLUTMOND_MIN_FREE_KB_ADDON", default_kb))


def zip_ok(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile, RuntimeError):
        return False


def check_free(directory, min_free_kb, unit):
    free_kb = shutil.disk_usage(directory).free // 1024
    if free_kb >= min_free_kb:
        return True
    if unit == "GB":
        print(
            f"error: only {free_kb // 1024 // 1024} GB free in {directory}, "
            f"need at least {min_free_kb // 1024 // 1024} GB",
            file=sys.stderr,
        )
    else:
        print(
            f"error: only {free_kb // 1024} MB free in {directory}, "
            f"need at least {min_free_kb // 1024} MB",
            file=sys.stderr,
        )
    return False


def download(name, url, part):
    resume = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume}-"} if resume else {}
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request) as resp:
            if resume and getattr(resp, "status", 200) != 206:
                resume = 0
            length = resp.headers.get("Content-Length") if resp.headers else None
            total = int(length) + resume if length else None
            done = resume
            with open(part, "ab" if resume else "wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r{name}: {done * 100 // total}%", end="", file=sys.stderr, flush=True)
            if total:
                print(file=sys.stderr)
            if total and done < total:
                print(f"error: download incomplete ({done} of {total} bytes); rerun to resume", file=sys.stderr)
                return False
    except urllib.error.HTTPError as error:
        if error.code == 416 and resume:
            print(f"{name}: nothing left to resume, treating {part} as complete")
            return True
        print(f"error: download failed ({error}); rerun to resume", file=sys.stderr)
        return False
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
        print(f"error: download failed ({error}); rerun to resume", file=sys.stderr)
        return False
    return True


def extract_member(archive, info, dest):
    out = archive.extract(info, dest)
    try:
        stamp = datetime(*info.date_time).timestamp()
        os.utime(out, (stamp, stamp))
    except (OSError, OverflowError, ValueError):
        pass


def selected(filename, top, textures):
    parts = filename.split("/")
    if parts[0] != top:
        return False
    if len(parts) == 2:
        return parts[1].endswith((".gltf", ".bin")) or parts[1] == "credits_license.txt"
    return textures == "all" and parts[1] == "textures"


def referenced_uris(gltf):
    uris = set()
    for uri in re.findall(r'"uri"\s*:\s*"([^"]+)"', gltf.read_text(encoding="utf-8", errors="ignore")):
        if uri.startswith("./"):
            uri = uri[2:]
        if not uri or uri.startswith("data:") or uri.endswith(".bin"):
            continue
        uris.add(uri)
    return sorted(uris)


def fetch_package(name, url, zipname, top, approx, min_free_kb, textures):
    directory = SCENES_DIR / name
    archive = directory / zipname
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "scene.gltf"
    if link.is_symlink() and link.exists():
        print(f"{name}: already present ({os.readlink(link)})")
        return 0
    if link.is_file():
        print(f"{name}: already present ({link})")
        return 0
    if archive.exists() and not zip_ok(archive):
        print(f"{name}: existing {archive} is corrupt, deleting it")
        archive.unlink()
    if not archive.exists():
        if not check_free(directory, min_free_kb, "GB"):
            return 1
        print(f"{name}: downloading {url} ({approx})")
        part = archive.with_name(archive.name + ".part")
        if not download(name, url, part):
            return 1
        part.replace(archive)
        if not zip_ok(archive):
            print("error: downloaded zip failed verification; deleted it, rerun to download again", file=sys.stderr)
            archive.unlink(missing_ok=True)
            return 1
    print(f"{name}: extracting the glTF scene")
    try:
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            for info in infos:
                if not info.is_dir() and selected(info.filename, top, textures):
                    extract_member(zf, info, directory)
            gltfs = sorted((directory / top).glob("*.gltf"))
            if not gltfs:
                print(f"error: no .gltf found in {archive}", file=sys.stderr)
                return 1
            gltf = gltfs[0]
            if textures == "referenced":
                by_name = {info.filename: info for info in infos}
                count = 0
                for uri in referenced_uris(gltf):
                    member = f"{top}/{uri}"
                    info = by_name.get(member)
                    if info is None or info.is_dir():
                        print(f"warning: {member} (referenced by the glTF) is not in the zip", file=sys.stderr)
                        continue
                    try:
                        extract_member(zf, info, directory)
                        count += 1
                    except Exception as error:
                        print(f"warning: {member} (referenced by the glTF) failed to extract ({error})", file=sys.stderr)
                print(f"{name}: extracted {count} referenced texture(s)")
    except Exception as error:
        print(f"error: extraction failed ({error})", file=sys.stderr)
        return 1
    rel = f"{top}/{gltf.name}"
    if link.is_symlink() or link.exists():
        link.unlink()
    try:
        os.symlink(rel, link)
    except OSError:
        try:
            os.link(gltf, link)
        except OSError:
            shutil.copy2(gltf, link)
    print(f"{name}: scene.gltf -> {rel}")
    return 0


def has_glb_magic(path):
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"glTF"
    except OSError:
        return False


def fetch_glb(name, dirname, url, filename, min_free_kb):
    directory = SCENES_DIR / dirname
    dest = directory / filename
    directory.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and has_glb_magic(dest):
        print(f"{name}: already present ({dest})")
        return 0
    if not check_free(directory, min_free_kb, "MB"):
        return 1
    print(f"{name}: downloading {url}")
    part = dest.with_name(dest.name + ".part")
    if not download(name, url, part):
        return 1
    part.replace(dest)
    if not has_glb_magic(dest):
        print("error: downloaded file failed verification; deleted it, rerun to download again", file=sys.stderr)
        dest.unlink(missing_ok=True)
        return 1
    print(f"{name}: {dest}")
    return 0


def fetch_intel_sponza():
    return fetch_package(
        "intel-sponza",
        os.environ.get("BLUTMOND_SPONZA_URL", "https://cdrdv2.intel.com/v1/dl/getContent/830833"),
        "main_sponza.zip",
        "main_sponza",
        "~4 GB",
        MIN_FREE_KB,
        "all",
    )


def fetch_intel_sponza_curtains():
    return fetch_package(
        "intel-sponza-curtains",
        os.environ.get("BLUTMOND_CURTAINS_URL", "https://cdrdv2.intel.com/v1/dl/getContent/726650"),
        "pkg_a_curtains.zip",
        "pkg_a_curtains",
        "~0.8 GB",
        addon_min(4 * 1024 * 1024),
        "referenced",
    )


def fetch_intel_sponza_ivy():
    return fetch_package(
        "intel-sponza-ivy",
        os.environ.get("BLUTMOND_IVY_URL", "https://cdrdv2.intel.com/v1/dl/getContent/726656"),
        "pkg_b_ivy1.zip",
        "pkg_b_ivy",
        "~1.4 GB",
        addon_min(6 * 1024 * 1024),
        "referenced",
    )


def fetch_intel_sponza_trees():
    return fetch_package(
        "intel-sponza-trees",
        os.environ.get("BLUTMOND_TREES_URL", "https://cdrdv2.intel.com/v1/dl/getContent/726662"),
        "pkg_c_trees.zip",
        "pkg_c_trees",
        "~0.9 GB",
        addon_min(4 * 1024 * 1024),
        "referenced",
    )


def fetch_intel_sponza_candles():
    return fetch_package(
        "intel-sponza-candles",
        os.environ.get("BLUTMOND_CANDLES_URL", "https://cdrdv2.intel.com/v1/dl/getContent/726676"),
        "pkg_d_10k_candles.zip",
        "pkg_d_10k_candles",
        "~3 GB",
        addon_min(8 * 1024 * 1024),
        "referenced",
    )


def fetch_commercial_refrigerator():
    return fetch_glb(
        "commercial-refrigerator",
        "CommercialRefrigerator",
        os.environ.get(
            "BLUTMOND_FRIDGE_URL",
            "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CommercialRefrigerator/glTF-Binary/CommercialRefrigerator.glb",
        ),
        "CommercialRefrigerator.glb",
        1024 * 1024,
    )


def fetch_cesium_man():
    return fetch_glb(
        "cesium-man",
        "CesiumMan",
        os.environ.get(
            "BLUTMOND_CESIUMMAN_URL",
            "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/master/2.0/CesiumMan/glTF-Binary/CesiumMan.glb",
        ),
        "CesiumMan.glb",
        1024 * 1024,
    )


def ensure_symlink(link, target, rel):
    if link.is_symlink() or link.exists():
        link.unlink()
    try:
        os.symlink(rel, link)
    except OSError:
        try:
            os.link(target, link)
        except OSError:
            shutil.copy2(target, link)


def link_fbx_variants(directory):
    fbxs = sorted(directory.rglob("*.fbx"))
    if not fbxs:
        return None
    exterior = next((p for p in fbxs if "exterior" in p.name.lower()), None)
    interior_wine = next(
        (p for p in fbxs if "interior" in p.name.lower() and "wine" in p.name.lower()),
        None,
    )
    interior = next(
        (p for p in fbxs if "interior" in p.name.lower() and "wine" not in p.name.lower()),
        None,
    )
    preferred = exterior or fbxs[0]
    ensure_symlink(directory / "scene.fbx", preferred, preferred.relative_to(directory).as_posix())
    if exterior is not None:
        ensure_symlink(directory / "exterior.fbx", exterior, exterior.relative_to(directory).as_posix())
    if interior is not None:
        ensure_symlink(directory / "interior.fbx", interior, interior.relative_to(directory).as_posix())
    if interior_wine is not None:
        ensure_symlink(directory / "interior_wine.fbx", interior_wine, interior_wine.relative_to(directory).as_posix())
    return preferred


def fetch_fbx_package(name, url, zipname, approx, min_free_kb):
    directory = SCENES_DIR / name
    archive = directory / zipname
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "scene.fbx"
    if link.is_symlink() and link.exists():
        link_fbx_variants(directory)
        print(f"{name}: already present ({os.readlink(link)})")
        return 0
    if link.is_file():
        print(f"{name}: already present ({link})")
        return 0
    if archive.exists() and not zip_ok(archive):
        print(f"{name}: existing {archive} is corrupt, deleting it")
        archive.unlink()
    if not archive.exists():
        if not check_free(directory, min_free_kb, "GB"):
            return 1
        print(f"{name}: downloading {url} ({approx})")
        part = archive.with_name(archive.name + ".part")
        if not download(name, url, part):
            return 1
        part.replace(archive)
        if not zip_ok(archive):
            print(
                f"error: downloaded file from {url} is not a valid zip archive; "
                "set BLUTMOND_BISTRO_URL to the direct archive URL and rerun",
                file=sys.stderr,
            )
            archive.unlink(missing_ok=True)
            return 1
    print(f"{name}: extracting the FBX scene")
    try:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(directory)
    except Exception as error:
        print(f"error: extraction failed ({error})", file=sys.stderr)
        return 1
    preferred = link_fbx_variants(directory)
    if preferred is None:
        print(f"error: no .fbx found in {archive}", file=sys.stderr)
        return 1
    print(f"{name}: scene.fbx -> {preferred.relative_to(directory).as_posix()}")
    return 0


def fetch_nvidia_bistro():
    return fetch_fbx_package(
        "nvidia-bistro",
        os.environ.get("BLUTMOND_BISTRO_URL", "https://developer.nvidia.com/bistro"),
        "bistro.zip",
        "~1 GB",
        MIN_FREE_KB,
    )


def main(argv):
    names = argv[1:] or list(KNOWN_ASSETS)
    for name in names:
        if name not in KNOWN_ASSETS:
            print(f"error: unknown asset '{name}' (known: {' '.join(KNOWN_ASSETS)})", file=sys.stderr)
            return 2
    fetchers = {
        "intel-sponza": fetch_intel_sponza,
        "intel-sponza-curtains": fetch_intel_sponza_curtains,
        "intel-sponza-ivy": fetch_intel_sponza_ivy,
        "intel-sponza-trees": fetch_intel_sponza_trees,
        "intel-sponza-candles": fetch_intel_sponza_candles,
        "commercial-refrigerator": fetch_commercial_refrigerator,
        "cesium-man": fetch_cesium_man,
        "nvidia-bistro": fetch_nvidia_bistro,
    }
    for name in names:
        rc = fetchers[name]()
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
