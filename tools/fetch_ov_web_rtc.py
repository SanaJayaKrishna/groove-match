"""
Fetch NVIDIA's WebRTC streaming library (@nvidia/ov-web-rtc) for the RTX stage view of the dance game.

    python tools/fetch_ov_web_rtc.py [--version 6.8.5]      (in the repository on the GPU server; groove.sh mounts it
                                                             into the container)

The library is NVIDIA's (proprietary licence, LICENSE.txt is kept next to it); it is published on NVIDIA's npm registry
for Omniverse/Isaac Sim streaming clients, so it is fetched, not kept in git. Writes web/vendor/ov-web-rtc/ov-web-rtc.js.
"""
import argparse
import io
import json
import os
import ssl
import tarfile
import urllib.request

REGISTRY = "https://edge.urm.nvidia.com/artifactory/api/npm/omniverse-client-npm"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="")
    args = ap.parse_args()
    ctx = ssl.create_default_context()
    meta = json.load(urllib.request.urlopen(f"{REGISTRY}/@nvidia%2fov-web-rtc", context=ctx, timeout=60))
    ver = args.version or meta["dist-tags"]["latest"]
    url = meta["versions"][ver]["dist"]["tarball"]
    data = urllib.request.urlopen(url, context=ctx, timeout=120).read()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "vendor", "ov-web-rtc")
    os.makedirs(out, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for name, dst in (("package/dist/ov-web-rtc.js", "ov-web-rtc.js"), ("package/LICENSE.txt", "LICENSE.txt")):
            with open(os.path.join(out, dst), "wb") as f:
                f.write(tf.extractfile(name).read())
    print(f"@nvidia/ov-web-rtc {ver} -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
