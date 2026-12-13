"""Prepare RGB-only tickets for the archived 2K label worker."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent
VIEWS = tuple(f"view_{i:03d}.png" for i in range(36))
SIZE_4K = (3072, 4096)
SIZE_2K = (1536, 2048)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def stage(rgb, run, row):
    scan = row["scan"]
    ticket = run / "ready" / f"{scan}.json"
    archive = run / "inbox" / f"{scan}.zip"
    if (run / "index" / ticket.name).is_file():
        return
    if ticket.is_file():
        saved = json.loads(ticket.read_bytes())
        if archive.is_file() and digest(archive) == saved["sha256"]:
            return
        raise ValueError(f"Existing ticket has a missing or incorrect ZIP: {scan}")

    with TemporaryDirectory(prefix=f"{scan}-", dir=run / "inbox") as scratch:
        scratch = Path(scratch)
        packed = scratch / archive.name
        hashes = {}
        with ZipFile(packed, "w", ZIP_STORED) as bundle:
            for name in VIEWS:
                source = rgb / scan / name
                with Image.open(source) as image:
                    if image.size == SIZE_4K:
                        source = scratch / name
                        image.convert("RGB").resize(SIZE_2K, Image.Resampling.LANCZOS).save(
                            source, compress_level=2
                        )
                    elif image.size != SIZE_2K:
                        raise ValueError(f"Unexpected image size in {source}: {image.size}")
                hashes[name] = digest(source)
                bundle.write(source, name)
        record = dict(
            row, bytes=packed.stat().st_size, sha256=digest(packed),
            resolution_wh=list(SIZE_2K), rgb_sha256=hashes, source="2k_rgb",
        )
        packed.replace(archive)
        marker = ticket.with_suffix(".tmp")
        marker.write_text(json.dumps(record) + "\n", encoding="utf-8")
        marker.replace(ticket)
    print(f"RGB_READY {scan}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path, help="Directory of scan/view_NNN.png files")
    parser.add_argument("run", type=Path, help="Writable copy of casdiffmvs_plan3_2k")
    parser.add_argument("--worker", required=True, choices=("all", "primary", "worker2", "worker3", "worker4"))
    args = parser.parse_args()
    queue = json.loads((ROOT / "server_code" / "render_queue.json").read_bytes())
    routes = json.loads((args.run / "cluster_routes.json").read_bytes())
    assert set(routes) == {row["scan"] for row in queue}
    for directory in ("inbox", "ready"):
        (args.run / directory).mkdir(exist_ok=True)
    for row in queue:
        if args.worker == "all" or routes[row["scan"]] == args.worker:
            stage(args.rgb, args.run, row)


if __name__ == "__main__":
    main()
