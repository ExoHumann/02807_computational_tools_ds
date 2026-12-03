"""Fetch only selected MP3 members of FMA Full using checked, bounded HTTP ranges."""

import bz2
import hashlib
import io
import json
import re
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("data/large/coverage")
OUT = Path(__file__).resolve().parent
URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
MIB = 1024 * 1024
BUDGET = 128 * MIB


def plan():
    """Choose by metadata and frozen group membership before inspecting any match."""
    with zipfile.ZipFile("data/medium/data/raw/fma_metadata.zip") as archive:
        tracks = pd.read_csv(archive.open("fma_metadata/tracks.csv"), header=[0, 1], index_col=0, low_memory=False)
    meta = tracks[[("track", "title"), ("artist", "name"), ("track", "genre_top"), ("track", "duration")]].copy()
    meta.columns = ["title", "artist", "genre", "duration"]
    groups = pd.read_csv("data/large/fresh/groups.csv").set_index("track_id").group_id
    cohort = pd.read_csv("data/large/fresh/cohort.csv")
    with np.load("data/large/references.npz") as refs:
        searchable = np.unique(refs["track_id"])
    meta = meta.join(groups).loc[lambda t: t.index.isin(searchable) & t.duration.between(90, 180)]
    meta = meta.loc[~meta.group_id.isin(groups[groups.duplicated(False)].values) & meta.genre.notna()]
    fresh = meta.loc[~meta.group_id.isin(cohort.group_id)].sample(frac=1, random_state=280724)
    absent = meta.loc[meta.group_id.isin(cohort.query("phase == 'test' and known == 0").group_id)]
    chosen = []
    for known, frame, count in [(1, fresh, 12), (0, absent.sample(frac=1, random_state=280725), 4)]:
        rows = frame.drop_duplicates("artist")
        idx = list(dict.fromkeys([*rows.drop_duplicates("genre").index, *rows.index]))[:count]
        assert len(idx) == count
        chosen.append(rows.loc[idx].assign(known=known))
    return pd.concat(chosen).reset_index(names="track_id")


class RangeArchive(io.RawIOBase):
    """Reject any complete response and validate headers and bounds before every read."""

    def __init__(self):
        self.pos = 0
        self.size = None
        self.audit = []
        self.etag = None
        self.get(0, 1)

    def get(self, start, length):
        if not (0 < length <= 24 * MIB and start >= 0 and sum(x["bytes"] for x in self.audit) + length <= BUDGET):
            raise ValueError(("Refused transfer", start, length))
        end = start + length - 1
        req = urllib.request.Request(
            f"{URL}?coverage={start}-{end}",
            headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
                **({"If-Match": self.etag} if self.etag else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=45) as response:
            bounds = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not bounds or (int(bounds[1]), int(bounds[2])) != (start, end):
                raise RuntimeError(f"Server refused bounded range {start}-{end}: {response.status}")
            size = int(bounds[3])
            if (
                int(response.headers.get("Content-Length", -1)) != length
                or end >= size
                or self.size not in (None, size)
            ):
                raise RuntimeError("Range length or archive size changed")
            tag = response.headers.get("ETag")
            if not tag or self.etag not in (None, tag):
                raise RuntimeError("Archive ETag changed")
            self.etag, self.size = tag, size
            payload = response.read(length)
            if len(payload) != length:
                raise OSError("Short range")
        self.audit.append({"status": 206, "start": start, "end": end, "bytes": length})
        return payload

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        n = min(self.size - self.pos, size if size >= 0 else self.size - self.pos)
        if not n:
            return b""
        data = self.get(self.pos, n)
        self.pos += n
        return data


def main():
    """Read the directory and decompress selected members only after bounds checks."""
    folder = CACHE / "full"
    folder.mkdir(parents=True, exist_ok=True)
    sample = plan()
    sample.to_csv(OUT / "sample.csv", index=False)
    remote = RangeArchive()
    ledger = []
    try:
        with zipfile.ZipFile(remote) as archive:
            for row in sample.itertuples():
                name = f"fma_full/{row.track_id // 1000:03}/{row.track_id:06}.mp3"
                info = archive.getinfo(name)
                if max(info.compress_size, info.file_size) > 10 * MIB:
                    raise ValueError(f"Member exceeds cap: {name}")
                path = folder / Path(name).name
                if path.exists():
                    data = path.read_bytes()
                else:
                    header = remote.get(info.header_offset, 30)
                    assert header[:4] == b"PK\x03\x04"
                    name_len, ext_len = struct.unpack_from("<HH", header, 26)
                    packed = remote.get(info.header_offset + 30 + name_len + ext_len, info.compress_size)
                    types = {0: lambda x: x, 8: lambda x: zlib.decompress(x, -15), 12: bz2.decompress}
                    data = types[info.compress_type](packed)
                assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
                if not path.exists():
                    path.write_bytes(data)
                ledger.append({"id": row.track_id, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
                print(f"Verified {name}, {len(ledger)}/{len(sample)}", flush=True)
    finally:
        audit = {
            "url": URL,
            "archive_bytes": remote.size,
            "etag": remote.etag,
            "budget_bytes": BUDGET,
            "transferred_bytes": sum(r["bytes"] for r in remote.audit),
            "ranges": remote.audit,
            "files": ledger,
        }
        (OUT / "download.json").write_text(json.dumps(audit, indent=2))
    print(f"Fetched {audit['transferred_bytes'] / MIB:.2f} MiB", flush=True)


if __name__ == "__main__":
    main()
