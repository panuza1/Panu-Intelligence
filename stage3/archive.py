"""Compress complete logs without altering originals, and verify their source digest."""
import gzip
import hashlib
from pathlib import Path
import shutil

from panu.benchmark import read_json
from panu.tasks import digest
from stage3.data import ROOT


def compress(directory):
    if read_json(directory/"session.json").get("returncode")!=0:
        raise ValueError(f"Session did not complete: {directory.name}")
    path=directory/"server.log"
    target=directory/"server.log.gz"
    if not target.exists():
        temp=target.with_suffix(".tmp")
        with path.open("rb") as data, temp.open("wb") as out, gzip.GzipFile(fileobj=out,mode="wb",mtime=0) as z:
            shutil.copyfileobj(data,z)
        temp.replace(target)
    with gzip.open(target,"rb") as f:
        stored=hashlib.file_digest(f,"sha256").hexdigest()
    if path.exists() and digest(path)!=stored:
        raise ValueError(f"Archive mismatch: {directory.name}")
    return stored


if __name__=="__main__":
    for folder in sorted(ROOT.iterdir()):
        if folder.is_dir() and (folder/"session.json").exists() and read_json(folder/"session.json").get("returncode")==0:
            print(folder.name,compress(folder))
