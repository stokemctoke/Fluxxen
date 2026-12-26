"""Downloads from Hugging Face into the models folder, and what the page should say about them while they run."""

import os
import shutil
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import NamedTuple

# Laid out like the models folder of Stable Diffusion WebUI Forge, so that the two can share one.
MODELS_DIR = Path(os.getenv("FLUXXEN_MODELS_DIR") or Path(__file__).parent.parent / "models")
CHECKPOINTS, LORAS, SHARED_PARTS, HELPER = "Stable-diffusion", "Lora", "Shared", "Prompt-helper"

SPEED_SECONDS = 10  # speed is the average over this long, so that it doesn't jump about

_shown = []  # what is going on now, oldest first
_lock = Lock()


class Task:
    """Something worth waiting for. `owner` is the job it belongs to, or None if everyone may see it."""

    fraction = None  # how much is done, if known

    def __init__(self, text, owner=None):
        self.text = text
        self.owner = owner

    def describe(self):
        return self.text


class Download(Task):
    """One or more files, counted together."""

    def __init__(self, name, total, owner=None):
        super().__init__(f"Downloading {name}", owner)
        self.total = total
        self.finished = 0  # bytes in files that are complete
        self.size = 0  # of the current file
        self.bars = {}  # bytes counted by each progress bar of the current file
        self.samples = deque()

    def start_file(self, size):
        self.size, self.bars = size, {}

    def finish_file(self):
        self.finished += self.size
        self.start_file(0)

    @property
    def done(self):
        # Hugging Face counts most files twice, as they arrive and as they are written. The first runs ahead.
        return self.finished + min(max([*self.bars.values(), 0]), self.size)

    @property
    def fraction(self):
        return min(self.done / self.total, 1) if self.total else None

    def speed(self):
        """Bytes per second, or None when it is too early to say."""
        now = time.monotonic()
        with _lock:  # several pages may ask at once
            if not self.samples or now - self.samples[-1][0] > 0.4:
                self.samples.append((now, self.done))
            while len(self.samples) > 2 and now - self.samples[0][0] > SPEED_SECONDS:
                self.samples.popleft()
            (start, before), (end, after) = self.samples[0], self.samples[-1]
        return (after - before) / (end - start) if end - start > 1 and after > before else None

    def describe(self):
        parts = [self.text]
        if self.total:
            unit, size = ("GB", 1e9) if self.total >= 1e9 else ("MB", 1e6)
            digits = 1 if unit == "GB" else 0
            parts.append(f"{self.done / size:.{digits}f} of {self.total / size:.{digits}f} {unit}")
        if speed := self.speed():
            parts.append(f"{speed / 1e6:.0f} MB/s" if speed >= 1e6 else f"{speed / 1e3:.0f} kB/s")
            if self.total:
                parts.append(time_left((self.total - self.done) / speed))
        return " · ".join(parts)

    def bar_class(self):
        """Hugging Face's own progress bar, which still shows in the terminal, but counting here too."""
        from huggingface_hub.utils import tqdm

        download = self

        class Bar(tqdm):
            def __init__(self, *args, **kwargs):
                if not download.size and kwargs.get("total"):  # not known beforehand
                    download.size = kwargs["total"]
                    download.total += download.size
                download.bars[id(self)] = kwargs.get("initial") or 0
                super().__init__(*args, **kwargs)

            def update(self, n=1):
                download.bars[id(self)] = download.bars.get(id(self), 0) + (n or 0)
                return super().update(n)

        return Bar


def time_left(seconds):
    if seconds < 60:
        return "less than a minute left"
    minutes = round(seconds / 60)
    return f"about {minutes} min left" if minutes < 90 else f"about {round(minutes / 60)} hours left"


def current(owner=None):
    """What to show to the visitor running this job, or None."""
    with _lock:
        return next((task for task in _shown if task.owner in (None, owner)), None)


@contextmanager
def show(task):
    with _lock:
        _shown.append(task)
    try:
        yield task
    finally:
        with _lock:
            _shown.remove(task)


def working(text):
    """Show a message while something without a known length happens."""
    return show(Task(text))


class File(NamedTuple):
    """A file on Hugging Face, and the part of the models folder it belongs in."""

    repo: str
    name: str
    revision: str
    folder: str
    size: int = 0  # bytes, or 0 if not known

    @property
    def path(self):
        return MODELS_DIR / self.folder / self.name


def is_here(file):
    """Whether the file can be used as it is. One that somebody copied in counts, and is never replaced."""
    from huggingface_hub._local_folder import read_download_metadata

    if not file.path.is_file():
        return False
    origin = read_download_metadata(MODELS_DIR / file.folder, file.name)
    return origin is None or origin.commit_hash == file.revision


def files_in(repo, revision, folder, wanted, last):
    """The files of a repo that `wanted` accepts. `last` names one that is only there once the others are.

    Without a connection the answer is an empty list, as long as everything is already here.
    """
    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    except Exception as error:
        if not (MODELS_DIR / folder / last).is_file():
            raise
        print(f"Could not check for downloads: {type(error).__name__}", flush=True)
        return []
    files = [File(repo, s.rfilename, revision, folder, s.size or 0) for s in info.siblings if wanted(s.rfilename)]
    return sorted(files, key=lambda file: file.name == last)


def came_from_hugging_face(file):
    """False for a file that somebody copied in."""
    from huggingface_hub._local_folder import read_download_metadata

    return read_download_metadata(MODELS_DIR / file.folder, file.name) is not None


def old_copies(file):
    """Where the file is in Hugging Face's own cache, which is where Fluxxen used to keep it."""
    from huggingface_hub import try_to_load_from_cache

    caches = (None, MODELS_DIR)  # --models-dir used to say where that cache was
    found = [try_to_load_from_cache(file.repo, file.name, cache_dir=cache, revision=file.revision) for cache in caches]
    return [Path(old) for old in found if isinstance(old, str)]


def remove(file):
    """Delete a file, what Hugging Face noted about it, and its copies in Hugging Face's cache."""
    from huggingface_hub._local_folder import get_local_download_paths

    for old in old_copies(file):
        real = old.resolve()
        snapshots = next(folder for folder in old.parents if folder.name == "snapshots")
        for link in [path for path in snapshots.rglob("*") if path.is_symlink() and path.resolve() == real]:
            link.unlink()  # other versions with the same contents
        real.unlink(missing_ok=True)
    file.path.unlink(missing_ok=True)
    if file.path.parent.is_dir():
        notes = get_local_download_paths(MODELS_DIR / file.folder, file.name)
        notes.metadata_path.unlink(missing_ok=True)
        notes.lock_path.unlink(missing_ok=True)
        for unfinished in notes.metadata_path.parent.glob(notes.incomplete_path("*").name):
            unfinished.unlink()


def reuse(file):
    """Take a file from where Fluxxen used to keep it, Hugging Face's own cache, instead of downloading it again.

    The old copy stays, as other programs may use it. On the same disk both are one file, which takes no more space.
    """
    from huggingface_hub._local_folder import write_download_metadata

    for old in old_copies(file):
        if file.path.exists():
            break
        real = old.resolve()
        file.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(real, file.path)
        except OSError:  # another disk, or one that can't do this
            unfinished = file.path.with_name(file.path.name + ".part")
            try:
                shutil.copyfile(real, unfinished)
                unfinished.replace(file.path)
            except OSError:
                unfinished.unlink(missing_ok=True)
                continue
        if real.name != old.name:  # the cache names files by their contents, except on some Windows computers
            write_download_metadata(MODELS_DIR / file.folder, file.name, file.revision, real.name)
        print(f"Found {file.name} from before. It is now in {file.path.parent}.", flush=True)
        return True
    return False


def fetch(name, files, owner=None, token=None):
    """Download the files that aren't here yet, showing one progress bar for all of them."""
    from huggingface_hub import hf_hub_download

    missing = [file for file in files if not is_here(file)]
    if missing:
        with show(Task(f"Looking for {name}", owner)):
            missing = [file for file in missing if not reuse(file)]
    if not missing:
        return
    with show(Download(name, sum(file.size for file in missing), owner)) as download:
        for file in missing:
            download.start_file(file.size)
            hf_hub_download(
                file.repo, file.name, revision=file.revision, token=token, local_dir=MODELS_DIR / file.folder,
                tqdm_class=download.bar_class(),
            )
            download.finish_file()
