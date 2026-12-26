"""Downloads from Hugging Face, and what the page should say about them while they run."""

import time
from collections import deque
from contextlib import contextmanager
from threading import Lock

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


def is_here(repo, file, revision):
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, file, revision=revision), str)


def files_in(repo, revision, wanted):
    """The files of a repo that `wanted` accepts, as `fetch` needs them."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    return [(repo, s.rfilename, revision, s.size or 0) for s in info.siblings if wanted(s.rfilename)]


def fetch(name, files, owner=None, token=None):
    """Download the files that aren't here yet, showing one progress bar for all of them.

    Each file is (repo, file, revision, bytes), with 0 bytes if the size isn't known.
    """
    from huggingface_hub import hf_hub_download

    missing = [file for file in files if not is_here(*file[:3])]
    if not missing:
        return
    with show(Download(name, sum(size for *_, size in missing), owner)) as download:
        for repo, file, revision, size in missing:
            download.start_file(size)
            hf_hub_download(repo, file, revision=revision, token=token, tqdm_class=download.bar_class())
            download.finish_file()
