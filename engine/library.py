"""What is in the models folder: the list on the page's Models panel, and its Download and Delete buttons."""

import shutil
import traceback
from dataclasses import dataclass
from threading import Thread

from . import downloads, prompt_helper
from .models import MODELS, PROMPT_HELPER, SHARED

SPARE = 1e9  # leave this much of the disk free after a download


class LibraryError(Exception):
    """Something the visitor can fix. The message is shown on the page."""


@dataclass(frozen=True)
class Item:
    key: str
    name: str
    size: int  # bytes
    folder: str
    file: downloads.File | None = None  # None for a whole folder of files
    model: str = ""  # the model this is a copy of, if any
    copy: str = ""


@dataclass(frozen=True)
class Row:
    """An item as the page shows it."""

    visible: bool
    text: str
    can_download: bool = False
    can_delete: bool = False
    warning: str = ""  # to read before deleting


def checkpoint(key, copy):
    model = MODELS[key]
    return downloads.File(model.repo, model.files[copy], model.revision, downloads.CHECKPOINTS, model.sizes[copy])


# What to take from a repo laid out for diffusers: everything but its own transformer
DIFFUSERS = {"files": ["scheduler/", "text_encoder", "tokenizer", "vae/", "model_index.json"], "last": "model_index.json"}


def last_shared_files(family):
    """The last file from each place that a family's text encoders and VAE come from, in order."""
    for source in SHARED[family]["sources"]:
        folder = "/".join(filter(None, (downloads.SHARED_PARTS, family, source.get("folder"))))
        yield {**DIFFUSERS, **source}, downloads.File(source["repo"], source.get("last", DIFFUSERS["last"]), source["revision"], folder)


def shared_files(family):
    """The text encoders, VAE and settings that every model of a family uses."""
    files = []
    for source, last in last_shared_files(family):
        wanted = tuple(source["files"])
        files += downloads.files_in(last.repo, last.revision, last.folder, lambda file, wanted=wanted: file.startswith(wanted), last=last.name)
    return files


ITEMS = {
    item.key: item
    for item in (
        *(
            Item(f"{key}-{copy}", f"{model.name} {copy}", model.sizes[copy], downloads.CHECKPOINTS, checkpoint(key, copy), key, copy)
            for key, model in MODELS.items() for copy in model.files
        ),
        *(
            Item(f"shared-{family}", f"{shared['name']} text encoders and VAE", shared["size"], f"{downloads.SHARED_PARTS}/{family}")
            for family, shared in SHARED.items()
        ),
        Item("helper", "Prompt helper (magic wand)", PROMPT_HELPER["size"], prompt_helper.FOLDER),
    )
}


def free_space():
    """Bytes left on the disk that holds the models folder."""
    folder = downloads.MODELS_DIR.absolute()
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free


class Library:
    def __init__(self, copy, manager=None, helper=None, models=tuple(MODELS)):
        self.copy = copy  # the one this graphics card uses
        self.models = models  # the ones on the page
        self.manager = manager
        self.helper = helper
        self.running = {}  # item key -> thread downloading it
        self.problems = {}  # item key -> why its download failed

    def rows(self):
        return {key: self.row(item) for key, item in ITEMS.items()}

    def row(self, item):
        size = f"{item.size / 1e9:.1f} GB"
        here = self._is_here(item)
        family = item.key.removeprefix("shared-") if item.key.startswith("shared-") else ""
        offered = item.model in self.models and item.copy == self.copy if item.model else (
            not family or any(MODELS[key].family == family for key in self.models)
        )
        if not offered and not here:
            return Row(False, "")
        if self._is_downloading(item):
            return Row(True, f"{size} · Downloading")
        if item.key in self.problems and not here:
            return Row(True, f"{size} · ⚠ {self.problems[item.key]}", can_download=True)
        if not here:
            return Row(True, f"{size} · Not downloaded", can_download=item.model != "" or item.key == "helper")
        if self._in_use(item):
            return Row(True, f"{size} · In use")
        if family and self._is_needed(family):
            return Row(True, f"{size} · Needed by {SHARED[family]['name']}")
        own = item.file and item.file.path.is_file() and not downloads.came_from_hugging_face(item.file)
        return Row(
            True, f"{size} · Downloaded" + (", not used on this graphics card" if item.model and item.copy != self.copy else ""),
            can_delete=True,
            warning="You added this file yourself, so Fluxxen may not be able to get the same one again." if own else "",
        )

    def download(self, key):
        """Start a download, which carries on if the page is closed."""
        item = ITEMS[key]
        if self._is_downloading(item) or self._is_here(item):
            return
        shared = self._missing_shared(item)
        needed = item.size + (shared.size if shared else 0) + SPARE
        if free_space() < needed:
            raise LibraryError(f"{item.name} needs {needed / 1e9:.0f} GB free, and there is {free_space() / 1e9:.0f} GB.")
        self.problems.pop(key, None)
        self.running[key] = Thread(target=self._download, args=(item,), daemon=True)
        self.running[key].start()

    def _download(self, item):
        try:
            if item.file:
                shared = self._missing_shared(item)
                downloads.fetch(item.name, [*(shared_files(MODELS[item.model].family) if shared else []), item.file])
            else:
                prompt_helper.download()
        except Exception as error:
            traceback.print_exc()
            self.problems[item.key] = f"The download stopped ({type(error).__name__}). Try again to carry on."

    def delete(self, key):
        """Remove an item's files, including any copy in Hugging Face's own cache, or no space would be freed."""
        item = ITEMS[key]
        if not self._is_here(item):
            return  # deleted from another page
        if self._is_downloading(item):
            raise LibraryError(f"{item.name} is being downloaded.")
        # Held while a model is loading or an image is being made
        if self.manager and not self.manager.lock.acquire(blocking=False):
            raise LibraryError("Fluxxen is busy. Try again when it has finished.")
        try:
            if not self.row(item).can_delete:
                raise LibraryError(f"{item.name} is in use.")
            if key == "helper" and self.helper:
                self.helper.unload()
            for file in [item.file] if item.file else self._files(item):
                downloads.remove(file)
        except OSError as error:
            raise LibraryError(f"Could not delete {item.name}: {error.strerror or type(error).__name__}.") from error
        finally:
            if self.manager:
                self.manager.lock.release()

    def _is_downloading(self, item):
        return item.key in self.running and self.running[item.key].is_alive()

    def _missing_shared(self, item):
        """What a model needs besides its own file, if that isn't here yet."""
        shared = item.model and ITEMS[f"shared-{MODELS[item.model].family}"]
        return shared if shared and not self._is_here(shared) else None

    def _is_needed(self, family):
        """Whether any model that uses these text encoders is loaded, here or on its way."""
        return any(
            MODELS[item.model].family == family and (self._in_use(item) or self._is_downloading(item) or self._is_here(item))
            for item in ITEMS.values() if item.model
        )

    def _in_use(self, item):
        return bool(self.manager and item.model and item.copy == self.copy and self.manager.is_loaded(item.model))

    def _is_here(self, item):
        """Whether it can be used without a download. One that is only in Hugging Face's cache counts."""
        file = item.file or self._last_file(item)
        return file.path.is_file() or bool(downloads.old_copies(file))

    def _last_file(self, item):
        """The file of a folder that is only there once the others are."""
        if item.key == "helper":
            return downloads.File(PROMPT_HELPER["repo"], "config.json", PROMPT_HELPER["revision"], item.folder)
        return list(last_shared_files(item.key.removeprefix("shared-")))[-1][1]

    def _files(self, item):
        """Every file of a folder, here or in the cache. The last one goes first, so that half a folder isn't used."""
        last = self._last_file(item)
        names = {last.name}
        for folder in (downloads.MODELS_DIR / last.folder, *(old.parent for old in downloads.old_copies(last))):
            names |= {
                path.relative_to(folder).as_posix() for path in folder.rglob("*")
                if path.is_file() and ".cache" not in path.relative_to(folder).parts
            }
        return [last._replace(name=name) for name in sorted(names, key=lambda name: name != last.name)]
