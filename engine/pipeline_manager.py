"""Loads the models and picks which one the pipeline uses."""

import gc
from pathlib import Path
from threading import RLock

from . import downloads
from .library import checkpoint, shared_files
from .models import CONFIG, MODELS, SHARED


class PipelineManager:
    """A pipeline for each family of models, whose text encoders and VAE are shared by every model of the family.

    With `keep_all`, all of these `models` are loaded at startup and stays loaded. ZeroGPU needs this: its
    workers are copies of this process, so a model loaded later would not reach the workers that
    are already running. Elsewhere only one model is held at a time, and switching replaces it.
    Switching to another family replaces the text encoders and VAE too.
    """

    device = "cuda"  # the tests use "cpu"

    def __init__(self, copy="Q8", low_vram=False, keep_all=False, models=tuple(MODELS)):
        self.copy = copy
        self.low_vram = low_vram
        self.keep_all = keep_all
        self.models = models
        self.pipes = {}  # family -> pipeline
        self.pipe = None  # the one in use
        self.transformers = {}
        self.loras = []  # files loaded into the current transformer
        self.encoded = (None, None)  # the last prompt read, and what the text encoders made of it
        # Off ZeroGPU everyone shares this pipeline, so only one thread may use it at a time.
        self.lock = RLock()

    def load(self, default):
        """Load the default model, and with `keep_all` the others too."""
        with self.lock:
            self._load(default)

    def _load(self, default):
        keys = [default, *(k for k in self.models if k != default)] if self.keep_all else [default]
        self._download_together(keys)
        for key in keys:
            self.transformers[key] = self._load_transformer(key, self._download(key))
        for key in keys:
            family = MODELS[key].family
            if family not in self.pipes:
                self.pipes[family] = self._load_pipeline(family, self.transformers[key])
        self.pipe = self.pipes[MODELS[default].family]
        self._place()

    def is_loaded(self, key):
        return key in self.transformers

    def ensure(self, key):
        """Return the pipeline, set up for `key`. Loads the model if it isn't loaded."""
        with self.lock:
            if not self.is_loaded(key) or self.pipe.transformer is not self.transformers[key]:
                self.use_loras([])  # the next model must not inherit them
            if not self.is_loaded(key):
                self._replace_with(key)
            self.pipe = self.pipes[MODELS[key].family]
            if self.pipe.transformer is not self.transformers[key]:
                self.pipe.register_modules(transformer=self.transformers[key])
                self._place()
            self.pipe.scheduler = self._scheduler(key)
            return self.pipe

    def use_loras(self, loras):
        """Apply exactly these LoRAs to the current model, and remove any others."""
        with self.lock:
            files = [lora.path for lora in loras]
            if files != self.loras:
                if self.low_vram:
                    self.pipe.remove_all_hooks()
                try:
                    if self.loras:
                        self.pipe.unload_lora_weights()
                    self.loras = []
                    for number, file in enumerate(files):
                        self.loras = files[: number + 1]  # before loading, so that a failure is cleaned up too
                        path = Path(file)
                        self.pipe.load_lora_weights(
                            str(path.parent), weight_name=path.name, adapter_name=f"lora{number}", local_files_only=True
                        )
                except Exception:
                    self.pipe.unload_lora_weights()
                    self.loras = []
                    raise
                finally:
                    self._place()
            if loras:
                self.pipe.set_adapters([f"lora{number}" for number in range(len(loras))], [lora.weight for lora in loras])

    def encode(self, prompt, max_length, loras=()):
        """What the text encoders make of a prompt, for the pipeline to use in place of the text.

        The last one is kept, because every image of a batch has the same prompt. In low-memory mode this saves
        moving the text encoders to the GPU and back for each image.
        """
        import torch

        with self.lock:
            # LoRAs count, because some of them change a text encoder too.
            key = (id(self.pipe), prompt, max_length, tuple((lora.path, lora.weight) for lora in loras))
            if self.encoded[0] != key:
                with torch.no_grad():
                    embeds, *pooled, _ = self.pipe.encode_prompt(prompt, max_sequence_length=max_length)
                self.encoded = key, {"prompt_embeds": embeds}
                if pooled:  # only FLUX.1 has these
                    self.encoded[1]["pooled_prompt_embeds"] = pooled[0]
            return self.encoded[1]

    def release(self):
        """After an interrupted image, move offloaded parts back off the GPU."""
        if self.low_vram:
            self.pipe.maybe_free_model_hooks()

    def _replace_with(self, key):
        if self.keep_all:
            raise ValueError(f"{key} was not loaded at startup")
        family = MODELS[key].family
        # First, so that a failed download leaves the old model working
        if family not in self.pipes:
            self._download_together([key])
        path = self._download(key)
        if self.pipe is not None:  # it is None if loading another family failed
            if self.low_vram:
                self.pipe.remove_all_hooks()
            self.pipe.register_modules(transformer=None)
        self.transformers.clear()
        if family not in self.pipes:
            self.pipes.clear()
            self.pipe, self.encoded = None, (None, None)
        self._free_memory()
        transformer = self._load_transformer(key, path)
        if family not in self.pipes:
            self.pipes[family] = self.pipe = self._load_pipeline(family, transformer)
            self.transformers[key] = transformer
            self._place()
        self.transformers[key] = transformer

    def _place(self):
        """Put the models where this memory mode wants them."""
        if self.low_vram:
            self.pipe.enable_model_cpu_offload()  # hooks belong to one transformer, so redo them each time
        else:
            for transformer in self.transformers.values():
                transformer.to(self.device)

    def _free_memory(self):
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    def _download_together(self, keys):
        """Get models and what their families need as one download, so that the page can say how long all of it takes."""
        files = [file for family in dict.fromkeys(MODELS[key].family for key in keys) for file in shared_files(family)]
        checkpoints = [checkpoint(key, self.copy) for key in keys]
        downloads.fetch(" and ".join([*(MODELS[key].name for key in keys), "text encoders"]), files + checkpoints)

    def _download(self, key):
        model, file = MODELS[key], checkpoint(key, self.copy)
        print(f"{'Loading' if downloads.is_here(file) else 'Getting'} {model.name} {self.copy}.", flush=True)
        downloads.fetch(model.name, [file])
        return str(file.path)

    def _load_transformer(self, key, path):
        import diffusers
        import torch

        with downloads.working(f"Loading {MODELS[key].name}"):
            return getattr(diffusers, SHARED[MODELS[key].family]["transformer"]).from_single_file(
                path,
                config=str(CONFIG / "transformers" / key),
                quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                dtype=torch.bfloat16,
            )

    def _load_pipeline(self, family, transformer):
        import diffusers
        import torch

        print(f"Loading the text encoders of {SHARED[family]['name']}.", flush=True)
        with downloads.working("Loading text encoders"):
            pipe = getattr(diffusers, SHARED[family]["pipeline"]).from_pretrained(
                downloads.MODELS_DIR / downloads.SHARED_PARTS / family,
                local_files_only=True,
                transformer=transformer,
                dtype=torch.bfloat16,
            )
            pipe.set_progress_bar_config(disable=True)
            if not self.low_vram:
                pipe.to(self.device)
            return pipe

    def _scheduler(self, key):
        from diffusers import FlowMatchEulerDiscreteScheduler

        return FlowMatchEulerDiscreteScheduler(**MODELS[key].scheduler)
