"""Loads the models and picks which one the pipeline uses."""

import gc
from pathlib import Path
from threading import RLock

from . import downloads
from .models import CONFIG, MODELS, SHARED


class PipelineManager:
    """One pipeline, whose text encoders and VAE are shared by every model of the family.

    With `keep_all`, every model is loaded at startup and stays loaded. ZeroGPU needs this: its
    workers are copies of this process, so a model loaded later would not reach the workers that
    are already running. Elsewhere only one model is held at a time, and switching replaces it.
    """

    def __init__(self, copy="Q8", low_vram=False, keep_all=False):
        self.copy = copy
        self.low_vram = low_vram
        self.keep_all = keep_all
        self.pipe = None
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
        import torch
        from diffusers import FluxPipeline

        family = MODELS[default].family
        keys = [default, *(k for k in MODELS if k != default)] if self.keep_all else [default]
        self._download_together(keys, family)
        for key in keys:
            self.transformers[key] = self._load_transformer(key, self._download(key))

        print("Loading text encoders.", flush=True)
        with downloads.working("Loading text encoders"):
            self.pipe = FluxPipeline.from_pretrained(
                downloads.MODELS_DIR / downloads.SHARED_PARTS / family,
                local_files_only=True,
                transformer=self.transformers[default],
                dtype=torch.bfloat16,
            )
            self.pipe.set_progress_bar_config(disable=True)
            if not self.low_vram:
                self.pipe.to("cuda")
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
            key = (prompt, max_length, tuple((lora.path, lora.weight) for lora in loras))
            if self.encoded[0] != key:
                with torch.no_grad():
                    embeds, pooled, _ = self.pipe.encode_prompt(prompt, max_sequence_length=max_length)
                self.encoded = key, {"prompt_embeds": embeds, "pooled_prompt_embeds": pooled}
            return self.encoded[1]

    def release(self):
        """After an interrupted image, move offloaded parts back off the GPU."""
        if self.low_vram:
            self.pipe.maybe_free_model_hooks()

    def _replace_with(self, key):
        if self.keep_all:
            raise ValueError(f"{key} was not loaded at startup")
        path = self._download(key)  # first, so that a failed download leaves the old model working
        if self.low_vram:
            self.pipe.remove_all_hooks()
        self.pipe.register_modules(transformer=None)
        self.transformers.clear()
        self._free_memory()
        self.transformers[key] = self._load_transformer(key, path)

    def _place(self):
        """Put the models where this memory mode wants them."""
        if self.low_vram:
            self.pipe.enable_model_cpu_offload()  # hooks belong to one transformer, so redo them each time
        else:
            for transformer in self.transformers.values():
                transformer.to("cuda")

    def _free_memory(self):
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    def _download_together(self, keys, family):
        """Get everything for a first start as one download, so that the page can say how long all of it takes."""
        shared = SHARED[family]
        parts = ("scheduler/", "text_encoder", "tokenizer", "vae/", "model_index.json")  # not its own transformer
        files = downloads.files_in(
            shared["repo"], shared["revision"], f"{downloads.SHARED_PARTS}/{family}",
            lambda file: file.startswith(parts), last="model_index.json",
        )
        checkpoints = [self._file(key) for key in keys]
        if not all(downloads.is_here(file) for file in checkpoints):
            try:
                checkpoints = [self._with_size(file) for file in checkpoints]
            except Exception as error:
                print(f"Could not check the size: {type(error).__name__}", flush=True)
        downloads.fetch(" and ".join([*(MODELS[key].name for key in keys), "text encoders"]), files + checkpoints)

    def _file(self, key):
        model = MODELS[key]
        return downloads.File(model.repo, model.files[self.copy], model.revision, downloads.CHECKPOINTS)

    def _with_size(self, file):
        return downloads.files_in(file.repo, file.revision, file.folder, lambda name: name == file.name, last=file.name)[0]

    def _download(self, key):
        model, file = MODELS[key], self._file(key)
        print(f"{'Loading' if downloads.is_here(file) else 'Getting'} {model.name} {self.copy}.", flush=True)
        downloads.fetch(model.name, [file])
        return str(file.path)

    def _load_transformer(self, key, path):
        import torch
        from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig

        with downloads.working(f"Loading {MODELS[key].name}"):
            return FluxTransformer2DModel.from_single_file(
                path,
                config=str(CONFIG / "transformers" / key),
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                dtype=torch.bfloat16,
            )

    def _scheduler(self, key):
        from diffusers import FlowMatchEulerDiscreteScheduler

        return FlowMatchEulerDiscreteScheduler(**MODELS[key].scheduler)
