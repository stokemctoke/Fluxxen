"""Runs FLUX.3 Klein.

diffusers has it only as a modular pipeline, which can't stop part-way, report its steps, or move its parts on and off
the GPU like the pipelines of the other models. This puts the same steps in an ordinary pipeline. A test compares the two.
"""

from types import SimpleNamespace

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, DiffusionPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.loaders import Flux3LoraLoaderMixin
from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep, _prepare_image_ids
from diffusers.modular_pipelines.flux3.decoders import Flux3DecodeStep
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor
from diffusers.utils.torch_utils import randn_tensor

PIXELS = 16  # each side of the square that one image token covers
ROPE_SCALE = 0.5  # from diffusers' Flux3PrepareLatentsStep


class Flux3KleinPipeline(DiffusionPipeline, Flux3LoraLoaderMixin):
    model_cpu_offload_seq = "text_encoder->transformer->vae"

    def __init__(self, scheduler, vae, text_encoder, tokenizer, transformer):
        super().__init__()
        self.register_modules(
            scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, transformer=transformer,
        )

    @classmethod
    def from_pretrained(cls, folder, transformer, dtype, local_files_only=True):
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        options = {"local_files_only": local_files_only}
        return cls(
            scheduler=FlowMatchEulerDiscreteScheduler(),  # replaced by the model's own before every image
            vae=AutoencoderKLFlux2.from_pretrained(folder / "vae", torch_dtype=dtype, **options),
            text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(folder / "text_encoder", dtype=dtype, **options).eval(),
            tokenizer=AutoTokenizer.from_pretrained(folder / "text_encoder", **options),
            transformer=transformer,
        )

    def encode_prompt(self, prompt, max_sequence_length):
        # Its step wants a processor for text and images. Text alone needs only the tokenizer.
        processor = SimpleNamespace(apply_chat_template=self.tokenizer.apply_chat_template, tokenizer=self.tokenizer)
        embeds = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(
            self.text_encoder, processor, prompt, device=self._execution_device, max_sequence_length=max_sequence_length,
        )
        return embeds, Flux3TextRoPEInputsStep._prepare_text_ids(embeds)

    @torch.no_grad()
    def __call__(self, prompt_embeds, width, height, num_inference_steps, generator, callback_on_step_end=None, **unused):
        """Make one image. `unused` is what other models have and this one ignores, such as guidance."""
        # Not the transformer's dtype: the weights of a GGUF file are bytes
        device, dtype = self._execution_device, prompt_embeds.dtype
        rows, columns = height // PIXELS, width // PIXELS
        shape = (1, self.transformer.config.in_channels, rows, columns)
        latents = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32).to(dtype)
        latents = latents.flatten(2).transpose(1, 2)
        positions = {
            "img_ids": _prepare_image_ids(rows, columns, ROPE_SCALE).to(device),
            "txt_ids": Flux3TextRoPEInputsStep._prepare_text_ids(prompt_embeds).to(device),
        }

        self.scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / num_inference_steps, num_inference_steps), device=device)
        self.scheduler.set_begin_index(0)
        timesteps = self.scheduler.timesteps
        with self.progress_bar(total=len(timesteps)) as progress:
            for number, now in enumerate(timesteps):
                # This model is also told where each step should end up
                target = timesteps[number + 1] if number + 1 < len(timesteps) else torch.zeros_like(now)
                noise = self.transformer(
                    hidden_states=latents.to(dtype), encoder_hidden_states=prompt_embeds,
                    timestep=(now / 1000).expand(1).to(dtype), target_timestep=(target / 1000).expand(1).to(dtype),
                    return_dict=False, **positions,
                )[0]
                latents = self.scheduler.step(noise, now, latents, return_dict=False)[0]
                progress.update()
                if callback_on_step_end:
                    callback_on_step_end(self, number, now, {})

        latents = latents.transpose(1, 2).reshape(shape)
        average = self.vae.bn.running_mean.view(1, -1, 1, 1).to(device, latents.dtype)
        spread = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(device, latents.dtype)
        latents = Flux3DecodeStep._unpatchify_latents(latents * spread + average)
        image = self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0]
        self.maybe_free_model_hooks()
        return SimpleNamespace(images=Flux3ImageProcessor().postprocess(image, output_type="pil"))
