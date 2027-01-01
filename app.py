"""Fluxxen's page. Model code lives in engine/."""

import runtime  # first: it imports `spaces`, which must come before torch

import random
import re
import tempfile
import time
import traceback
import zipfile
from dataclasses import replace
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import gradio as gr
from PIL import Image

from engine.generate import (
    MAX_SEED, GenerationRequest, estimate_seconds, generate, generate_placeholder, note_step, split_prompts,
)
from engine import downloads, loras, prompt_helper, sheets
from engine.library import ITEMS, Library, LibraryError, free_space
from engine.metadata import describe, save_png
from engine.models import DEFAULT_MODEL, MODELS
from engine.pipeline_manager import PipelineManager
from engine.presets import (
    ASPECTS, CUSTOM, DEFAULT_ASPECT, DEFAULT_QUALITY, MAX_IMAGES, MAX_SHEET, MAX_TOTAL, MAX_TOTAL_ON_SPACE,
    MIN_SIDE, MULTIPLE, QUALITIES, guidance_for, size_for, steps_for,
)
from engine.styles import STYLES, apply_styles, in_order
from ui import theme
from ui.session import Session

plan = runtime.memory_plan()
OFFERED = runtime.models_to_offer()
START_MODEL = DEFAULT_MODEL if DEFAULT_MODEL in OFFERED else OFFERED[0]
manager = helper = None
if not runtime.DRY_RUN:
    manager = PipelineManager(copy=plan.copy, low_vram=plan.low_vram, keep_all=runtime.ON_ZEROGPU, models=OFFERED)
    helper = prompt_helper.PromptHelper()
    if runtime.ON_ZEROGPU:
        # Everything has to be loaded before the page opens. Elsewhere, see Startup.
        manager.load(START_MODEL)
        helper.load()
library = Library(plan.copy, manager, helper, OFFERED)
most_images = MAX_TOTAL_ON_SPACE if runtime.ON_SPACE else MAX_TOTAL
most_in_sheet = MAX_TOTAL_ON_SPACE if runtime.ON_SPACE else MAX_SHEET
if runtime.is_public_space():
    loras.ignore_token()  # or visitors could use the owner's private LoRAs


class Startup:
    """Loads the first model while the page is already open, so that a long first download can be followed there."""

    def __init__(self):
        self.ready = Event()
        self.problem = ""
        self.thread = None

    def begin(self):
        if self.ready.is_set() or (self.thread and self.thread.is_alive()):
            return
        self.problem = ""
        self.thread = Thread(target=self._load, daemon=True)  # daemon, so that Ctrl+C still ends the app
        self.thread.start()

    def _load(self):
        try:
            manager.load(START_MODEL)
            self.ready.set()
            print("Fluxxen is ready.", flush=True)
        except Exception as error:
            traceback.print_exc()
            reason = " ".join(str(error).split())[:200]
            self.problem = f"Fluxxen couldn't get its models ready. {type(error).__name__}: {reason.rstrip('.')}. Press Generate to try again."

    def wait(self, stop_file):
        """Wait until the model is loaded. False if the visitor pressed Stop first."""
        self.begin()  # tries again if it failed earlier
        while not self.ready.wait(0.5):
            if stop_file.exists():
                return False
            if self.problem:
                raise gr.Error(self.problem, print_exception=False)
        return True


startup = Startup()
if manager is None or runtime.ON_ZEROGPU:
    startup.ready.set()


@runtime.gpu(duration=estimate_seconds)
def generate_on_gpu(request, stop_file, steps_file):
    return generate(request, manager, stop_file, steps_file)


def make_image(request, stop_file, steps_file):
    if runtime.DRY_RUN:
        for _ in range(request.steps):
            time.sleep(2 / request.steps)
            note_step(steps_file)
        return generate_placeholder(request)
    try:
        return generate_on_gpu(request, stop_file, steps_file)
    except Exception as error:
        if "OutOfMemory" in type(error).__name__:
            raise gr.Error("The GPU ran out of memory. Try a smaller image.") from error
        raise


@runtime.gpu(duration=prompt_helper.SECONDS)
def write_on_gpu(prompt, seed):
    with manager.lock:
        if helper.model is None:
            helper.load()
        return helper.write(prompt, seed)


def enhance_prompt(text, sources):
    """A richer version of every prompt in the box, or "" if none of them worked."""
    prompts = split_prompts(text)
    richer = [enhance_one(prompt, sources) for prompt in prompts]
    if not all(richer):
        gr.Warning(
            "The prompt helper didn't work for every prompt, so some are unchanged." if any(richer)
            else "The prompt helper didn't work this time, so your prompt is unchanged."
        )
    return "\n\n".join(new or old for new, old in zip(richer, prompts)) if any(richer) else ""


def enhance_one(prompt, sources):
    if runtime.DRY_RUN:
        time.sleep(1)
        text = f"{prompt}, as the prompt helper would describe it ({random.randint(100, 999)})."
    else:
        try:
            text = write_on_gpu(prompt, random.randint(0, MAX_SEED))
        except Exception as error:
            print(f"Prompt helper failed: {type(error).__name__}: {error}", flush=True)
            text = ""
    if not text:
        return ""
    text = prompt_helper.drop_unwanted(text, prompt) or prompt
    return prompt_helper.keep_words(text, prompt, trigger_words(sources))


def improve(prompt, rewrite, *sources):
    """The wand: replace the prompt with a richer one. `rewrite` holds the visitor's own words and the last result."""
    prompt = (prompt or "").strip()
    if not prompt:
        gr.Warning("Type a prompt first.")
        return
    if too_many := over_limit(len(split_prompts(prompt))):
        gr.Warning(too_many)
        return
    own, written = rewrite
    if prompt != written:  # typed or edited since, so start from this
        own = prompt
    if helper and helper.model is None:
        gr.Info("The prompt helper has to load first. Your prompt changes by itself after that.")
    yield gr.update(interactive=False), *wand(busy=True), gr.skip(), gr.skip()
    text = enhance_prompt(own, sources)
    if text:
        yield gr.update(value=text, interactive=True), *wand(), gr.update(visible=True), (own, text)
    else:
        yield gr.update(interactive=True), *wand(), gr.skip(), gr.skip()


PANELS = {"styles": "Styles", "loras": "LoRAs", "models": "Models", "xyz": "XYZ"}
MANAGE = runtime.can_manage_models()


def wand(busy=False):
    """The wand button, and Generate, which waits for it."""
    return gr.update(interactive=not busy, elem_classes=["tool", "busy"] if busy else ["tool"]), gr.update(interactive=not busy)


def undo_improve(rewrite):
    return rewrite[0], gr.update(visible=False), ("", "")


def lora_slots(values):
    """The slots in use, as (source, file, weight)."""
    slots = [values[i : i + 3] for i in range(0, len(values), 3)]
    return [(source.strip(), file, weight) for source, file, weight in slots if (source or "").strip() and weight]


def get_lora(source, file, weight, model_key, owner=None):
    try:
        lora = loras.choose(source, file, weight, download=not runtime.DRY_RUN, owner=owner)
        if manager:
            loras.check_fits(lora, manager.transformers[model_key], MODELS[model_key].family)
        return lora
    except loras.LoraError as error:
        raise gr.Error(str(error), print_exception=False) from error


def within_range(slider, value, original=gr.Slider.preprocess):
    """Bring a value outside a slider's range back inside it.

    Gradio raises an error instead. That happened on switching from Dev to Schnell, when the page still sent
    Dev's 28 steps although the most for Schnell is 12.
    """
    if value is not None:
        value = min(max(value, slider.minimum), slider.maximum)
    return original(slider, value)


# Replaced here rather than in a subclass, because Gradio writes a .pyi file into the project for each subclass.
gr.Slider.preprocess = within_range

NO_FILE = gr.update(choices=[], value=None, visible=False)
EMPTY_SLOT = (None, NO_FILE, 1.0)  # source, file, weight


def look_up_lora(source, file=None, model_key=START_MODEL):
    """After a LoRA or a model is chosen: its files to pick from, what to know about it, and its Remove button."""
    if not (source or "").strip():
        return NO_FILE, "", gr.update(visible=False)
    remove = gr.update(visible=True)
    try:
        name, typed = loras.parse_source(source)
        found = loras.find(name)
    except loras.LoraError as error:
        return NO_FILE, f"⚠ {error}", remove
    file = next((f for f in (file, typed) if f in found.files), found.best_file)
    trigger = found.trigger.replace("`", "")[:200]
    hint = f"Trigger words: `{trigger}`" if trigger else "No trigger words listed."
    if found.base and not set(found.base) & set(loras.LORA_BASES[MODELS[model_key].family]):
        hint = f"⚠ Made for `{found.base[0].replace('`', '')[:100]}`, so it may not fit."
    return gr.update(choices=sorted(found.files), value=file, visible=len(found.files) > 1), hint, remove


def trigger_words(sources):
    words = []
    for source in sources:
        try:
            words.append(loras.find(loras.parse_source(source)[0]).trigger)
        except loras.LoraError:
            continue
    return [word for word in words if word]


def add_triggers(prompt, added, *sources):
    """Put the chosen LoRAs' trigger words in the prompt, unless they are there already. Also returns what was added."""
    added = list(added)
    prompts = split_prompts(prompt) or [""]
    for trigger in trigger_words(sources):
        without = [text for text in prompts if trigger.lower() not in text.lower()]
        prompts = [f"{trigger}, {text}".removesuffix(", ") if text in without else text for text in prompts]
        if without:
            added.append(trigger)
    return "\n\n".join(prompts), added


def drop_triggers(prompt, added, *sources):
    """After a LoRA is removed or swapped, take out the trigger words the button added for it.

    Words that were typed, or that are part of a sentence by now, stay.
    """
    kept = trigger_words(sources)
    unused = [trigger for trigger in added if trigger not in kept]
    if not unused:
        return gr.skip(), gr.skip()
    prompts = split_prompts(prompt)
    for trigger in unused:
        words = re.escape(trigger)
        prompts = [re.sub(rf"(?:^|(?<=, )){words}, |(?:^|, ){words}\s*$", "", text, count=1) for text in prompts]
    text = "\n\n".join(prompts)
    return text if text != prompt else gr.skip(), [trigger for trigger in added if trigger in kept]


def over_limit(total, sheet=None):
    """What to say about more images than one click can make, or ""."""
    most = most_in_sheet if sheet else most_images
    use = "fewer values" if sheet else "fewer prompts or images"
    return f"That is {total} images, and the most at once is {most}. Use {use}." if total > most else ""


def in_threes(values):
    return [tuple(values[i : i + 3]) for i in range(0, len(values), 3)]


def count_images(prompt, count, *axes):
    """The number on Generate, and how it was worked out."""
    prompts = split_prompts(prompt)
    try:
        sheet = sheets.read(in_threes(axes), prompts)
    except sheets.SheetError as error:
        return "Generate", gr.update(value=f"⚠ XYZ: {error}", visible=True)
    if sheet:
        total = sheet.count
        sizes = " × ".join(str(length) for length, (name, _) in zip(sheet.shape, sheet.axes) if name)
        note = f"XYZ sheet: {f'{sizes} = ' if '×' in sizes else ''}{total} images. {sheet.describe()}"
    else:
        total = len(prompts) * count
        several = f"{len(prompts)} prompts × {count} image{'s' * (count > 1)}. A blank line starts a new prompt."
        note = several if len(prompts) > 1 else ""
    if too_many := over_limit(total, sheet):
        note = f"⚠ {too_many}"
    return f"Generate {total}" if total > 1 else "Generate", gr.update(value=note, visible=bool(note))


def choose_axis(name, *sources):
    """After an axis is chosen: an empty box to type values in or a list to pick from, and what to know about it."""
    example, hint = sheets.TYPED.get(name, ("", sheets.PICKED.get(name, sheets.PROMPTS_HINT if name else "")))
    return (
        gr.update(value="", placeholder=example, visible=name in sheets.TYPED),
        gr.update(value=[], choices=axis_choices(name, sources), visible=name in sheets.PICKED),
        gr.update(value=hint, visible=bool(hint)),
    )


def axis_choices(name, sources):
    if name not in sheets.LORA_FILES:
        return sheets.fixed_choices(name, OFFERED)
    try:
        source, _ = loras.parse_source(sources[sheets.LORA_FILES.index(name)])
        return sorted(loras.find(source).files) if "/" in source else list(loras.local_files())
    except loras.LoraError:
        return []


def refresh_files(name, *sources):
    """A LoRA was swapped, so an axis of its files needs the new one's."""
    return gr.update(value=[], choices=axis_choices(name, sources)) if name in sheets.LORA_FILES else gr.skip()


def clear_axes():
    return ["", *choose_axis("")] * len(sheets.LETTERS)


def sheet_guidance(model, setup_model, guidance):
    """The chosen guidance. Left at the default, every model keeps its own default, as Dev's doesn't suit Krea."""
    chosen = setup_model.guidance_range and guidance is not None and guidance != setup_model.guidance
    return guidance_for(model, guidance if model is setup_model or chosen else None)


def sheet_request(first, cell, setup_model, quality, custom_steps, guidance):
    """One image of a sheet, without its LoRAs: the settings on the page with this cell's in their place."""
    model = MODELS[cell.get(sheets.MODEL, setup_model.key)]
    steps = cell.get(sheets.STEPS, steps_for(model, quality, custom_steps))
    steps = model.steps.get(steps, steps)  # it can be a name, such as Speed
    if steps > model.max_steps:
        raise sheets.SheetError(f"{steps} steps is too many for {model.name}. The most is {model.max_steps}.")
    if sheets.GUIDANCE in cell and not model.guidance_range:
        raise sheets.SheetError(f"{model.name} has no guidance, so it can't be in a guidance sheet. Use FLUX.1 Dev or Krea.")
    style = cell.get(sheets.STYLE)
    return replace(
        first,
        prompt=cell.get(sheets.PROMPTS, first.prompt),
        model=model.key,
        steps=steps,
        guidance=cell.get(sheets.GUIDANCE, sheet_guidance(model, setup_model, guidance)),
        seed=cell.get(sheets.SEED, first.seed),
        styles=first.styles if style is None else in_order([style]),
    )


def swap_words(requests, sheet):
    """Put each cell's words in the place of the first ones, which are in the prompt already."""
    words = dict(sheet.axes).get(sheets.WORDS)
    if not words:
        return requests
    return [
        replace(request, prompt=request.prompt.replace(words[0], cell[sheets.WORDS]))
        for request, cell in zip(requests, sheet.cells())
    ]


def sheet_slots(values, cell):
    """The LoRA slots as `lora_slots` gives them, with this cell's weights and files in their place."""
    slots = []
    for number, (source, file, weight) in enumerate(in_threes(values)):
        source = (source or "").strip()
        names = sheets.LORA_WEIGHTS[number], sheets.LORA_FILES[number]
        if not source and any(name in cell for name in names):
            raise sheets.SheetError(f"LoRA {number + 1} is empty. Choose one in the LoRAs panel first.")
        weight = cell.get(names[0], weight)
        if names[1] in cell:
            file = cell[names[1]]
            source = source if "/" in source else file  # a file on this computer is its own source
        slots += [source, file, weight]
    return lora_slots(slots)


def quickest_order(requests, slots):
    """Positions sorted so that models, then LoRAs, then prompts, change as little as possible. Each change takes time."""
    models = list(dict.fromkeys(request.model for request in requests))
    models.sort(key=lambda key: not (manager and manager.is_loaded(key)))  # the one in use first
    families = list(dict.fromkeys(MODELS[key].family for key in models))  # each has its own text encoders to load
    models.sort(key=lambda key: families.index(MODELS[key].family))
    files = [tuple(slot[:2] for slot in used) for used in slots]
    texts = [(request.final_prompt, tuple(used)) for request, used in zip(requests, slots)]  # see PipelineManager.encode
    first_files, first_texts = list(dict.fromkeys(files)), list(dict.fromkeys(texts))
    return sorted(
        range(len(requests)),
        key=lambda i: (models.index(requests[i].model), first_files.index(files[i]), first_texts.index(texts[i])),
    )


def create_from_page(session, *values):
    """`create`, with the sheet's axes before the other controls."""
    most = 3 * len(sheets.LETTERS)
    yield from create(session, *values[most:], axes=values[:most])


def create(
    session, prompt, model_key, aspect, width, height, count, quality, custom_steps, styles, random_seed, seed, guidance,
    *lora_values, axes=(),
):
    """Make a batch of images or an XYZ sheet, one image at a time, updating the page after each."""
    prompts = split_prompts(prompt)
    if not prompts:
        gr.Warning("Type a prompt first.")
        return
    model = MODELS[model_key]
    size = size_for(aspect, width, height, model.max_megapixels)
    first = GenerationRequest(
        prompt=prompts[0],
        model=model.key,
        width=size[0],
        height=size[1],
        steps=steps_for(model, quality, custom_steps),
        guidance=guidance_for(model, guidance),
        seed=random.randint(0, MAX_SEED) if random_seed or seed is None else int(seed),
        count=count,
        styles=in_order(styles),
    )
    try:
        sheet = sheets.read(in_threes(axes), prompts)
        total = sheet.count if sheet else len(prompts) * count
        if too_many := over_limit(total, sheet):
            gr.Warning(too_many)
            return
        if sheet:
            first = replace(first, count=1)
            cells = sheet.cells()
            requests = swap_words([sheet_request(first, cell, model, quality, custom_steps, guidance) for cell in cells], sheet)
            slots = [sheet_slots(lora_values, cell) for cell in cells]
            if len({MODELS[request.model].family for request, used in zip(requests, slots) if used}) > 1:
                raise sheets.SheetError("A LoRA only fits the kind of model it was made for. Remove it, or compare models of one kind.")
            order = quickest_order(requests, slots)
        else:
            requests = [request for prompt in prompts for request in replace(first, prompt=prompt).each()]
            slots = [lora_slots(lora_values)] * total
            order = range(total)
    except sheets.SheetError as error:
        gr.Warning(f"XYZ: {error}")
        return

    stop_file = runtime.stop_file(session.job)
    steps = [requests[position].steps for position in order]
    batch = session.start(size, f"{model.name} {plan.copy}", steps, sheet, order if sheet else ())

    if not startup.ready.is_set():
        session.status = "Getting ready. Your image starts by itself after that…"
        yield render(session)
        if not startup.wait(stop_file):
            return
    model = MODELS[requests[order[0]].model]
    if manager and not manager.is_loaded(model.key):
        session.status = f"Loading {model.name}…"
        yield render(session)
        manager.ensure(model.key)  # here, so that the image's time doesn't include it

    chosen = {}  # every LoRA is fetched before the first image, so that a problem shows at once
    for source, file, weight in [slot for position in order for slot in slots[position]]:
        if (source, file) not in chosen:
            session.status = f"Getting LoRA {source}…"
            yield render(session)
            chosen[source, file] = get_lora(source, file, weight, model.key, session.job)
    for position, used in enumerate(slots):
        picked = tuple(replace(chosen[source, file], weight=loras.clamp(weight)) for source, file, weight in used)
        if len({(lora.source, lora.file) for lora in picked}) < len(picked):
            raise gr.Error("The same LoRA is in two slots. Use one slot and raise its weight.", print_exception=False)
        requests[position] = replace(requests[position], loras=picked)

    for number, position in enumerate(order, start=1):
        request, model = requests[position], MODELS[requests[position].model]
        if manager and not manager.is_loaded(model.key):
            session.status = f"Loading {model.name}…"
            yield render(session)
            manager.ensure(model.key)
            if stop_file.exists():
                return
        progress = f"Creating image {number} of {total}" if total > 1 else "Creating"
        session.status = f"{progress} with {model.name}…"
        yield render(session)

        started = time.perf_counter()
        image = make_image(request, str(stop_file), str(runtime.steps_file(session.job)))
        seconds = time.perf_counter() - started
        if image is None or stop_file.exists():
            return

        settings = describe(request, plan.copy)
        path = runtime.outputs_dir() / f"{datetime.now():%H%M%S}-{request.seed}-{uuid4().hex[:6]}.png"
        save_png(image, path, settings)
        batch.items.append({"path": str(path), "settings": settings, "seconds": seconds})
    session.status = ""
    yield render(session)


@lru_cache(maxsize=32)
def waiting_image(size):
    """An empty slot with the right shape. The page colours it, makes it pulse and fills it."""
    folder = Path(tempfile.mkdtemp(prefix="fluxxen-waiting-"))
    path = folder / f"{size[0]}x{size[1]}.png"
    Image.new("RGBA", size, (0, 0, 0, 0)).save(path)
    return str(path)


def batch_zip(batch):
    """A finished batch as one file, or None if there is nothing to gain from one."""
    if not batch or batch.running or len(batch.items) < 2:
        return None
    if not batch.zip:
        first = Path(batch.items[0]["path"])
        path = Path(tempfile.mkdtemp(prefix="fluxxen-batch-")) / f"fluxxen-{first.stem}.zip"
        with zipfile.ZipFile(path, "w") as file:  # PNGs are compressed already
            for item in batch.items:
                file.write(item["path"], Path(item["path"]).name)
            if picture := sheet_picture(batch):
                file.write(picture, Path(picture).name)
        batch.zip = str(path)
    return batch.zip


def sheet_notes(batch):
    """What a sheet's labels leave out: the prompt, and the settings that its axes don't change."""
    names, every = [name for name, _ in batch.sheet.axes], [item["settings"] for item in batch.items]

    def values(key, axis=None, among=every):
        """The values in use, as text. More than one if they follow the model."""
        found = dict.fromkeys(f"{one[key]:g}" if isinstance(one[key], float) else str(one[key]) for one in among)
        return "" if axis in names else "/".join(found)

    first = every[0]
    parts = ["" if sheets.MODEL in names else f"{MODELS[first['model']].name} {first['copy']}", f"{first['width']} × {first['height']}"]
    parts += [f"{text} steps" for text in [values("steps", sheets.STEPS)] if text]
    guided = [one for one in every if MODELS[one["model"]].guidance_range]  # the others ignore it
    parts += [f"guidance {text}" for text in [values("guidance", sheets.GUIDANCE, guided)] if text]
    parts += [f"seed {text}" for text in [values("seed", sheets.SEED)] if text]
    parts += [] if sheets.STYLE in names else first["styles"]
    weights = {}
    for one in every:
        for lora in one["loras"]:
            weights.setdefault(lora["file"].removesuffix(".safetensors"), set()).add(lora["weight"])
    if not {*sheets.LORA_FILES} & {*names}:
        parts += [f"{name} {min(used):g}" if len(used) == 1 and not {*sheets.LORA_WEIGHTS} & {*names} else name for name, used in weights.items()]
    settings = " · ".join(part for part in parts if part)
    return [settings] if sheets.PROMPTS in names else [" ".join(first["prompt"].split()), settings]


def sheet_picture(batch):
    """A finished sheet as one labelled picture, or None."""
    if not batch or not batch.sheet or batch.running or not batch.items:
        return None
    if not batch.picture:
        pictures = {place: item["path"] for place, item in batch.placed().items()}
        path = runtime.outputs_dir() / f"{datetime.now():%H%M%S}-sheet-{uuid4().hex[:6]}.jpg"
        sheets.draw(batch.sheet, batch.size, pictures, sheet_notes(batch)).save(path, quality=93, subsampling=0)
        batch.picture = str(path)
    return batch.picture


def grid_images(batch):
    """What the grid shows, as (path, caption). Images that aren't made yet are empty slots of the right shape."""
    placed = batch.placed()
    captions = batch.sheet.captions() if batch.sheet else [None] * batch.slots
    return [(placed[place]["path"] if place in placed else waiting_image(batch.size), captions[place]) for place in range(batch.slots)]


def render(session):
    """Everything on the page that depends on the session, in the order of `view`."""
    batch, shown = session.batch, session.shown()
    items = session.items()
    zipped, picture = batch_zip(batch), sheet_picture(batch)
    return (
        gr.update(value=shown and shown["path"], visible=bool(shown) or not batch),
        gr.update(
            value=grid_images(batch) if batch else [], visible=bool(batch) and not shown,
            columns=batch.columns if batch else 1, selected_index=None,
        ),
        session.status or describe_view(batch, shown),
        gr.update(visible=bool(shown) and batch.slots > 1),
        *[gr.update(visible=bool(shown))] * 3,
        gr.update(value=shown and shown["path"], visible=bool(shown)),
        gr.update(value=zipped, visible=bool(zipped)),
        gr.update(value=picture, visible=bool(picture)),
        gr.update(value=[(item["path"], None) for item in items], visible=bool(items), selected_index=None),
        theme.batch_css(session),
    )


def describe_view(batch, shown):
    if shown:
        settings = shown["settings"]
        caption = ""
        if batch.sheet:
            place = next(place for place, item in batch.placed().items() if item is shown)
            caption = f"{batch.sheet.captions()[place]} · "
        return f"{caption}Seed {settings['seed']} · {MODELS[settings['model']].name} {settings['copy']} · {shown['seconds']:.1f} s"
    if batch:
        made = batch.sheet.describe() if batch.sheet else batch.model_name
        return f"{len(batch.items)} images · {made} · {sum(i['seconds'] for i in batch.items):.1f} s"
    return ""


def open_from_grid(session, event: gr.SelectData):
    item = session.batch and session.batch.placed().get(event.index)
    if item:  # not an empty slot
        session.open(item)
    return render(session)


def open_from_history(session, event: gr.SelectData):
    session.open(session.items()[event.index])
    return render(session)


def back_to_batch(session):
    session.close()
    return render(session)


def describe_setup(model_key, aspect, width, height, quality, custom_steps):
    """What the chosen settings add up to, and which custom controls are needed."""
    model = MODELS[model_key]
    width, height = size_for(aspect, width, height, model.max_megapixels)
    note = f"{width} × {height} · {steps_for(model, quality, custom_steps)} steps · {model.licence} licence"
    return note, gr.update(visible=aspect == CUSTOM), gr.update(visible=quality == CUSTOM)


def model_controls(model_key, steps=None, guidance=None):
    """The steps and guidance sliders for a model, at its own defaults unless told otherwise."""
    model = MODELS[model_key]
    if model.guidance_range is None:
        guidance_slider = gr.update(visible=False)
    else:
        low, high = model.guidance_range
        guidance_slider = gr.update(
            minimum=low, maximum=high, value=model.guidance if guidance is None else guidance, visible=True
        )
    return gr.update(maximum=model.max_steps, value=steps or model.steps[DEFAULT_QUALITY]), guidance_slider


def step_choices(model_key):
    """The step settings, each with its number of steps for this model."""
    return [*((f"{name} ({MODELS[model_key].steps[name]})", name) for name in QUALITIES), CUSTOM]


def preview_prompt(prompt, styles):
    final = "\n\n".join(apply_styles(one, styles) for one in split_prompts(prompt))
    return gr.update(value=final, visible=bool(styles))


def setup_label(model_key, aspect, quality, count):
    """The Setup heading, which says what is chosen even while the panel is closed."""
    images = f"{count} image{'s' * (count > 1)}"
    return gr.update(label=f"Setup · {MODELS[model_key].name.removeprefix("FLUX.1 ")} · {aspect} · {quality} · {images}")


def list_active(styles, *lora_values):
    """The styles and LoRAs in use, all ticked. Unticking one removes it."""
    choices = [(name, f"style:{name}") for name in in_order(styles)]
    for number in range(0, len(lora_values), 2):
        source, weight = lora_values[number : number + 2]
        if (source or "").strip() and weight:
            choices.append((f"{source.rstrip('/').split('/')[-1]} {weight:.2f}", f"lora:{number // 2}"))
    return gr.update(choices=choices, value=[value for _, value in choices], visible=bool(choices))


def remove_active(kept, styles, *lora_values):
    """After one was unticked: the styles, and every LoRA slot. A LoRA at weight 0 wasn't listed, so it stays."""
    slots = [
        [gr.skip()] * 3 if f"lora:{number}" in kept or not (source and weight) else EMPTY_SLOT
        for number, (source, weight) in enumerate(zip(lora_values[::2], lora_values[1::2]))
    ]
    return [name for name in styles or [] if f"style:{name}" in kept], *[value for slot in slots for value in slot]


def show_slots(shown, *sources):
    """Which LoRA slots are on the page: those opened with Add LoRA, and any that are filled."""
    shown = sorted({*shown, *(number for number, source in enumerate(sources) if source)}) or [0]
    return shown, theme.lora_css(shown, loras.MAX_LORAS), gr.update(visible=len(shown) < loras.MAX_LORAS)


def close_slot(number, shown, *sources):
    return show_slots([other for other in shown if other != number], *sources)


def add_slot(shown, *sources):
    free = [number for number in range(loras.MAX_LORAS) if number not in shown]
    return show_slots([*shown, *free[:1]], *sources)


def list_models(seen=None):
    """The rows of the Models panel, or nothing if they are as they were."""
    rows = library.rows()
    space = f"{free_space() / 1e9:.0f} GB"
    if seen == (rows, space):
        return gr.skip()
    updates = []
    for key in ITEMS:
        row, same = rows[key], seen and seen[0][key] == rows[key]
        if same:
            updates += [gr.skip()] * 5  # so that an open question stays open
            continue
        updates += [
            gr.update(visible=row.visible), theme.model_row(ITEMS[key].name, row.text),
            gr.update(visible=row.can_download and MANAGE), gr.update(visible=row.can_delete and MANAGE), gr.update(visible=False),
        ]
    return (rows, space), f"Free disk space: **{space}**" if MANAGE else "", *updates


def ask_delete(key):
    warning = library.row(ITEMS[key]).warning
    return gr.update(visible=False), gr.update(visible=True), gr.update(value=warning, visible=bool(warning))


def change_models(action, key):
    try:
        action(key)
    except LibraryError as error:
        gr.Warning(str(error))
    return list_models()


def use_seed(session):
    """Fix the seed to the open image's."""
    gr.Info("Seed copied to Setup.")
    return False, gr.update(value=session.shown()["settings"]["seed"], visible=True)


def reuse_settings(session):
    """Every control as it was for the open image, in the order of `controls`."""
    settings = session.shown()["settings"]
    model = MODELS[settings["model"]]
    size = (settings["width"], settings["height"])
    aspect = next((name for name, preset in ASPECTS.items() if preset == size), CUSTOM)
    quality = next((name for name, steps in model.steps.items() if steps == settings["steps"]), CUSTOM)
    steps_slider, guidance_slider = model_controls(model.key, settings["steps"], settings["guidance"])
    restored = []
    for number in range(loras.MAX_LORAS):
        if number < len(settings["loras"]):
            lora = settings["loras"][number]
            file = gr.update(choices=[lora["file"]], value=lora["file"], visible=True)
            restored += [lora["source"], file, lora["weight"]]
        else:
            restored += EMPTY_SLOT
    gr.Info("Settings restored. Generate will make this image again.")
    return (
        settings["prompt"], model.key, aspect, *size, 1, quality, steps_slider, settings["styles"],
        False, gr.update(value=settings["seed"], visible=True), guidance_slider, *restored,
        [],  # the restored prompt's trigger words belong to it
    )


def forget(session):
    """On a Space, remove a visitor's images once their session is over."""
    if runtime.ON_SPACE and session:
        for item in session.items():
            Path(item["path"]).unlink(missing_ok=True)
        for batch in session.batches:
            for file in filter(None, (batch.zip, batch.picture)):
                Path(file).unlink(missing_ok=True)


def running(active):
    """The buttons, the timer that fills Stop, and an empty Stop and download bar to start from."""
    return (
        gr.update(visible=not active), gr.update(visible=active), gr.update(active=active), theme.progress_css(0),
        show_downloads(),
    )


def show_downloads(session=None):
    """A thin bar with what is being downloaded or loaded, or nothing."""
    task = downloads.current(session and session.job)
    if task:
        return theme.download_bar(task.describe(), task.fraction)
    return theme.download_bar(startup.problem, failed=True) if startup.problem else ""


def show_progress(session):
    batch = session.running()
    if not batch or not batch.steps:
        return theme.progress_css(0)
    before = sum(batch.steps[: len(batch.items)])  # in the images that are finished
    done = max(runtime.steps_done(batch.id), before)
    slot = None
    number = len(batch.items)
    if number < batch.count and batch is session.batch and not session.item:  # the grid on screen is the one being made
        slot = batch.place(number), (done - before) / batch.steps[number]
    return theme.progress_css(done / sum(batch.steps), slot)


def begin(session):
    session.job = uuid4().hex
    return *running(True), session  # returned so that Gradio starts the session's expiry clock


def finish(session):
    """Runs after every job, including failed ones."""
    session.finish()
    if session.status != "Stopped":
        session.status = ""
    return *running(False), *render(session)


def stop(session):
    if session.job:
        runtime.stop_file(session.job).touch()
    session.status = "Stopped"
    return finish(session)


with gr.Blocks(title="Fluxxen", delete_cache=(3600, 86400)) as demo:
    session = gr.State(Session(), time_to_live=86400, delete_callback=forget)
    batch_style = gr.HTML(theme.batch_css(Session()), elem_id="batch-style", padding=False)
    progress_style = gr.HTML(theme.progress_css(0), elem_id="progress-style", padding=False)
    ticker = gr.Timer(0.5, active=False)
    # Downloads can start before any job, except on ZeroGPU, where only a job's LoRAs are left to download.
    download_ticker = ticker if runtime.ON_ZEROGPU else gr.Timer(1)
    with gr.Row(elem_id="top"):
        gr.Markdown("# Fluxxen", elem_id="title")
        with gr.Row(elem_id="openers"):
            openers = {name: gr.Button(label, size="sm", min_width=0, elem_id=f"open-{name}") for name, label in PANELS.items()}
    with gr.Row(elem_id="page"):
        with gr.Column(scale=1, min_width=0, elem_id="main"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=5, elem_id="prompt-box"):
                    prompt = gr.Textbox(
                        placeholder="Describe your image. A blank line starts another. Shift+Enter to generate.", lines=3, max_lines=8, autofocus=True,
                        show_label=False, label="Prompt", container=False, elem_id="prompt",
                    )
                    with gr.Column(elem_id="prompt-tools"):
                        # The text is for screen readers and the tooltip. The page shows icons.
                        wand_button = gr.Button("Improve prompt", size="sm", elem_id="wand", elem_classes="tool")
                        undo_button = gr.Button("Undo", size="sm", visible=False, elem_id="undo", elem_classes="tool")
                    rewrite = gr.State(("", ""))
                    added_triggers = gr.State([])
                generate_button = gr.Button("Generate", variant="primary", scale=1, min_width=130, elem_id="generate")
                stop_button = gr.Button("Stop", variant="stop", scale=1, min_width=130, visible=False, elem_id="stop")
            images_note = gr.Markdown(visible=False, elem_id="images-note")
            active = gr.CheckboxGroup(
                [], show_label=False, label="In use. Untick to remove.", container=False, visible=False, elem_id="active",
                elem_classes="chips",
            )
            first_label = setup_label(START_MODEL, DEFAULT_ASPECT, DEFAULT_QUALITY, 1)["label"]
            with gr.Accordion(first_label, open=False, elem_id="setup") as setup:
                model = gr.Radio(
                    [(f"{m.name} ({m.licence})", key) for key in OFFERED for m in [MODELS[key]]], value=START_MODEL, label="Model",
                )
                aspect = gr.Radio([*ASPECTS, CUSTOM], value=DEFAULT_ASPECT, label="Aspect Ratio")
                with gr.Row(visible=False) as custom_size:
                    width = gr.Number(1024, label="Width", precision=0, minimum=MIN_SIDE, step=MULTIPLE)
                    height = gr.Number(1024, label="Height", precision=0, minimum=MIN_SIDE, step=MULTIPLE)
                with gr.Row():
                    quality = gr.Radio(step_choices(START_MODEL), value=DEFAULT_QUALITY, label="Steps", scale=3)
                    count = gr.Radio(list(range(1, MAX_IMAGES + 1)), value=1, label="Images", scale=2)
                custom_steps = gr.Slider(
                    1, MODELS[START_MODEL].max_steps, value=MODELS[START_MODEL].steps[DEFAULT_QUALITY], step=1,
                    label="Number of steps", visible=False, elem_id="steps",
                )
                with gr.Row():
                    random_seed = gr.Checkbox(True, label="Random seed", info="Untick to repeat an image or compare settings")
                    seed = gr.Number(0, label="Seed", precision=0, minimum=0, maximum=MAX_SEED, visible=False, elem_id="seed")
                    guidance = gr.Slider(
                        1, 10, value=3.5, step=0.1, label="Guidance", info="How closely to follow the prompt",
                        visible=MODELS[START_MODEL].guidance_range is not None, elem_id="guidance",
                    )
                setup_note = gr.Markdown(
                    describe_setup(START_MODEL, DEFAULT_ASPECT, None, None, DEFAULT_QUALITY, None)[0], elem_id="setup-note"
                )
            with gr.Column(elem_id="stage"):
                # In here, so that it stays in sight when Generate scrolls to the image
                downloads_bar = gr.HTML("", elem_id="downloads", padding=False)
                result = gr.Image(
                    type="filepath", format="png", interactive=False, show_label=False, label="Result", buttons=[],
                    elem_id="result",
                )
                grid = gr.Gallery(
                    label="Batch", show_label=False, format="png", columns=2, object_fit="contain", allow_preview=False,
                    interactive=False, visible=False, buttons=[], elem_id="batch",
                )
                info = gr.Markdown(elem_id="info")
                with gr.Row(elem_id="actions"):
                    back = gr.Button("Back to batch", size="sm", visible=False, elem_id="back")
                    full_size = gr.Button("Full size", size="sm", visible=False, elem_id="full-size")
                    seed_button = gr.Button("Use seed", size="sm", visible=False, elem_id="use-seed")
                    reuse = gr.Button("Reuse settings", size="sm", visible=False, elem_id="reuse")
                    download = gr.DownloadButton("Download", size="sm", visible=False, elem_id="download")
                    download_batch = gr.DownloadButton("Download batch", size="sm", visible=False, elem_id="download-batch")
                    download_sheet = gr.DownloadButton("Download sheet", size="sm", visible=False, elem_id="download-sheet")
            strip = gr.Gallery(
                label="History", show_label=False, format="png", columns=8, fit_columns=False, height="auto", object_fit="cover", allow_preview=False,
                interactive=False, visible=False, buttons=[], elem_id="history",
            )

        with gr.Column(scale=0, min_width=0, elem_id="side"):
            close_button = gr.Button("Close panel", size="sm", elem_id="close-panel", elem_classes="tool")
            with gr.Column(elem_id="styles-panel", elem_classes="side-panel"):
                gr.Markdown("## Styles")
                styles = gr.CheckboxGroup(list(STYLES), show_label=False, label="Styles", container=False, elem_id="styles", elem_classes="chips")
                final_prompt = gr.Textbox(
                    label="Final prompt", interactive=False, visible=False, lines=2, max_lines=10, elem_id="final-prompt"
                )
            with gr.Column(elem_id="loras-panel", elem_classes="side-panel"):
                gr.Markdown("## LoRAs")
                own_loras = [*loras.local_files(), *loras.my_loras()]
                gr.Markdown(
                    f"{'Choose one of yours, or type' if own_loras else 'Type'} a Hugging Face LoRA made for the model you use, as "
                    "`owner/name`. Links work too.",
                    elem_id="loras-note",
                )
                shown_slots = gr.State([0])
                slot_style = gr.HTML(theme.lora_css([0], loras.MAX_LORAS), elem_id="slot-style", padding=False)
                lora_rows = []
                for number in range(1, loras.MAX_LORAS + 1):
                    with gr.Column(elem_id=f"lora-{number}", elem_classes="lora"):
                        source = gr.Dropdown(own_loras, value=None, label=f"LoRA {number}", allow_custom_value=True)
                        # Custom values, because the page can still send the old file just after a slot is emptied.
                        file = gr.Dropdown([], value=None, label="File", visible=False, allow_custom_value=True)
                        weight = gr.Slider(-loras.MAX_WEIGHT, loras.MAX_WEIGHT, value=1.0, step=0.05, label="Weight")
                        hint = gr.Markdown(elem_classes="lora-hint")
                        remove = gr.Button("Remove", size="sm", visible=False, elem_classes="remove")
                    lora_rows.append((source, file, weight, remove, hint))
                with gr.Row(elem_id="lora-buttons"):
                    add_button = gr.Button("Add LoRA", size="sm", min_width=100)
                    trigger_button = gr.Button("Add trigger words", size="sm", min_width=140)
            with gr.Column(elem_id="models-panel", elem_classes="side-panel"):
                gr.Markdown("## Models")
                seen_models = gr.State()
                disk = gr.Markdown(elem_id="disk")
                model_rows = {}
                for key in ITEMS:
                    with gr.Column(visible=False, elem_classes="model") as row:
                        text = gr.HTML(padding=False)
                        get_button = gr.Button("Download", size="sm", visible=False)
                        delete_button = gr.Button("Delete", size="sm", visible=False)
                        with gr.Column(visible=False) as question:
                            warning = gr.Markdown(visible=False, elem_classes="model-warning")
                            with gr.Row():
                                sure_button = gr.Button(f"Delete {ITEMS[key].size / 1e9:.1f} GB", size="sm", min_width=100, elem_classes="sure")
                                keep_button = gr.Button("Keep", size="sm", min_width=80)
                    model_rows[key] = row, text, get_button, delete_button, question, warning, sure_button, keep_button
                gr.Markdown("The model in use can't be deleted. Make an image with another one first." if MANAGE else "", visible=MANAGE, elem_id="models-note")
            with gr.Column(elem_id="xyz-panel", elem_classes="side-panel"):
                gr.Markdown("## XYZ")
                gr.Markdown(
                    "Compares settings in one labelled sheet, with an image for every combination. Everything else comes "
                    f"from the page. The most is {most_in_sheet} images.",
                    elem_id="xyz-note",
                )
                axis_rows = []
                for letter, place in zip(sheets.LETTERS, ("across", "down", "one block for each value")):
                    with gr.Column(elem_id=f"axis-{letter.lower()}", elem_classes="axis"):
                        axis = gr.Dropdown([("Not used", ""), *sheets.AXES], value="", label=f"{letter}, {place}")
                        # Custom values, because the page can still send a LoRA's old files just after it is swapped.
                        typed = gr.Textbox(label=f"{letter} values", lines=2, max_lines=6, visible=False)
                        picks = gr.Dropdown([], value=[], label=f"{letter} values", multiselect=True, visible=False, allow_custom_value=True)
                        axis_hint = gr.Markdown(visible=False, elem_classes="axis-hint")
                    axis_rows.append((axis, typed, picks, axis_hint))
                clear_button = gr.Button("Clear all", size="sm", elem_id="clear-axes")

    view = [result, grid, info, back, full_size, seed_button, reuse, download, download_batch, download_sheet, strip, batch_style]
    controls = [
        prompt, model, aspect, width, height, count, quality, custom_steps, styles, random_seed, seed, guidance,
        *[control for source, file, weight, *_ in lora_rows for control in (source, file, weight)],
    ]
    axis_controls = [control for row in axis_rows for control in row[:3]]
    buttons = [generate_button, stop_button, ticker, progress_style, downloads_bar]
    quick = {"show_progress": "hidden", "api_visibility": "private"}

    # Workers are separate on ZeroGPU; elsewhere everyone shares one GPU.
    on_gpu = {"concurrency_id": "gpu", "concurrency_limit": 4 if runtime.ON_ZEROGPU else 1}

    creating = generate_button.click(begin, session, [*buttons, session], queue=False, **quick).then(
        create_from_page, [session, *axis_controls, *controls], view, **quick, **on_gpu,
    )
    # Gradio 6.34 doesn't run `then` after an error, so each outcome is handled separately.
    creating.success(finish, session, [*buttons, *view], queue=False, **quick)
    creating.failure(finish, session, [*buttons, *view], queue=False, **quick)
    stop_button.click(stop, session, [*buttons, *view], cancels=creating, queue=False, **quick)

    ticker.tick(show_progress, session, progress_style, queue=False, **quick)
    download_ticker.tick(show_downloads, session, downloads_bar, queue=False, **quick)

    sizing = [model, aspect, width, height, quality, custom_steps]
    gr.on(
        [control.change for control in sizing], describe_setup, sizing, [setup_note, custom_size, custom_steps],
        queue=False, **quick,
    )
    summary = [model, aspect, quality, count]
    gr.on([control.change for control in summary], setup_label, summary, setup, queue=False, **quick)
    gr.on(
        [prompt.change, count.change, *[control.change for control in axis_controls]], count_images, [prompt, count, *axis_controls], [generate_button, images_note],
        trigger_mode="always_last", queue=False, **quick,
    )
    # `input` is only the visitor's own choice, so that Reuse settings isn't overwritten by the defaults.
    model.change(lambda key: gr.update(choices=step_choices(key)), model, quality, queue=False, **quick)
    model.input(model_controls, model, [custom_steps, guidance], queue=False, **quick)
    gr.on([prompt.change, styles.change], preview_prompt, [prompt, styles], final_prompt, trigger_mode="always_last", queue=False, **quick)
    wand_button.click(
        improve, [prompt, rewrite, *[row[0] for row in lora_rows]],
        [prompt, wand_button, generate_button, undo_button, rewrite], **quick, **on_gpu,
    )
    undo_button.click(undo_improve, rewrite, [prompt, undo_button, rewrite], queue=False, **quick)
    random_seed.change(lambda on: gr.update(visible=not on), random_seed, seed, queue=False, **quick)
    lora_sources = [row[0] for row in lora_rows]
    slots_view = [shown_slots, slot_style, add_button]
    for number, (source, file, weight, remove, hint) in enumerate(lora_rows):
        # `file` is passed so that Reuse settings keeps the file it restored.
        # The model matters too, because a LoRA only fits the family it was made for.
        gr.on([source.change, model.change], look_up_lora, [source, file, model], [file, hint, remove], queue=False, **quick)
        source.change(
            drop_triggers, [prompt, added_triggers, *lora_sources], [prompt, added_triggers], queue=False, **quick,
        )
        # Only the slot that was removed closes. An empty one opened with Add LoRA stays.
        remove.click(lambda: EMPTY_SLOT, None, [source, file, weight], queue=False, **quick).then(
            partial(close_slot, number), [shown_slots, *lora_sources], slots_view, queue=False, **quick,
        )
    trigger_button.click(
        add_triggers, [prompt, added_triggers, *lora_sources], [prompt, added_triggers], queue=False, **quick,
    )
    gr.on([source.change for source in lora_sources], show_slots, [shown_slots, *lora_sources], slots_view, queue=False, **quick)
    add_button.click(add_slot, [shown_slots, *lora_sources], slots_view, queue=False, **quick)

    for axis, typed, picks, axis_hint in axis_rows:
        axis.input(choose_axis, [axis, *lora_sources], [typed, picks, axis_hint], queue=False, **quick)
        gr.on([source.change for source in lora_sources], refresh_files, [axis, *lora_sources], picks, queue=False, **quick)
    # An image from a sheet is made again on its own, so Reuse settings clears the axes too.
    gr.on([clear_button.click, reuse.click], clear_axes, None, [control for row in axis_rows for control in row], queue=False, **quick)

    in_use = [styles, *[control for source, _, weight, *_ in lora_rows for control in (source, weight)]]
    gr.on([control.change for control in in_use], list_active, in_use, active, trigger_mode="always_last", queue=False, **quick)
    active.input(
        remove_active, [active, *in_use], [styles, *[control for row in lora_rows for control in row[:3]]], queue=False, **quick,
    )

    # The panels open in the browser alone, so it is instant and what is typed in them stays.
    for name, button in openers.items():
        button.click(None, js=f"() => window.fluxxenPanel('{name}')")
    close_button.click(None, js="() => window.fluxxenPanel('')")
    models_ticker = gr.Timer(2, active=False)  # for downloads that finish and models that are swapped
    models_view = [seen_models, disk, *[part for row in model_rows.values() for part in row[:5]]]
    openers["models"].click(list_models, None, models_view, queue=False, **quick)
    openers["models"].click(lambda: gr.update(active=True), None, models_ticker, queue=False, **quick)
    models_ticker.tick(list_models, seen_models, models_view, queue=False, **quick)
    if MANAGE:  # otherwise the page has no way to ask for it
        for key, (_, _, get_button, delete_button, question, warning, sure_button, keep_button) in model_rows.items():
            get_button.click(partial(change_models, library.download, key), None, models_view, queue=False, **quick)
            delete_button.click(partial(ask_delete, key), None, [delete_button, question, warning], queue=False, **quick)
            keep_button.click(
                lambda: (gr.update(visible=True), gr.update(visible=False)), None, [delete_button, question], queue=False, **quick,
            )
            sure_button.click(partial(change_models, library.delete, key), None, models_view, queue=False, **quick)
    seed_button.click(use_seed, session, [random_seed, seed], queue=False, **quick)
    reuse.click(reuse_settings, session, [*controls, added_triggers], queue=False, **quick)
    grid.select(open_from_grid, session, view, queue=False, **quick)
    strip.select(open_from_history, session, view, queue=False, **quick)
    back.click(back_to_batch, session, view, queue=False, **quick)
    full_size.click(None, js="() => window.fluxxenFullSize()")

LAUNCH = {"theme": theme.theme, "css": theme.css, "head": theme.head, "ssr_mode": False, "footer_links": ["gradio", "settings"]}

startup.begin()

if __name__ == "__main__":
    demo.launch(**LAUNCH)
