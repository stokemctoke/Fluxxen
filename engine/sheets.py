"""XYZ sheets: one image for every combination of up to three settings, and the labelled picture of them all."""

import re
from dataclasses import dataclass
from decimal import Decimal
from importlib.util import find_spec
from itertools import product
from math import prod
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .generate import MAX_SEED
from .loras import MAX_LORAS, MAX_WEIGHT
from .models import MODELS
from .presets import QUALITIES
from .styles import STYLES

PROMPTS, WORDS, MODEL, STEPS, GUIDANCE, SEED, STYLE = "Prompts", "Words in the prompt", "Model", "Steps", "Guidance", "Seed", "Style"
NO_STYLE = "No style"
LORA_WEIGHTS = tuple(f"LoRA {number} weight" for number in range(1, MAX_LORAS + 1))
LORA_FILES = tuple(f"LoRA {number} file" for number in range(1, MAX_LORAS + 1))
AXES = (STEPS, GUIDANCE, SEED, MODEL, STYLE, WORDS, PROMPTS, *LORA_WEIGHTS, *LORA_FILES)
LETTERS = "XYZ"

MOST_VALUES = 100  # on one axis, so that "1 to 1000000000" can't fill the memory
RANGE = re.compile(r"(-?[\d.]+)\s+to\s+(-?[\d.]+)(?:\s+by\s+([\d.]+))?", re.I)

# What to type, as (example, explanation).
TYPED = {
    STEPS: ("4, 8, 12 or Speed, Quality", "Numbers, a range such as `10 to 50 by 10`, or the names in Setup."),
    GUIDANCE: ("2, 3.5, 5 or 2 to 6 by 1", "Only FLUX.1 Dev and Krea have guidance."),
    SEED: ("1, 2, 3 or 1 to 4", "Without this axis, every image has the same seed."),
    WORDS: ("cat, dog, fox", "Start with words that are in your prompt. Each of the others takes their place. Use a new line for each if they contain commas."),
    **dict.fromkeys(LORA_WEIGHTS, ("0, 0.5, 1 or 0.4 to 1.2 by 0.2", "Choose the LoRA in the LoRAs panel first. 0 leaves it out.")),
}
# What to pick from a list.
PICKED = {
    MODEL: "Steps follow each model's own setting. Each change of model takes time to load.",
    STYLE: "Used in place of the styles you ticked.",
    **dict.fromkeys(LORA_FILES, "Compares versions of a LoRA. Choose the LoRA in the LoRAs panel first."),
}
PROMPTS_HINT = "Compares the prompts in the box. Leave a blank line between them."


class SheetError(Exception):
    """Something the visitor can fix. The message is shown on the page."""


@dataclass(frozen=True)
class Sheet:
    axes: tuple  # (name, values) for X, Y and Z. An axis that isn't used is (None, (None,))

    @property
    def shape(self):
        """Columns, rows and blocks."""
        return tuple(len(values) for _, values in self.axes)

    @property
    def count(self):
        return prod(self.shape)

    def cells(self):
        """What changes in each image, as {axis: value}. Row by row, as the sheet is read."""
        x, y, z = ([(name, value) for value in values] for name, values in self.axes)
        return [{name: value for name, value in (third, second, first) if name} for third, second, first in product(z, y, x)]

    def captions(self):
        return [" · ".join(label(*pair) for pair in reversed(cell.items())) for cell in self.cells()]

    def describe(self):
        return " · ".join(f"{letter}: {name}" for letter, (name, _) in zip(LETTERS, self.axes) if name)


def read(axes, prompts):
    """The sheet for three axes as they are on the page, each (name, typed text, picked values). None if all are unused."""
    found = []
    for name, text, picked in axes:
        if not name:
            found.append((None, (None,)))
        elif name in [other for other, _ in found]:
            raise SheetError(f"{name} is on two axes. Choose something else for one of them.")
        else:
            found.append((name, read_values(name, text, picked, prompts)))
    sheet = Sheet(tuple(found))
    names = [name for name, _ in found if name]
    if not names:
        return None
    if len(prompts) > 1 and PROMPTS not in names:
        raise SheetError("A sheet uses one prompt. To compare several, choose Prompts as an axis.")
    if WORDS in names:
        words = dict(found)[WORDS][0]
        if not all(words in prompt for prompt in prompts):
            raise SheetError(f"“{words}” isn't in your prompt. Start with words that are, spelled the same way.")
    return sheet


def read_values(name, text, picked, prompts):
    if name == PROMPTS:
        values = prompts
    elif name in PICKED:
        values = picked or ()
    else:
        values = split_values(text)
        if name != WORDS:
            values = [number for value in values for number in read_numbers(name, value)]
    values = tuple(dict.fromkeys(values))  # each once, in the order given
    if not values:
        raise SheetError("Type a prompt first." if name == PROMPTS else f"Choose some values for {name}.")
    return values


def split_values(text):
    """Separated by new lines, or by commas if it is all on one line."""
    text = (text or "").strip()
    return [value.strip() for value in text.split("\n" if "\n" in text else ",") if value.strip()]


def read_numbers(name, text):
    if name == STEPS and text.capitalize() in QUALITIES:
        return [text.capitalize()]
    limits = {STEPS: (1, max(model.max_steps for model in MODELS.values())), SEED: (0, MAX_SEED)}
    if name == GUIDANCE:
        ranges = [model.guidance_range for model in MODELS.values() if model.guidance_range]
        limits[GUIDANCE] = min(low for low, _ in ranges), max(high for _, high in ranges)
    low, high = limits.get(name, (-MAX_WEIGHT, MAX_WEIGHT))
    whole = name in (STEPS, SEED)
    numbers = expand(name, text)
    if any(not low <= number <= high for number in numbers):
        raise SheetError(f"{name} goes from {low:g} to {high:.10g}, so “{text}” doesn't fit.")
    if whole and any(number % 1 for number in numbers):
        raise SheetError(f"{name} needs whole numbers, so “{text}” doesn't fit.")
    return [int(number) if whole else float(number) for number in numbers]


def expand(name, text):
    """One number, or every number of a range. Decimal, so that 0.1 steps don't become 0.30000000000000004."""
    try:
        if not (found := RANGE.fullmatch(text)):
            number = Decimal(text)
            if not number.is_finite():
                raise ArithmeticError
            return [number]
        first, last, step = Decimal(found[1]), Decimal(found[2]), Decimal(found[3] or 1)
        steps = abs(last - first) // step
    except ArithmeticError:
        raise SheetError(f"{name}: can't read “{text}”. Type numbers like 1, 2, 3 or a range like 1 to 9 by 2.") from None
    if steps >= MOST_VALUES:
        raise SheetError(f"{name}: “{text}” is too many values.")
    return [first + (step if last >= first else -step) * number for number in range(int(steps) + 1)]


def label(name, value):
    """A value as the sheet shows it."""
    if name == MODEL:
        return MODELS[value].name
    if name in LORA_FILES:
        return value.split("/")[-1].removesuffix(".safetensors")
    if name in (STYLE, WORDS, PROMPTS):
        return " ".join(value.split())
    return f"{name}: {value:g}" if isinstance(value, float) else f"{name}: {value}"


def fixed_choices(name, models):
    """The picks for an axis that is chosen from a fixed list. `models` are those on the page."""
    return {MODEL: [(MODELS[key].name, key) for key in models], STYLE: [NO_STYLE, *STYLES]}.get(name, [])


# The picture

LONGEST_SIDE = 8192
MOST_PIXELS = 50e6
INK, FAINT, PAPER = "#F4F6F8", "#9CA3AF", "#000111"


def load_font(size):
    """One that comes with Gradio, because Pillow's own has no accented letters. Neither has Chinese or Japanese."""
    try:
        folder = Path(find_spec("gradio").origin).parent / "templates/frontend/static/fonts/IBMPlexSans"
        return ImageFont.truetype(folder / "IBMPlexSans-Regular.woff2", size)
    except (AttributeError, OSError):
        return ImageFont.load_default(size)


def shorten(text, font, width):
    """Cut the middle out of text that is too wide. The ends say most, above all in LoRA file names."""
    if font.getlength(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:  # the most letters that fit
        keep = (low + high + 1) // 2
        if font.getlength(text[: keep - keep // 2] + "…" + text[len(text) - keep // 2 :]) <= width:
            low = keep
        else:
            high = keep - 1
    return text[: low - low // 2] + "…" + text[len(text) - low // 2 :]


def draw(sheet, size, pictures, notes):
    """Every image in its place under its labels. `pictures` is {position: path}, and may have gaps after Stop."""
    columns, rows, blocks = sheet.shape
    (x_name, xs), (y_name, ys), (z_name, zs) = sheet.axes
    # Blocks go whichever way makes the sheet less long and thin.
    wide, tall = columns * size[0], rows * size[1]
    across = blocks if max(wide * blocks, tall) < max(wide, tall * blocks) else 1
    down = blocks // across
    scale = min(1, LONGEST_SIDE / max(wide * across, tall * down), (MOST_PIXELS / (wide * tall * blocks)) ** 0.5)
    width, height = (max(round(side * scale), 1) for side in size)

    font = load_font(max(round(min(width, height) * 0.05), 12))
    line, gap = round(font.size * 2), max(round(font.size * 0.5), 4)
    side = round(min(width * 0.6, max(font.getlength(label(y_name, y)) for y in ys) + 2 * gap)) if y_name else 0
    top = line * (bool(x_name) + bool(z_name))
    block = side + columns * (width + gap), top + rows * (height + gap)
    picture = Image.new("RGB", (block[0] * across + gap, block[1] * down + gap + line * len(notes)), PAPER)
    pen = ImageDraw.Draw(picture)

    def write(text, x, y, room, anchor="mm", fill=INK):
        pen.text((x, y), shorten(text, font, room), fill=fill, font=font, anchor=anchor)

    for number, z in enumerate(zs):
        left = gap + block[0] * (number if across > 1 else 0)
        above = gap + block[1] * (number if across == 1 else 0)
        if z_name:
            write(label(z_name, z), left + side + (block[0] - side - gap) / 2, above + line / 2, block[0] - side - gap, fill="#FFFF00")
        for column, x in enumerate(xs):
            if x_name:
                write(label(x_name, x), left + side + column * (width + gap) + width / 2, above + top - line / 2, width)
        for row, y in enumerate(ys):
            corner = above + top + row * (height + gap)
            if y_name:
                write(label(y_name, y), left + side - gap, corner + height / 2, side - gap, anchor="rm")
            for column in range(columns):
                path = pictures.get((number * rows + row) * columns + column)
                if path:
                    with Image.open(path) as image:
                        small = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                    picture.paste(small, (left + side + column * (width + gap), corner))
    for number, note in enumerate(notes):
        write(note, gap, block[1] * down + gap + line * (number + 0.5), picture.width - 2 * gap, anchor="lm", fill=FAINT)
    return picture
