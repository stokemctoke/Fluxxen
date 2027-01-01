"""Checks that need no GPU. Run from the repo root: python -m pytest tests"""

import os
import re
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

os.environ["FLUXXEN_DRY_RUN"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from PIL import Image

import app
import runtime
from scripts import install_packages, launch
from engine import downloads, library, loras, prompt_helper, sheets
from engine.generate import MAX_SEED, GenerationRequest, estimate_seconds
from engine.metadata import read_png
from engine.models import CONFIG, DEFAULT_MODEL, MODELS, SHARED, ZEROGPU_PLAN, MemoryPlan
from engine.presets import ASPECTS, CUSTOM, DEFAULT_ASPECT, DEFAULT_QUALITY, QUALITIES, fit_size, steps_for
from engine.styles import STYLES, apply_styles
from ui import theme
from ui.session import Session


@pytest.fixture(autouse=True)
def outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "outputs_dir", lambda: tmp_path)
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)
    return tmp_path


REPOS = {
    "me/many": loras.Found("me/many", {f"many_{n:09}.safetensors": 3e8 for n in (500, 3000, 1000)}, "abc", "M4NY", ("black-forest-labs/FLUX.1-dev",)),
    "me/one": loras.Found("me/one", {"One.safetensors": 3e8, "one_000000900.safetensors": 3e8}, "def"),
    "me/other": loras.Found("me/other", {"x.safetensors": 3e8}, "123", "xyz", ("krea/Krea-2-Raw",)),
    "me/klein": loras.Found("me/klein", {"klein.safetensors": 3e8}, "789", "", ("black-forest-labs/FLUX.2-klein-base-4B",)),
    "me/huge": loras.Found("me/huge", {"model.safetensors": 2e10}, "456"),
}


@pytest.fixture(autouse=True)
def hugging_face(monkeypatch):
    def find(source):
        if source not in REPOS:
            raise loras.LoraError(f"Can't find {source}.")
        return REPOS[source]

    monkeypatch.setattr(loras, "find", find)


def request(**changes):
    values = dict(prompt="a cat", model=DEFAULT_MODEL, width=1024, height=1024, steps=4, guidance=0.0, seed=1)
    return GenerationRequest(**values | changes)


UNUSED = ("", "", [])  # an axis as it is on the page: its name, typed values and picked values


def create(prompt, session=None, **changes):
    """Run a job the way the page does, and return the session."""
    session = session or Session()
    app.begin(session)
    values = dict(
        model_key=DEFAULT_MODEL, aspect=DEFAULT_ASPECT, width=None, height=None, count=1, quality=DEFAULT_QUALITY,
        custom_steps=None, styles=[], random_seed=True, seed=None, guidance=None, loras=[],
    )
    axes = [value for axis in [*changes.pop("axes", ()), UNUSED, UNUSED, UNUSED][:3] for value in axis]
    *values, slots = (values | changes).values()
    for _ in app.create(session, prompt, *values, *[value for slot in slots for value in slot], axes=axes):
        pass
    app.finish(session)
    return session


def test_every_model_has_its_config():
    assert DEFAULT_MODEL in MODELS
    for key, model in MODELS.items():
        assert (CONFIG / "transformers" / key / "config.json").is_file()
        assert model.family in SHARED
        assert set(model.steps) == set(QUALITIES)
        assert set(model.files) == set(model.sizes) == {"Q8", "Q6", "Q5"}


def test_gradio_is_pinned_to_one_version():
    root = CONFIG.parent
    readme = re.search(r"^sdk_version: (.+)$", (root / "README.md").read_text(encoding="utf-8"), re.M)[1]
    assert f"\ngradio=={readme}\n" in (root / "requirements.txt").read_text(encoding="utf-8")


def test_image_carries_its_settings():
    session = create("  un café 猫 ")
    item = session.shown()
    settings = read_png(item["path"])
    assert settings["prompt"] == "un café 猫"
    assert settings["model"] == DEFAULT_MODEL
    assert settings == item["settings"]
    assert str(settings["seed"]) in app.describe_view(session.batch, item)


def test_history_is_newest_batch_first_and_in_order_within_it():
    session = create("one", count=2)
    create("two", session, count=3)
    prompts = [item["settings"]["prompt"] for item in session.items()]
    assert prompts == ["two"] * 3 + ["one"] * 2
    seeds = [item["settings"]["seed"] for item in session.items()[:3]]
    assert seeds == [(seeds[0] + i) % (MAX_SEED + 1) for i in range(3)]


def test_empty_prompt_makes_nothing(outputs):
    assert create("   ").items() == []
    assert not list(outputs.iterdir())


def test_each_image_has_its_own_seed():
    assert [one.seed for one in request(seed=MAX_SEED, count=2).each()] == [MAX_SEED, 0]


def test_default_gpu_reservation_is_short():
    assert estimate_seconds(request()) <= 20


def test_visitor_images_are_removed_only_on_a_space(monkeypatch):
    session = create("one")
    path = Path(session.shown()["path"])
    app.forget(session)
    assert path.exists()
    monkeypatch.setattr(runtime, "ON_SPACE", True)
    app.forget(session)
    assert not path.exists()


@pytest.mark.parametrize("driver_sees_gpu, message", [(True, "driver is probably too old"), (False, "can't find one")])
def test_unusable_gpu_is_explained(monkeypatch, driver_sees_gpu, message):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runtime, "ON_ZEROGPU", False)
    monkeypatch.setattr(runtime, "DRY_RUN", False)
    monkeypatch.setattr(runtime, "_driver_sees_gpu", lambda: driver_sees_gpu)
    with pytest.raises(SystemExit, match=message):
        runtime.memory_plan()


def test_busy_port_is_explained():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        port = other.getsockname()[1]
        other.listen()
        with pytest.raises(SystemExit, match="may already be running"):
            launch.check_port("127.0.0.1", port)
    launch.check_port("127.0.0.1", port)


@pytest.mark.parametrize(
    "total_gb, env, expected",
    [
        (33.7, {}, MemoryPlan("Q8", False)),  # 5090
        (25.3, {}, MemoryPlan("Q8", True)),  # 3090
        (16.7, {}, MemoryPlan("Q6", True)),
        (12.5, {}, MemoryPlan("Q5", True)),  # 3060
        (33.7, {"FLUXXEN_LOWVRAM": "1"}, MemoryPlan("Q8", True)),
        (25.3, {"FLUXXEN_LOWVRAM": "0", "FLUXXEN_COPY": "Q6"}, MemoryPlan("Q6", False)),
    ],
)
def test_memory_plan_suits_the_card(monkeypatch, total_gb, env, expected):
    device = SimpleNamespace(total_memory=total_gb * 1e9)
    cuda = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda index: device)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(runtime, "ON_ZEROGPU", False)
    monkeypatch.setattr(runtime, "DRY_RUN", False)
    for name in ("FLUXXEN_LOWVRAM", "FLUXXEN_COPY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert runtime.memory_plan() == expected


def test_zerogpu_uses_its_own_plan(monkeypatch):
    monkeypatch.setattr(runtime, "ON_ZEROGPU", True)
    monkeypatch.setenv("FLUXXEN_COPY", "Q5")
    assert runtime.memory_plan() == ZEROGPU_PLAN


def test_shapes_suit_every_model():
    for model in MODELS.values():
        for size in ASPECTS.values():
            assert fit_size(*size, model.max_megapixels) == size


@pytest.mark.parametrize("size", [(1, 1), (1000, 1000), (5000, 5000), (100000, 300), (300, 100000), (1456, 1441)])
def test_custom_sizes_are_made_to_fit(size):
    width, height = fit_size(*size, 2.0)
    assert width % 16 == height % 16 == 0
    assert min(width, height) >= 256
    assert width * height <= 2 * 1024**2


def test_setup_choices_reach_the_image():
    session = create("a cat", model_key="flux1-dev", aspect=CUSTOM, width=700, height=1000, quality="Quality", count=3)
    assert len(session.items()) == 3
    path = session.items()[0]["path"]
    settings = read_png(path)
    assert (settings["model"], settings["steps"], settings["guidance"]) == ("flux1-dev", 50, 3.5)
    with Image.open(path) as image:
        assert image.size == (settings["width"], settings["height"]) == fit_size(700, 1000, 2.0)


@pytest.mark.parametrize("model, asked, used", [("flux1-dev", 35, 35), ("flux1-dev", 500, 60), ("flux1-schnell", 35, 12), ("flux1-schnell", None, 1)])
def test_custom_steps_stay_within_the_model(model, asked, used):
    assert steps_for(MODELS[model], CUSTOM, asked) == used


def test_stop_keeps_finished_images_and_drops_empty_slots(monkeypatch):
    images = iter([app.generate_placeholder(request()), app.generate_placeholder(request()), None])
    monkeypatch.setattr(app, "make_image", lambda *args: next(images))
    session = create("a cat", count=4)
    assert (len(session.items()), session.batch.slots) == (2, 2)


def test_stop_before_the_first_image_returns_to_the_previous_batch(monkeypatch):
    session = create("one", count=2)
    monkeypatch.setattr(app, "make_image", lambda *args: None)
    create("two", session, count=4)
    assert len(session.batches) == 1
    assert session.batch is session.batches[0]


def test_stop_button_leaves_a_message_for_the_gpu():
    session = Session()
    app.begin(session)
    assert not runtime.stop_file(session.job).exists()
    app.stop(session)
    assert runtime.stop_file(session.job).exists()


def test_stop_fills_as_steps_finish(monkeypatch):
    session, filled = Session(), []

    def make_image(request, stop_file, steps_file):
        for _ in range(request.steps):
            app.note_step(steps_file)
            filled.append(float(re.search(r"--made: ([\d.]+)%", app.show_progress(session))[1]))
        return app.generate_placeholder(request)

    monkeypatch.setattr(app, "make_image", make_image)
    create("a cat", session, count=2)
    assert filled == [12.5, 25, 37.5, 50, 62.5, 75, 87.5, 100]
    assert "--made: 0.0%" in app.show_progress(session)  # empty again once the job is over


def test_opening_an_older_image_survives_a_running_batch():
    session = create("one", count=2)
    app.begin(session)
    job = app.create(session, "two", DEFAULT_MODEL, DEFAULT_ASPECT, None, None, 3, DEFAULT_QUALITY, None, [], True, None, None)
    next(job), next(job)
    old = session.items()[-1]
    session.open(old)
    list(job)
    app.finish(session)
    assert session.shown() is old
    session.close()
    assert [item["settings"]["prompt"] for item in session.batch.items] == ["one", "one"]
    assert len(session.items()) == 5


def test_neighbouring_batches_have_different_colours():
    session = Session()
    for number in range(len(theme.BATCH_COLOURS) + 1):
        create(str(number), session)
    colours = re.findall(r"nth-child\(\d+\) .thumbnail-item { border-color: (#\w+)", theme.batch_css(session))
    assert len(colours) == len(session.batches)
    assert all(a != b for a, b in zip(colours, colours[1:]))


def test_every_style_keeps_the_prompt():
    for name, template in STYLES.items():
        assert template.count("{prompt}") == 1, name


def test_styles_stack_in_file_order_and_are_saved():
    session = create("a {cat}", styles=["Cyberpunk", "Cinematic"])
    settings = session.shown()["settings"]
    assert settings["prompt"] == "a {cat}"
    assert settings["styles"] == ["Cinematic", "Cyberpunk"]
    assert settings["final_prompt"] == apply_styles("a {cat}", ["Cinematic", "Cyberpunk"])
    assert settings["final_prompt"].startswith("a {cat}, cinematic")
    assert "cyberpunk style" in settings["final_prompt"]


def test_the_model_gets_the_final_prompt():
    assert request(styles=("Anime",)).final_prompt == apply_styles("a cat", ["Anime"])


def test_fixed_seed_is_used():
    session = create("a cat", random_seed=False, seed=42, count=2)
    assert [item["settings"]["seed"] for item in session.items()] == [42, 43]


@pytest.mark.parametrize("model, asked, used", [("flux1-dev", 5, 5), ("flux1-dev", 99, 10), ("flux1-dev", None, 3.5), ("flux1-krea-dev", None, 4.5), ("flux1-schnell", 5, 0), ("flux2-klein-4b", 5, 1)])
def test_guidance_suits_the_model(model, asked, used):
    session = create("a cat", model_key=model, guidance=asked)
    assert session.shown()["settings"]["guidance"] == used


@pytest.mark.parametrize(
    "choices",
    [
        dict(model_key="flux1-dev", aspect="Portrait 2:3", quality="Quality", styles=["Anime"], guidance=6.0, count=3),
        dict(model_key="flux1-krea-dev"),
        dict(model_key="flux1-dev", aspect=CUSTOM, width=640, height=960, quality=CUSTOM, custom_steps=33),
        dict(model_key="flux1-schnell"),
        dict(model_key="flux2-klein-4b", quality="Speed"),
        dict(model_key="flux3-klein", quality="Quality"),
        dict(model_key="flux1-dev", loras=[("me/many", "many_000000500.safetensors", 0.8), ("me/one", None, -1.5)]),
    ],
)
def test_reuse_settings_makes_the_same_image(choices):
    session = create("a cat", **choices)
    original = session.items()[-1]
    session.open(original)
    values = [v.get("value") if isinstance(v, dict) else v for v in app.reuse_settings(session)][:-1]
    app.begin(session)
    list(app.create(session, *values))
    app.finish(session)
    assert session.shown()["settings"] == original["settings"]


@pytest.mark.parametrize(
    "typed, expected",
    [
        ("me/lora", ("me/lora", "")),
        (" https://huggingface.co/me/lora/ ", ("me/lora", "")),
        ("https://huggingface.co/me/lora/blob/main/sub/a.safetensors?download=true", ("me/lora", "sub/a.safetensors")),
        ("me/lora/a.safetensors", ("me/lora", "a.safetensors")),
        ("mine.safetensors", ("mine.safetensors", "mine.safetensors")),
    ],
)
def test_lora_can_be_typed_in_several_ways(typed, expected):
    assert loras.parse_source(typed) == expected


@pytest.mark.parametrize("typed", ["", "lora", "../secrets", "https://example.com/a/b", "../../a.safetensors", "a b/c"])
def test_other_lora_text_is_refused(typed):
    with pytest.raises(loras.LoraError):
        loras.choose(typed, None, 1, download=False)


def test_the_finished_file_is_chosen():
    assert REPOS["me/one"].best_file == "One.safetensors"
    assert REPOS["me/many"].best_file == "many_000003000.safetensors"


def test_loras_are_saved_and_empty_slots_skipped():
    session = create("a cat", loras=[(None, None, 1.0), ("me/many", None, 5), ("me/one", None, 0)])
    assert session.shown()["settings"]["loras"] == [
        {"source": "me/many", "file": "many_000003000.safetensors", "revision": "abc", "weight": loras.MAX_WEIGHT}
    ]


@pytest.mark.parametrize("slots", [[("me/gone", None, 1)], [("me/huge", None, 1)], [("me/one", "no.safetensors", 1)], [("me/one", None, 1)] * 2])
def test_lora_problems_are_explained(slots):
    with pytest.raises(app.gr.Error):
        create("a cat", loras=slots)


def test_lora_details_are_shown():
    files, hint, remove = app.look_up_lora("me/many")
    assert remove["visible"] and not app.look_up_lora(None)[2]["visible"]
    assert files["value"] == "many_000003000.safetensors" and files["visible"]
    assert "M4NY" in hint
    assert app.look_up_lora("me/many", "many_000000500.safetensors")[0]["value"] == "many_000000500.safetensors"
    assert "Krea-2" in app.look_up_lora("me/other")[1]
    assert app.look_up_lora("me/gone")[1].startswith("⚠")


def test_trigger_words_are_added_once():
    prompt, added = app.add_triggers("a cat", [], "me/many", None, "me/one")
    assert (prompt, added) == ("M4NY, a cat", ["M4NY"])
    assert app.add_triggers(prompt, added, "me/many") == (prompt, added)


@pytest.mark.parametrize(
    "prompt, left",
    [("M4NY, a cat", "a cat"), ("M4NY", ""), ("OTHER, M4NY, a cat", "OTHER, a cat"), ("a cat, M4NY", "a cat")],
)
def test_added_trigger_words_leave_with_their_lora(prompt, left):
    assert app.drop_triggers(prompt, ["M4NY"], None, "me/one") == (left, [])


def test_other_trigger_words_stay():
    skip = app.gr.skip()
    assert app.drop_triggers("M4NY, a cat", [], None) == (skip, skip)  # typed, not added by the button
    assert app.drop_triggers("M4NY, a cat", ["M4NY"], "me/many", None) == (skip, skip)  # still in use
    assert app.drop_triggers("a M4NY cat", ["M4NY"], None) == (skip, [])  # part of a sentence by now


def test_steps_left_over_from_another_model_are_not_an_error():
    slider = app.gr.Slider(1, 12)
    assert (slider.preprocess(28), slider.preprocess(5)) == (12, 5)


def test_steps_show_their_number():
    assert app.step_choices("flux1-dev") == [("Speed (20)", "Speed"), ("Balanced (28)", "Balanced"), ("Quality (50)", "Quality"), CUSTOM]


def test_a_batch_downloads_as_one_file():
    session = create("a cat", count=3)
    with zipfile.ZipFile(session.batch.zip) as file:
        assert file.testzip() is None
        assert file.namelist() == [Path(item["path"]).name for item in session.items()]
    assert create("a cat").batch.zip is None
    session.batch.running = True
    assert app.batch_zip(session.batch) is None


def wave(prompt, rewrite=("", "")):
    """Click the wand, and return the new prompt and what Undo remembers."""
    *_, last = app.improve(prompt, rewrite)
    return last[0].get("value"), last[-1]


def test_wand_rewrites_the_visitors_own_words():
    first, rewrite = wave("a cat")
    assert first.startswith("a cat, ") and rewrite == ("a cat", first)
    assert app.undo_improve(rewrite)[0] == "a cat"
    again, rewrite = wave(first, rewrite)
    assert again.startswith("a cat, ") and again.count("as the prompt helper") == 1  # not a rewrite of a rewrite
    assert wave(again + " at sea", rewrite)[1][0] == again + " at sea"  # an edit is the new starting point


def test_wand_failure_leaves_the_prompt_alone(monkeypatch):
    monkeypatch.setattr(app, "enhance_prompt", lambda *args: "")
    first, *_, last = app.improve("a cat", ("", ""))
    assert not first[0]["interactive"] and not first[2]["interactive"]
    assert last[0]["interactive"] and last[2]["interactive"] and "value" not in last[0]


def test_the_slot_being_made_fills_only_while_it_is_on_screen():
    session = create("one")
    app.begin(session)
    job = app.create(session, "two", DEFAULT_MODEL, DEFAULT_ASPECT, None, None, 2, DEFAULT_QUALITY, None, [], True, None, None)
    next(job), next(job)  # the first of two is done
    runtime.steps_file(session.job).write_bytes(b"." * 6)
    assert "nth-child(2) img { --slot: 50.0%" in app.show_progress(session) and "--made: 75.0%" in app.show_progress(session)
    session.open(session.items()[-1])
    assert "--slot" not in app.show_progress(session) and "--made: 75.0%" in app.show_progress(session)


@pytest.mark.parametrize(
    "raw, clean",
    [
        ('**Prompt:** "A cat on a wall."', "A cat on a wall."),
        ("A cat.\n\nIt sits on a", "A cat."),
        ('A sign says "OPEN"', 'A sign says "OPEN"'),
        ('"OPEN" glows beside "LATE"', '"OPEN" glows beside "LATE"'),
        ("a cat", "a cat"),
    ],
)
def test_helper_replies_are_tidied(raw, clean):
    assert prompt_helper.tidy(raw) == clean


def test_unwanted_sentences_are_removed():
    drop = prompt_helper.drop_unwanted
    text = 'A singer on stage. Text "ELECTRO VOTER" appears across her chest. The light is blue.'
    assert drop(text, "a singer") == "A singer on stage. The light is blue."
    assert drop(text, 'a singer, "electro voter" on her shirt') == text
    assert drop("A singer. No text appears anywhere. There are no other people. Northern light.", "a singer") == "A singer. Northern light."
    assert drop('A sign reads "OPEN LATE." It glows.', 'a sign saying "open late"') == 'A sign reads "OPEN LATE." It glows.'


def test_lost_trigger_words_are_put_back():
    keep = prompt_helper.keep_words
    assert keep("A knight.", "M4NY, a knight", ["M4NY", "xyz"]) == "M4NY, A knight."
    assert keep("A m4ny knight.", "M4NY, a knight", ["M4NY"]) == "A m4ny knight."


def test_loras_reserve_more_gpu_time():
    lora = loras.Lora("me/one", "One.safetensors", "", 1.0, "")
    assert estimate_seconds(request(loras=(lora,))) > estimate_seconds(request())


def test_the_page_recovers_after_an_error():
    after = [d for d in app.demo.fns.values() if getattr(d.fn, "__name__", "") == "finish"]
    assert {(d.trigger_only_on_success, d.trigger_only_on_failure) for d in after} == {(True, False), (False, True)}


@pytest.mark.parametrize("driver, windows, expected", [(595, True, "cu130"), (580, False, "cu130"), (570, False, "cu129")])
def test_installer_picks_a_pytorch_the_driver_can_run(driver, windows, expected):
    assert install_packages.choose_backend(driver, windows) == expected


@pytest.mark.parametrize("driver, windows", [(576, True), (565, False)])
def test_installer_explains_an_old_driver(driver, windows):
    with pytest.raises(SystemExit, match="too old"):
        install_packages.choose_backend(driver, windows)


@pytest.mark.parametrize("output, expected", [("591.44, 16311\n", (591, 15.9)), ("570.86.10, 24576\n591.44, 8192\n", (570, 24.0)), ("No devices were found\n", None)])
def test_installer_reads_the_card(monkeypatch, output, expected):
    monkeypatch.setattr(install_packages.shutil, "which", lambda name: name)
    monkeypatch.setattr(install_packages.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=output))
    found = install_packages.find_gpu()
    assert found == expected or (found[0], round(found[1], 1)) == expected


def test_installer_leaves_the_cuda_packages_to_uv():
    names = [line.split("==")[0] for line in install_packages.packages()]
    assert "torch" in names and "diffusers" in names
    assert not any(name.startswith(("nvidia-", "cuda-", "triton")) for name in names)


def test_token_file_is_used_unless_the_variable_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "TOKEN_FILE", tmp_path / "hf_token.txt")
    monkeypatch.setenv("HF_TOKEN", "")
    launch.read_token()
    assert not os.environ["HF_TOKEN"]
    launch.TOKEN_FILE.write_text("\ufeffhf_file\r\n", encoding="utf-8")  # as Notepad may save it
    launch.read_token()
    assert os.environ["HF_TOKEN"] == "hf_file"
    monkeypatch.setenv("HF_TOKEN", "hf_variable")
    launch.read_token()
    assert os.environ["HF_TOKEN"] == "hf_variable"


def test_download_progress_counts_all_its_files():
    download = downloads.Download("things", 3e9)
    assert download.describe() == "Downloading things · 0.0 of 3.0 GB"
    download.start_file(1e9)
    download.bars = {"arriving": 6e8, "written": 2e8}  # the same bytes, counted twice
    assert download.fraction == pytest.approx(0.2)
    download.finish_file()
    download.start_file(2e9)
    assert download.fraction == pytest.approx(1 / 3)


def test_a_download_of_unknown_size_learns_it():
    download = downloads.Download("a model", 0)
    download.start_file(0)
    assert download.fraction is None
    bar = download.bar_class()(total=100, disable=True)
    bar.update(25)
    assert download.fraction == 0.25


@pytest.mark.parametrize("seconds, text", [(20, "less than a minute left"), (130, "about 2 min left"), (7300, "about 2 hours left")])
def test_time_left(seconds, text):
    assert downloads.time_left(seconds) == text


def test_a_visitors_lora_download_is_theirs_alone():
    session = Session()
    session.job = "mine"
    with downloads.show(downloads.Download("LoRA me/<b>", 1e6, owner="mine")):
        assert "me/&lt;b&gt;" in app.show_downloads(session)
        assert app.show_downloads(Session()) == ""
    assert app.show_downloads(session) == ""


@pytest.fixture
def slow_start(monkeypatch):
    """The app before its models are loaded. The first try fails, the next one works."""
    tries = []

    def load(key):
        tries.append(key)
        if len(tries) == 1:
            raise ConnectionError("no internet.")

    monkeypatch.setattr(app, "manager", SimpleNamespace(load=load, is_loaded=lambda key: True))
    monkeypatch.setattr(app, "startup", app.Startup())
    return tries


def test_a_failed_start_is_explained_and_tried_again(slow_start):
    session = Session()
    with pytest.raises(app.gr.Error, match="no internet. Press Generate"):
        create("a cat", session)
    app.finish(session)
    assert "no internet" in app.show_downloads()
    assert len(create("a cat", session).items()) == 1
    assert app.show_downloads() == "" and len(slow_start) == 2


def test_stop_works_while_the_models_load(slow_start, monkeypatch):
    monkeypatch.setattr(app.startup, "begin", lambda: None)  # never gets ready
    session = Session()
    app.begin(session)
    runtime.stop_file(session.job).touch()
    assert not app.startup.wait(runtime.stop_file(session.job))


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux keeps freed memory this way")
def test_freed_model_memory_goes_back_to_the_system():
    # In a process of its own, because the setting lasts. A freed layer must not make Linux keep the next, smaller one.
    code = """
import ctypes, sys
from scripts import launch
if sys.argv[1] == "fixed":
    launch.save_memory()
libc = ctypes.CDLL(None)
libc.malloc.restype, libc.free.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
class Info(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]
libc.mallinfo2.restype = Info
libc.free(libc.malloc(ctypes.c_size_t(13_400_000)))
before = libc.mallinfo2().hblks
libc.malloc(ctypes.c_size_t(10_000_000))
print(libc.mallinfo2().hblks - before)  # 1 if it can be given straight back
"""
    given_back = {
        way: subprocess.run([sys.executable, "-c", code, way], cwd=runtime.ROOT, capture_output=True, text=True, check=True).stdout.strip()
        for way in ("usual", "fixed")
    }
    assert given_back == {"usual": "0", "fixed": "1"}


def test_download_limits_can_be_overridden(monkeypatch):
    name = "HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_"
    for part in ("SIZE", "PERFILE_SIZE", "LIMIT"):
        monkeypatch.setenv(name + part, "")
        monkeypatch.delenv(name + part)
    monkeypatch.setenv(name + "LIMIT", "3gb")
    launch.save_memory()
    assert os.environ[name + "SIZE"] == "512mb" and os.environ[name + "LIMIT"] == "3gb"


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    """An empty models folder, and what gets downloaded into it."""
    import huggingface_hub
    from huggingface_hub._local_folder import write_download_metadata

    fetched = []

    def download(repo, name, revision, token, local_dir, tqdm_class):
        fetched.append(name)
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("downloaded")
        write_download_metadata(Path(local_dir), name, revision, "etag")

    monkeypatch.setattr(downloads, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *args, **kwargs: None)
    return SimpleNamespace(path=tmp_path / "models", fetched=fetched)


A_MODEL = downloads.File("me/model", "model-Q8.gguf", "a" * 40, downloads.CHECKPOINTS, 10)


def test_a_model_is_downloaded_once_under_its_own_name(models_dir):
    downloads.fetch("a model", [A_MODEL])
    downloads.fetch("a model", [A_MODEL])
    assert models_dir.fetched == ["model-Q8.gguf"]
    assert (models_dir.path / "Stable-diffusion" / "model-Q8.gguf").read_text() == "downloaded"


def test_a_newer_version_is_downloaded(models_dir):
    downloads.fetch("a model", [A_MODEL])
    downloads.fetch("a model", [A_MODEL._replace(revision="b" * 40)])
    assert len(models_dir.fetched) == 2


def test_a_file_you_copied_in_is_never_replaced(models_dir):
    A_MODEL.path.parent.mkdir(parents=True)
    A_MODEL.path.write_text("mine")
    downloads.fetch("a model", [A_MODEL])
    assert A_MODEL.path.read_text() == "mine" and not models_dir.fetched


@pytest.mark.parametrize("same_disk", [True, False])
def test_a_model_from_an_older_version_is_reused(models_dir, tmp_path, monkeypatch, same_disk):
    import huggingface_hub

    old = tmp_path / "cache" / "etag"
    old.parent.mkdir()
    old.write_text("from before")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *args, **kwargs: str(old))
    if not same_disk:
        def fail(*args):
            raise OSError("another disk")
        monkeypatch.setattr(downloads.os, "link", fail)
    downloads.fetch("a model", [A_MODEL])
    assert A_MODEL.path.read_text() == "from before" and old.exists() and not models_dir.fetched
    assert A_MODEL.path.samefile(old) == same_disk
    assert [path.name for path in A_MODEL.path.parent.glob("*") if path.is_file()] == ["model-Q8.gguf"]


def test_without_internet_only_a_complete_folder_will_do(models_dir, monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise ConnectionError

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", offline)
    ask = lambda: downloads.files_in("me/parts", "a" * 40, "Shared/x", lambda file: True, last="index.json")
    with pytest.raises(ConnectionError):
        ask()
    (models_dir.path / "Shared" / "x").mkdir(parents=True)
    (models_dir.path / "Shared" / "x" / "index.json").touch()
    assert ask() == []


def test_own_loras_are_found_in_both_folders(tmp_path, monkeypatch):
    new, old = tmp_path / "new", tmp_path / "old"
    for folder, names in ((new, "ac"), (old, "ab"), (new / "someone" / "theirs", "d")):
        folder.mkdir(parents=True)
        for name in names:
            (folder / f"{name}.safetensors").touch()
    monkeypatch.setattr(loras, "FOLDERS", (new, old))
    assert loras.local_files() == {
        "a.safetensors": new / "a.safetensors", "b.safetensors": old / "b.safetensors", "c.safetensors": new / "c.safetensors",
    }


def test_a_blank_line_starts_a_new_prompt():
    session = create(" a cat\nasleep \n \n\na dog\n\n", count=2, random_seed=False, seed=7)
    settings = [item["settings"] for item in session.items()]
    assert [(s["prompt"], s["seed"]) for s in settings] == [("a cat\nasleep", 7), ("a cat\nasleep", 8), ("a dog", 7), ("a dog", 8)]
    assert len(session.batches) == 1 and session.batch.slots == 4


def test_generate_says_how_many_images():
    assert app.count_images("a cat", 1) == ("Generate", app.gr.update(value="", visible=False))
    label, note = app.count_images("a cat\n\na dog", 2)
    assert label == "Generate 4" and note["value"].startswith("2 prompts × 2 images")


def test_too_many_images_are_refused(monkeypatch):
    monkeypatch.setattr(app, "most_images", 4)
    assert app.count_images("a\n\nb", 3)[1]["value"].startswith("⚠ That is 6 images")
    assert create("a\n\nb", count=3).items() == []
    assert len(create("a\n\nb", count=2).items()) == 4


@pytest.mark.parametrize("count, columns", [(1, 1), (2, 2), (4, 2), (5, 3), (9, 3), (10, 4), (16, 4)])
def test_the_grid_suits_the_batch(count, columns):
    assert Session().start((64, 64), "", [4] * count).columns == columns


def test_every_prompt_gets_the_wand_and_trigger_words(monkeypatch):
    first, _ = wave("a cat\n\na dog")
    assert [text.split(",")[0] for text in first.split("\n\n")] == ["a cat", "a dog"]
    both, added = app.add_triggers("a cat\n\nM4NY, a dog", [], "me/many")
    assert (both, added) == ("M4NY, a cat\n\nM4NY, a dog", ["M4NY"])
    assert app.drop_triggers(both, added, None) == ("a cat\n\na dog", [])
    monkeypatch.setattr(app, "enhance_one", lambda prompt, sources: "" if prompt == "a cat" else "richer")
    assert app.enhance_prompt("a cat\n\na dog", []) == "a cat\n\nricher"


def test_active_styles_and_loras_are_listed_and_removed():
    slots = ["me/many", 0.8, None, 1.0, "me/one", 0]
    active = app.list_active(["Anime", "Cinematic"], *slots)
    assert active["choices"] == [("Cinematic", "style:Cinematic"), ("Anime", "style:Anime"), ("many 0.80", "lora:0")]
    assert not app.list_active([], None, 1.0)["visible"]
    skip = app.gr.skip()
    assert app.remove_active(["style:Anime", "lora:0"], ["Anime", "Cinematic"], *slots) == (["Anime"], *[skip] * 9)
    assert app.remove_active(["style:Anime"], ["Anime"], *slots) == (["Anime"], *app.EMPTY_SLOT, *[skip] * 6)


def test_lora_slots_open_when_needed():
    assert app.show_slots([0], None, None, "me/one")[0] == [0, 2]
    shown, css, add = app.add_slot([0, 2], None, None, "me/one")
    assert (shown, css, add["visible"]) == ([0, 1, 2], "", False)
    assert app.close_slot(0, [0, 1], None, None, None)[0] == [1]
    assert app.close_slot(0, [0], None, None, None)[0] == [0]


@pytest.fixture
def shelf(models_dir, monkeypatch):
    """A library for a card that uses Q8, with Schnell loaded, and room for one more model."""
    from threading import RLock

    monkeypatch.setattr(library, "free_space", lambda: 14e9)
    monkeypatch.setattr(downloads, "files_in", lambda repo, revision, folder, wanted, last: [downloads.File(repo, last, revision, folder, 1)])
    text_encoders = models_dir.path / "Shared" / "flux1" / "model_index.json"
    text_encoders.parent.mkdir(parents=True)
    text_encoders.touch()
    manager = SimpleNamespace(lock=RLock(), is_loaded=lambda key: key == DEFAULT_MODEL)
    return library.Library("Q8", manager, prompt_helper.PromptHelper())


def finish_downloads(shelf):
    for thread in shelf.running.values():
        thread.join(10)


def test_a_model_can_be_downloaded_and_deleted(shelf, models_dir):
    assert shelf.rows()["flux1-dev-Q8"].can_download and not shelf.rows()["flux1-dev-Q6"].visible
    shelf.download("flux1-dev-Q8")
    finish_downloads(shelf)
    row = shelf.rows()["flux1-dev-Q8"]
    assert row.can_delete and not row.can_download and not row.warning
    shelf.delete("flux1-dev-Q8")
    assert shelf.rows()["flux1-dev-Q8"].can_download
    left = [path.name for path in models_dir.path.rglob("*") if path.is_file()]
    assert not [name for name in left if name.startswith("flux1-dev")]
    shelf.delete("flux1-dev-Q8")  # again, from another page


def test_what_is_needed_cannot_be_deleted(shelf):
    shelf.download("flux1-schnell-Q8")
    finish_downloads(shelf)
    shared = shelf._last_file(library.ITEMS["shared-flux1"])
    for key in ("flux1-schnell-Q8", "shared-flux1"):
        assert not shelf.rows()[key].can_delete
        with pytest.raises(library.LibraryError):
            shelf.delete(key)
    assert shared.path.exists() and library.ITEMS["flux1-schnell-Q8"].file.path.exists()


def test_another_family_brings_its_own_text_encoders(shelf, models_dir, monkeypatch):
    klein, shared = "flux2-klein-4b-Q8", "shared-flux2-klein-4b"
    monkeypatch.setattr(library, "free_space", lambda: 13e9)
    with pytest.raises(library.LibraryError, match="needs 14 GB free"):  # 4.3 for the model, 8.2 for the rest
        shelf.download(klein)
    monkeypatch.setattr(library, "free_space", lambda: 14e9)
    shelf.download(klein)
    finish_downloads(shelf)
    assert models_dir.fetched == ["model_index.json", "flux-2-klein-4b-Q8_0.gguf"]
    assert not shelf.rows()[shared].can_delete and "FLUX.2 Klein 4B" in shelf.rows()[shared].text
    shelf.delete(klein)
    assert shelf.rows()[shared].can_delete  # nothing uses them now
    shelf.delete(shared)
    assert not shelf.rows()["shared-flux1"].can_delete


def test_text_encoders_from_two_places_are_deleted_together(shelf, models_dir, monkeypatch):
    monkeypatch.setattr(library, "free_space", lambda: 99e9)
    shelf.download("flux3-klein-Q8")
    finish_downloads(shelf)
    folder = models_dir.path / "Shared" / "flux3-klein"
    assert (folder / "text_encoder" / "config.json").is_file() and (folder / "vae" / "config.json").is_file()
    shelf.delete("flux3-klein-Q8")
    shelf.delete("shared-flux3-klein")
    assert not [path for path in folder.rglob("*") if path.is_file() and ".cache" not in path.parts]


def test_only_the_wanted_files_are_downloaded(monkeypatch):
    asked = []
    monkeypatch.setattr(downloads, "files_in", lambda repo, revision, folder, wanted, last: asked.append((folder, wanted, last)) or [])
    library.shared_files("flux3-klein")
    (text, wants_text, _), (rest, wants_rest, last) = asked
    assert (text, rest, last) == ("Shared/flux3-klein/text_encoder", "Shared/flux3-klein", "vae/config.json")
    assert wants_text("model-00001-of-00002.safetensors") and wants_text("tokenizer.json") and not wants_text("README.md")
    assert wants_rest("vae/config.json") and not wants_rest("transformer/config.json")


def test_flux3_makes_the_same_image_as_diffusers(tmp_path):
    """Our pipeline against the modular one it replaces, with tiny random models."""
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    import gguf
    import torch
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux3Transformer2DModel, GGUFQuantizationConfig
    from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import Flux3DistilledAutoBlocks
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from engine.models import pipeline_class

    torch.manual_seed(0)
    words = {word: number for number, word in enumerate(["<pad>", "<end>", "<unk>", "a", "cat", "user", "assistant"])}
    text = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    text.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=text, pad_token="<pad>", eos_token="<end>", unk_token="<unk>")
    tokenizer.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant"
    size = dict(hidden_size=16, intermediate_size=16, num_heads=2, num_attention_heads=2)
    encoder = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
        text_config=dict(
            vocab_size=7, num_hidden_layers=36, num_key_value_heads=2, head_dim=8, **size,
            rope_scaling={"rope_type": "default", "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(depth=1, out_hidden_size=16, deepstack_visual_indexes=[0], num_position_embeddings=16, **size),
    )).eval()
    vae = AutoencoderKLFlux2(block_out_channels=(8, 8, 8, 8), norm_num_groups=4, layers_per_block=1, latent_channels=32).eval()
    transformer = Flux3Transformer2DModel(
        num_layers=1, num_single_layers=1, attention_head_dim=32, num_attention_heads=2, joint_attention_dim=128,
        axes_dims_rope=(8, 8, 8, 8), flow_map=True,
    ).to(torch.bfloat16)

    folder = tmp_path / "flux3"
    encoder.save_pretrained(folder / "text_encoder")
    tokenizer.save_pretrained(folder / "text_encoder")
    vae.save_pretrained(folder / "vae")
    ours = pipeline_class("flux3-klein").from_pretrained(folder, transformer=transformer, dtype=torch.bfloat16)
    ours.scheduler = FlowMatchEulerDiscreteScheduler(**MODELS["flux3-klein"].scheduler)
    steps = []
    embeds, _ = ours.encode_prompt("a cat", max_sequence_length=4096)
    draw = lambda: ours(
        prompt_embeds=embeds, width=256, height=320, num_inference_steps=4, guidance_scale=1.0, max_sequence_length=4096,
        generator=torch.Generator("cpu").manual_seed(7), callback_on_step_end=lambda pipe, step, time, values: steps.append(step),
    ).images[0]
    image = draw()

    class Processor:  # stands in for the one that also reads images, which needs torchvision
        def __init__(self):
            self.tokenizer, self.apply_chat_template = tokenizer, tokenizer.apply_chat_template

    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop("prompt_upsampler")
    theirs = blocks.init_pipeline()
    theirs.update_components(
        text_encoder=ours.text_encoder, tokenizer=Processor(), vae=ours.vae, transformer=transformer,
    )
    expected = theirs(
        prompt="a cat", width=256, height=320, num_inference_steps=4, generator=torch.Generator("cpu").manual_seed(7), output="images",
    )[0]
    assert steps == [0, 1, 2, 3] and image.size == (256, 320)
    assert image.tobytes() == expected.tobytes()
    assert theirs.scheduler.config.shift == ours.scheduler.config.shift

    # The app loads compressed GGUF files, whose weights are bytes. BF16 is a GGUF type that loses nothing, so the
    # image must not change.
    writer = gguf.GGUFWriter(tmp_path / "tiny.gguf", "flux")
    for name, weight in transformer.state_dict().items():
        writer.add_tensor(name, gguf.quantize(weight.float().numpy(), gguf.GGMLQuantizationType.BF16), raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    transformer.save_config(tmp_path / "config")
    ours.register_modules(transformer=Flux3Transformer2DModel.from_single_file(
        tmp_path / "tiny.gguf", config=str(tmp_path / "config"), dtype=torch.bfloat16,
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    ))
    assert ours.transformer.dtype == torch.uint8
    assert draw().tobytes() == expected.tobytes()


def test_models_that_are_not_offered_are_not_listed(models_dir):
    rows = library.Library("Q6", models=["flux1-schnell"]).rows()
    assert {key for key, row in rows.items() if row.visible} == {"flux1-schnell-Q6", "shared-flux1", "helper"}


def test_the_models_to_offer_can_be_chosen(monkeypatch):
    monkeypatch.delenv("FLUXXEN_MODELS", raising=False)
    assert runtime.models_to_offer() == list(MODELS)
    monkeypatch.setattr(runtime, "ON_ZEROGPU", True)
    assert runtime.models_to_offer() == ["flux1-schnell", "flux1-dev", "flux1-krea-dev"]
    monkeypatch.setenv("FLUXXEN_MODELS", "flux2-klein-4b, flux1-schnell")
    assert runtime.models_to_offer() == ["flux1-schnell", "flux2-klein-4b"]
    monkeypatch.setenv("FLUXXEN_MODELS", "flux9")
    with pytest.raises(SystemExit, match="flux9"):
        runtime.models_to_offer()


def test_a_lora_for_another_family_gets_a_warning():
    hint = lambda source, model: app.look_up_lora(source, None, model)[1]
    assert "may not fit" in hint("me/klein", "flux1-dev") and "may not fit" in hint("me/many", "flux2-klein-4b")
    assert "may not fit" not in hint("me/klein", "flux2-klein-4b") + hint("me/many", "flux1-schnell")


def test_setup_names_the_model_in_full():
    names = [app.setup_label(key, "Square 1:1", "Speed", 1)["label"].split(" · ")[1] for key in MODELS]
    assert names == ["Schnell", "Dev", "Krea", "FLUX.2 Klein 4B", "FLUX.3 Klein"]


class FakePipe:
    def __init__(self, transformer, results):
        self.transformer, self.results = transformer, results

    def register_modules(self, transformer):
        self.transformer = transformer

    def encode_prompt(self, prompt, max_sequence_length):
        return self.results


@pytest.fixture
def fake_manager(monkeypatch):
    """A manager that loads nothing real. `log` says what it would have downloaded and loaded."""
    from engine.pipeline_manager import PipelineManager

    log = []

    class Manager(PipelineManager):
        def _download_together(self, keys):
            log.append(("get", *keys))

        def _download(self, key):
            return key

        def _load_transformer(self, key, path):
            log.append(("load", key))
            return SimpleNamespace(key=key, to=lambda device: None)

        def _load_pipeline(self, family, transformer):
            log.append(("text encoders", family))
            return FakePipe(transformer, ("embeds", "pooled", "ids") if family == "flux1" else ("embeds", "ids"))

        def _free_memory(self):
            pass

        def _scheduler(self, key):
            return key

    return Manager, log


def test_switching_family_replaces_the_text_encoders(fake_manager):
    Manager, log = fake_manager
    manager = Manager()
    manager.load("flux1-schnell")
    manager.ensure("flux1-dev")
    assert ("text encoders", "flux1") in log and len(log) == 4
    log.clear()
    pipe = manager.ensure("flux2-klein-4b")
    assert log == [("get", "flux2-klein-4b"), ("load", "flux2-klein-4b"), ("text encoders", "flux2-klein-4b")]
    assert list(manager.pipes) == ["flux2-klein-4b"] and list(manager.transformers) == ["flux2-klein-4b"]
    assert pipe.transformer.key == pipe.scheduler == "flux2-klein-4b"


def test_a_failed_switch_can_be_tried_again(fake_manager, monkeypatch):
    Manager, log = fake_manager
    manager = Manager()
    manager.load("flux1-schnell")
    working = Manager._load_pipeline
    monkeypatch.setattr(Manager, "_load_pipeline", lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        manager.ensure("flux2-klein-4b")
    assert not manager.is_loaded("flux2-klein-4b")
    monkeypatch.setattr(Manager, "_load_pipeline", working)
    assert manager.ensure("flux2-klein-4b").transformer.key == "flux2-klein-4b"
    assert manager.ensure("flux1-dev").transformer.key == "flux1-dev"


def test_zerogpu_keeps_every_family_loaded(fake_manager):
    Manager, log = fake_manager
    manager = Manager(keep_all=True, models=["flux1-schnell", "flux2-klein-4b"])
    manager.load("flux1-schnell")
    log.clear()
    for key in ("flux2-klein-4b", "flux1-schnell"):
        assert manager.ensure(key).transformer.key == key
    assert not log
    with pytest.raises(ValueError):
        manager.ensure("flux1-dev")


def test_each_family_reads_the_prompt_its_own_way(fake_manager):
    pytest.importorskip("torch")
    Manager, _ = fake_manager
    manager = Manager(keep_all=True, models=["flux1-schnell", "flux2-klein-4b"])
    manager.load("flux1-schnell")
    assert manager.encode("a cat", 256) == {"prompt_embeds": "embeds", "pooled_prompt_embeds": "pooled"}
    manager.ensure("flux2-klein-4b")
    assert manager.encode("a cat", 256) == {"prompt_embeds": "embeds"}


def test_nothing_is_deleted_while_the_gpu_is_busy(shelf):
    from threading import Thread

    shelf.download("flux1-dev-Q8")
    finish_downloads(shelf)
    other = Thread(target=shelf.manager.lock.acquire)
    other.start(), other.join()
    with pytest.raises(library.LibraryError, match="busy"):
        shelf.delete("flux1-dev-Q8")
    assert library.ITEMS["flux1-dev-Q8"].file.path.exists()


def test_a_full_disk_is_explained(shelf, models_dir, monkeypatch):
    monkeypatch.setattr(library, "free_space", lambda: 13e9)
    with pytest.raises(library.LibraryError, match="needs 14 GB free, and there is 13 GB"):
        shelf.download("flux1-dev-Q8")
    assert not models_dir.fetched


def test_a_failed_download_can_be_tried_again(shelf, monkeypatch):
    fetch = downloads.fetch

    def fail(*args):
        raise ConnectionError

    monkeypatch.setattr(downloads, "fetch", fail)
    shelf.download("flux1-dev-Q8")
    finish_downloads(shelf)
    row = shelf.rows()["flux1-dev-Q8"]
    assert "⚠" in row.text and row.can_download
    monkeypatch.setattr(downloads, "fetch", fetch)
    shelf.download("flux1-dev-Q8")
    finish_downloads(shelf)
    assert shelf.rows()["flux1-dev-Q8"].can_delete


def test_a_file_you_added_gets_a_warning(shelf):
    file = library.ITEMS["flux1-dev-Q6"].file
    file.path.parent.mkdir(parents=True)
    file.path.touch()
    row = shelf.rows()["flux1-dev-Q6"]
    assert row.visible and "not used on this graphics card" in row.text and "yourself" in row.warning


@pytest.mark.parametrize("links", [True, False])
def test_delete_also_removes_the_old_cache_copy(shelf, tmp_path, monkeypatch, links):
    """As Hugging Face lays it out: with links, or without them on some Windows computers."""
    import huggingface_hub

    item = library.ITEMS["flux1-dev-Q8"]
    repo = tmp_path / "hub" / "models--x"
    blob, others = repo / "blobs" / "etag", repo / "blobs" / "other"
    snapshots = [repo / "snapshots" / name / item.file.name for name in (item.file.revision, "older")]
    for path in (blob, *snapshots):
        path.parent.mkdir(parents=True, exist_ok=True)
    others.write_text("another file")
    if links:
        blob.write_text("model")
        for path in snapshots:
            path.symlink_to(blob)
    else:
        snapshots[0].write_text("model")
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache",
        lambda name_repo, name, **kw: str(snapshots[0]) if name == item.file.name and snapshots[0].exists() else None,
    )
    assert shelf.rows()[item.key].can_delete  # found, although it isn't in the models folder yet
    downloads.reuse(item.file)
    assert item.file.path.exists()
    shelf.delete(item.key)
    assert not any(path.exists() or path.is_symlink() for path in (blob, *snapshots, item.file.path)) and others.exists()


def test_deleting_the_prompt_helper_unloads_it(shelf):
    folder = shelf._last_file(library.ITEMS["helper"]).path.parent
    folder.mkdir(parents=True)
    for name in ("config.json", "model.safetensors"):
        (folder / name).touch()
    shelf.helper.model = "loaded"
    shelf.delete("helper")
    assert shelf.helper.model is None and not list(folder.glob("*.*s*n*"))


@pytest.mark.parametrize(
    "options, allowed", [([], None), (["--listen", "--password", "x"], None), (["--listen"], "0"), (["--share", "--password", "x"], "0")],
)
def test_only_the_owner_can_manage_models(monkeypatch, options, allowed):
    monkeypatch.setenv("FLUXXEN_MANAGE_MODELS", "")
    monkeypatch.delenv("FLUXXEN_MANAGE_MODELS")
    monkeypatch.delenv("FLUXXEN_PASSWORD", raising=False)
    monkeypatch.setattr(sys, "argv", ["launch.py", *options])
    monkeypatch.setattr(launch, "check_port", lambda *args: None)
    monkeypatch.setattr(launch, "save_memory", lambda: None)
    monkeypatch.setattr(app.demo, "launch", lambda **options: None)
    monkeypatch.setattr(app.demo, "block_thread", lambda: None)
    launch.main()
    assert os.getenv("FLUXXEN_MANAGE_MODELS") == allowed


@pytest.mark.parametrize(
    "options, ip, link",
    [
        (["--listen"], "192.0.2.1", "http://192.0.2.1:33526"),
        (["--listen", "--port", "7861"], "192.0.2.1", None),  # a port the machine doesn't open
        (["--listen"], "", None),  # not on Vast.ai
        ([], "192.0.2.1", None),  # only this machine can connect
    ],
)
def test_vast_link_is_printed(monkeypatch, capsys, options, ip, link):
    monkeypatch.setenv("FLUXXEN_MANAGE_MODELS", "0")
    monkeypatch.setenv("PUBLIC_IPADDR", ip)
    monkeypatch.setenv("VAST_TCP_PORT_7860", "33526")
    monkeypatch.setattr(sys, "argv", ["launch.py", *options])
    monkeypatch.setattr(launch, "check_port", lambda *args: None)
    monkeypatch.setattr(launch, "save_memory", lambda: None)
    monkeypatch.setattr(app.demo, "launch", lambda **options: None)
    monkeypatch.setattr(app.demo, "block_thread", lambda: None)
    launch.main()
    printed = capsys.readouterr().out
    assert f"browser: {link}\n" in printed if link else "browser:" not in printed


def test_a_space_never_lets_visitors_manage_models(monkeypatch):
    monkeypatch.setenv("FLUXXEN_MANAGE_MODELS", "1")
    assert runtime.can_manage_models()
    monkeypatch.setattr(runtime, "ON_SPACE", True)
    assert not runtime.can_manage_models()


def typed(name, text):
    return name, text, []


def picked(name, *values):
    return name, "", list(values)


def in_sheet(session, key):
    """One setting of every image, in the order of the sheet."""
    return [item["settings"][key] for _, item in sorted(session.batch.placed().items())]


@pytest.mark.parametrize(
    "name, text, values",
    [
        (sheets.STEPS, "4, 8,12, 4", (4, 8, 12)),
        (sheets.STEPS, "10 to 50 by 20, quality", (10, 30, 50, "Quality")),
        (sheets.SEED, "3 to 1", (3, 2, 1)),
        ("LoRA 1 weight", "-0.2 to 0.4 by 0.2", (-0.2, 0.0, 0.2, 0.4)),
        ("LoRA 1 weight", "0.1 to 0.35 by 0.1", (0.1, 0.2, 0.3)),
        (sheets.GUIDANCE, "2\n3.5", (2.0, 3.5)),
        (sheets.WORDS, "a cat, a dog", ("a cat", "a dog")),
        (sheets.WORDS, "a cat\na big, old dog", ("a cat", "a big, old dog")),
    ],
)
def test_axis_values_can_be_typed(name, text, values):
    assert sheets.read_values(name, text, [], []) == values


@pytest.mark.parametrize(
    "name, text",
    [
        (sheets.STEPS, ""), (sheets.STEPS, "0"), (sheets.STEPS, "4.5"), (sheets.STEPS, "999"), (sheets.STEPS, "many"),
        (sheets.SEED, "1 to 4000000000"), (sheets.SEED, "1 to 5 by 0"), (sheets.SEED, "-1"), (sheets.SEED, "nan"),
        (sheets.GUIDANCE, "1 to 2 by 1.2.3"), (sheets.GUIDANCE, "50"), ("LoRA 1 weight", "3"), ("LoRA 1 weight", "inf"),
    ],
)
def test_bad_axis_values_are_explained(name, text):
    with pytest.raises(sheets.SheetError):
        sheets.read_values(name, text, [], [])


def test_a_sheet_has_every_combination_in_reading_order():
    session = create("a cat", model_key="flux1-dev", count=4, axes=[typed("Steps", "4, 8"), typed("Guidance", "2, 3, 4"), typed("Seed", "1, 2")])
    made = list(zip(in_sheet(session, "seed"), in_sheet(session, "guidance"), in_sheet(session, "steps")))
    assert made == [(seed, guidance, steps) for seed in (1, 2) for guidance in (2, 3, 4) for steps in (4, 8)]
    assert session.batch.columns == 2
    assert session.batch.sheet.captions()[1] == "Steps: 8 · Guidance: 2 · Seed: 1"


def test_every_image_of_a_sheet_has_the_same_seed():
    assert len(set(in_sheet(create("a cat", axes=[typed("Steps", "1 to 6")]), "seed"))) == 1


def test_models_are_swapped_once_each_and_keep_their_own_settings():
    keys = ["flux1-dev", "flux1-krea-dev", "flux1-schnell"]
    session = create("a cat", model_key="flux1-dev", guidance=3.5, axes=[picked("Model", *keys), typed("Seed", "1, 2"), UNUSED])
    assert [item["settings"]["model"] for item in session.batch.items] == [key for key in keys for _ in range(2)]  # as made
    assert in_sheet(session, "model") == keys * 2  # as shown
    assert in_sheet(session, "steps")[:3] == [28, 28, 4]
    assert in_sheet(session, "guidance")[:3] == [3.5, 4.5, 0]
    chosen = create("a cat", model_key="flux1-dev", guidance=2, axes=[picked("Model", *keys)])
    assert in_sheet(chosen, "guidance") == [2, 2, 0]


def test_words_prompts_and_styles_can_be_compared():
    words = create("a cat on a mat", axes=[typed("Words in the prompt", "cat, dog"), picked("Style", sheets.NO_STYLE, "Anime")], styles=["Cinematic"])
    assert in_sheet(words, "prompt") == ["a cat on a mat", "a dog on a mat"] * 2
    assert in_sheet(words, "styles") == [[], [], ["Anime"], ["Anime"]]
    assert in_sheet(create("one\n\ntwo", axes=[UNUSED, picked("Prompts")]), "prompt") == ["one", "two"]


def test_lora_weights_and_files_can_be_compared():
    files = ["many_000000500.safetensors", "many_000003000.safetensors"]
    session = create(
        "a cat", loras=[("me/many", None, 0), ("me/one", None, 0.5)],
        axes=[typed("LoRA 1 weight", "0, 0.5, 1"), picked("LoRA 1 file", *files)],
    )
    used = [[(lora["file"], lora["weight"]) for lora in every] for every in in_sheet(session, "loras")]
    other = ("One.safetensors", 0.5)
    assert used == [[other] if not weight else [(file, weight), other] for file in files for weight in (0, 0.5, 1)]


def test_files_on_this_computer_can_be_compared(tmp_path, monkeypatch):
    names = ["mine_1.safetensors", "mine_2.safetensors"]
    for name in names:
        REPOS[name] = loras.Found(name, {name: 1})
    monkeypatch.setattr(loras, "local_files", lambda: dict.fromkeys(names))
    try:
        assert app.choose_axis("LoRA 1 file", names[0])[1]["choices"] == names
        session = create("a cat", loras=[(names[0], None, 1)], axes=[picked("LoRA 1 file", *names)])
        assert [[lora["source"] for lora in used] for used in in_sheet(session, "loras")] == [[name] for name in names]
    finally:
        for name in names:
            del REPOS[name]


@pytest.mark.parametrize(
    "prompt, axes, message",
    [
        ("a cat", [typed("Steps", "4"), typed("Steps", "8")], "two axes"),
        ("a cat", [typed("Steps", "4, 20")], "too many for FLUX.1 Schnell"),
        ("a cat", [typed("Guidance", "2, 3")], "has no guidance"),
        ("a cat", [typed("LoRA 2 weight", "1")], "LoRA 2 is empty"),
        ("a cat", [typed("Words in the prompt", "dog, cat")], "isn't in your prompt"),
        ("one\n\ntwo", [typed("Steps", "4")], "uses one prompt"),
        ("a cat", [picked("Model")], "Choose some values"),
        ("a cat", [typed("Seed", "1 to 65")], "the most at once is 64"),
    ],
)
def test_sheets_that_cannot_work_are_explained_and_make_nothing(prompt, axes, message):
    with pytest.warns(UserWarning, match=message):
        assert create(prompt, axes=axes, loras=[app.EMPTY_SLOT] * 3).batches == []


def test_generate_says_how_big_the_sheet_is():
    label, note = app.count_images("a cat", 4, *typed("Steps", "4, 8"), *UNUSED, *typed("Seed", "1 to 3"))
    assert label == "Generate 6" and "2 × 3 = 6 images" in note["value"]
    assert app.count_images("a cat", 1, *typed("Steps", "x"), *UNUSED, *UNUSED)[1]["value"].startswith("⚠ XYZ")
    assert app.count_images("a cat", 1, *UNUSED, *UNUSED, *UNUSED)[0] == "Generate"


def test_a_sheet_downloads_as_one_labelled_picture():
    session = create("a cat", axes=[typed("Steps", "2, 4"), typed("Seed", "1, 2")])
    with Image.open(session.batch.picture) as picture:
        assert picture.width > 2048 and picture.height > 2048
    with zipfile.ZipFile(session.batch.zip) as file:
        assert len(file.namelist()) == 5
    assert create("a cat", count=2).batch.picture is None


def test_a_big_sheet_is_made_smaller(tmp_path):
    path = tmp_path / "one.png"
    Image.new("RGB", (64, 64), "red").save(path)
    sheet = sheets.read([typed("Seed", "1 to 8"), typed("Steps", "1 to 8"), UNUSED], ["a cat"])
    picture = sheets.draw(sheet, (1024, 1024), {0: path, 63: path}, ["a cat"])
    assert max(picture.size) < 9000 and picture.width * picture.height < 65e6


def test_a_stopped_sheet_keeps_its_places(monkeypatch):
    images = iter([app.generate_placeholder(request())] * 2 + [None])
    monkeypatch.setattr(app, "make_image", lambda *args: next(images))
    keys = ["flux1-schnell", "flux1-dev"]
    session = create("a cat", axes=[picked("Model", *keys), typed("Seed", "1, 2")])
    assert sorted(session.batch.placed()) == [0, 2]  # the first column
    assert session.batch.picture and len(app.grid_images(session.batch)) == 4
    app.open_from_grid(session, SimpleNamespace(index=1))
    assert session.item is None
    app.open_from_grid(session, SimpleNamespace(index=2))
    assert "FLUX.1 Schnell · Seed: 2" in app.describe_view(session.batch, session.shown())


def test_stop_fills_evenly_when_steps_differ(monkeypatch):
    session, filled = Session(), []

    def make_image(request, stop_file, steps_file):
        for _ in range(request.steps):
            app.note_step(steps_file)
        filled.append(float(re.search(r"--made: ([\d.]+)%", app.show_progress(session))[1]))
        return app.generate_placeholder(request)

    monkeypatch.setattr(app, "make_image", make_image)
    create("a cat", session, axes=[typed("Steps", "2, 8")])
    assert filled == [20, 100]


def test_reuse_settings_leaves_the_sheet():
    assert [value for value in app.clear_axes()[::4]] == [""] * 3


def test_a_visitors_sheet_is_removed_with_their_images(monkeypatch):
    session = create("a cat", axes=[typed("Steps", "2, 4")])
    monkeypatch.setattr(runtime, "ON_SPACE", True)
    app.forget(session)
    assert not Path(session.batch.picture).exists()


def test_sheet_labels_can_have_accents():
    font = sheets.load_font(40)
    missing = bytes(font.getmask("\uffff"))
    assert not [letter for letter in "é×·…ñ" if bytes(font.getmask(letter)) == missing]


def test_a_sheet_loads_each_family_of_models_once():
    keys = ["flux1-schnell", "flux2-klein-4b", "flux1-dev", "flux3-klein"]
    session = create("a cat", axes=[picked("Model", *keys)])
    assert [item["settings"]["model"] for item in session.batch.items] == ["flux1-schnell", "flux1-dev", "flux2-klein-4b", "flux3-klein"]
    assert in_sheet(session, "model") == keys
    assert in_sheet(session, "steps") == [4, 4, 28, 16]
    assert "guidance 3.5 ·" in app.sheet_notes(session.batch)[1]


def test_a_lora_is_not_used_across_families():
    lora = [("me/one", None, 1)]
    with pytest.warns(UserWarning, match="only fits the kind of model"):
        assert create("a cat", loras=lora, axes=[picked("Model", "flux1-dev", "flux3-klein")]).batches == []
    assert len(create("a cat", loras=lora, axes=[picked("Model", "flux1-dev", "flux1-schnell")]).items()) == 2


def test_only_models_on_the_page_can_be_compared(monkeypatch):
    monkeypatch.setattr(app, "OFFERED", ["flux2-klein-4b", "flux3-klein"])
    assert app.choose_axis("Model")[1]["choices"] == [("FLUX.2 Klein 4B", "flux2-klein-4b"), ("FLUX.3 Klein", "flux3-klein")]
