---
title: Fluxxen
emoji: 🎨
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: mit
startup_duration_timeout: 1h
models:
  - city96/FLUX.1-schnell-gguf
  - city96/FLUX.1-dev-gguf
  - QuantStack/FLUX.1-Krea-dev-GGUF
  - ostris/Flex.1-alpha
  - unsloth/FLUX.2-klein-4B-GGUF
  - black-forest-labs/FLUX.2-klein-4B
  - unsloth/flux-3-image-klein-GGUF
  - Qwen/Qwen3-VL-4B-Instruct
  - Qwen/Qwen3.5-2B
---

# Fluxxen

A Fooocus inspired clean and minimalist UI for the Flux series of models.

**What makes it different**

- **Your own LoRAs, found for you.** Give it your Hugging Face token and the FLUX.1 LoRAs on your account appear in
  a drop-down, private ones included.
- **It suits your graphics card.** From 12 to 32 GB and up, Fluxxen picks the right copy of the model by itself.
- **You always see progress.** A thin bar shows downloads and the time left. The Stop button and the empty image fill
  with colour as each step finishes.
- **A magic wand for prompts.** It turns a few words into a detailed prompt, and Undo brings yours back.

**Try it first:** [Fluxxen on Hugging Face Spaces](https://huggingface.co/spaces/stokemctoke/fluxxen)

**Get started:** [Windows](#windows) · [Linux](#linux) · [Vast.ai and RunPod](#rented-gpus-vastai-and-runpod) ·
[Hugging Face Space](#hugging-face-space)

## Progress

| Milestone | Status |
|---|---|
| M0. Test model switching on Hugging Face ZeroGPU | Done: load the models together at startup |
| M1. Minimal app: prompt, Generate, image, history | Done: runs on rented GPUs and as a Hugging Face Space |
| M2. Setup panel: models, aspect ratios, image count, quality | Done: tested with both models on the Hugging Face Space |
| M3. Styles and advanced settings | Done: running on the Hugging Face Space, with FLUX.1 Krea added |
| M4. LoRAs | Done: tested with three LoRAs at once on the Hugging Face Space |
| M5. Prompt helper | Done: running on the Hugging Face Space |
| M6. Local and rented GPU release | In progress: tested on a rented RTX 3090 and 4090. Not yet tested on RunPod, or on Windows with a graphics card |

## What works now

- Type a prompt and press **Shift+Enter** or **Generate**. **Enter** adds a new line.
- **Several prompts at once:** leave a blank line between them. Each gets the number of images chosen in Setup, and
  Generate shows the total. The most at once is 16, or 4 on a Hugging Face Space. Both limits are in
  [config/presets.yaml](config/presets.yaml).
- The **magic wand** in the prompt box rewrites a short prompt with more detail, using a small language model
  (Qwen3.5-2B). Edit the result, click again for another version of your own words, or undo it. The model and its
  instructions are in [config/models.yaml](config/models.yaml).
- Each image shows its seed, model and time. Click a thumbnail to bring back an earlier one.
- **Download** gives you a PNG with its settings stored inside. **Download batch** puts a whole batch in one .zip file.
- **Stop** ends the job after the step it is on. In a batch, images that are already finished are kept.
  The button and the empty image box fill with the batch's colour as steps finish.
- **Setup** opens the main choices:
  - **Model:** FLUX.1 Schnell (fast), Dev or Krea (both slower, non-commercial licence), FLUX.2 Klein 4B (fast), or
    FLUX.3 Klein (see [its licence](#licences)).
  - **Aspect Ratio:** square, portrait, landscape, or a custom size up to 2 megapixels.
  - **Steps:** Speed, Balanced, Quality or Custom. The first three are 2, 4 and 8 steps for Schnell and
    FLUX.2 Klein, 8, 16 and 24 for FLUX.3 Klein, and 20, 28 and 50 for Dev and Krea.
  - **Images:** 1 to 4 for each prompt. A batch fills a grid one image at a time, each with its own seed. Click one to open it.
  - **Seed and guidance:** fix the seed to repeat an image. Guidance is only for Dev and Krea.
- **Styles**, **LoRAs**, **Models** and **XYZ** open in a panel beside the image, or below it on a phone. The styles and LoRAs in
  use are listed under the prompt. Click one to remove it.
- **Styles** adds a look to your prompt, such as Cinematic or Watercolour. Choose several to combine them, and see
  the final prompt before you generate. To add your own, edit [config/styles.json](config/styles.json).
- **LoRAs** adds up to three LoRAs, each with a weight from -2 to 2 (see below). They have to be made for the kind of
  model you use: FLUX.1, FLUX.2 Klein 4B or FLUX.3 Klein. **Add LoRA** opens
  another slot, and **Remove** empties one. With your Hugging Face token, **your own LoRAs are found and listed for you**.
- **Models** lists each model with its size and whether it is downloaded, and shows the free disk space. **Download**
  gets one ahead of time, and **Delete** frees the space. See [Where models are kept](#where-models-are-kept).
- **XYZ** compares settings in one labelled sheet (see [XYZ sheets](#xyz-sheets)).
- **Use seed** copies an image's seed. **Reuse settings** brings back everything used to make it.
- **History** puts a coloured border round images made together. The colours are `BATCH_COLOURS` in
  [ui/theme.py](ui/theme.py).
- **Full size** shows the open image at its real size. Otherwise images shrink to fit the window.

## Install it on your computer

You need:

- an **NVIDIA graphics card with 12 GB of memory or more**
- about **40 GB of free disk space**, and about 14 GB more for each of the others
- 32 GB of normal memory (RAM) is a sensible amount. We haven't measured the least it can run with.

The first start downloads about 23 GB, so it takes a while. The page opens first and shows how far along it is. You can
press Generate straight away, and your image starts when the download is done. After that it starts much faster. You
don't need a Hugging Face account unless you want your own LoRAs listed.

### Windows

1. Update your NVIDIA driver from [nvidia.com/drivers](https://www.nvidia.com/drivers). Fluxxen needs version 580 or newer.
2. On this page, choose **Code > Download ZIP**. Right-click the ZIP, choose **Extract All**, and open the new folder.
3. Double-click **setup.bat**. If Windows says it protected your PC, choose **More info > Run anyway**. The first time,
   it installs everything, then starts Fluxxen. Your browser opens by itself.
4. After that, double-click **setup.bat** whenever you want to start it.

To stop Fluxxen, close its black window.

### Linux

You need NVIDIA driver 570 or newer.

```
git clone https://github.com/stokemctoke/Fluxxen
cd Fluxxen
./setup.sh
```

### After that

- **Your images** are saved in `outputs/`, in a folder for each day.
- **To update,** run `./setup.sh update` (or `setup.bat update`, with git). If you used the ZIP, extract the new one
  into a new folder, move your `outputs`, `models` and `hf_token.txt` across, and double-click `setup.bat`. Models
  aren't downloaded again.
- **Updating from a version with install and run scripts:** the packages now live in `venv` instead of `.venv`. The
  first run sets up `venv` (quickly, from the downloads it already has), after which you can delete `.venv`.
- **Other modes:** `setup.sh install` repairs the packages, `setup.sh help` lists the options, and on a rented
  machine `setup.sh info` shows the address and password again. The rest of what Fluxxen needs to install and start
  is in [scripts](scripts).
  If you have a `loras` folder from an older version, move that too.
- **Options** go after the command, such as `setup.bat start --port 7861` or `./setup.sh start --port 7861`:

| Option | What it does |
|---|---|
| `--port 7861` | Uses a different port |
| `--listen` | Lets other devices on your network connect |
| `--share` | Makes a temporary public link |
| `--password secret` | Asks for this password, with the user name `fluxxen` |
| `--models-dir D:\models` | Uses this folder for models and LoRAs, such as the one Forge uses |
| `--copy Q6` | Chooses the model copy: `Q8`, `Q6` or `Q5` |
| `--lowvram`, `--no-lowvram` | Turns low-memory mode on or off |
| `--dry-run` | Shows the page with placeholder images, without downloading models |

With `--listen` or `--share`, anyone who can reach the page can use your GPU, so add a password.

### Where models are kept

Everything is in the `models` folder, laid out like the one in Stable Diffusion WebUI Forge:

| Folder | What is in it |
|---|---|
| `models/Stable-diffusion` | The FLUX models, such as `flux1-dev-Q8_0.gguf` |
| `models/Lora` | Your own LoRA files. Those from Hugging Face go in folders named after their owner |
| `models/Shared` | Text encoders and VAE. The FLUX.1 models share one set, and each Klein has its own |
| `models/Prompt-helper` | The magic wand's language model |

- **To free space,** open **Models** and press **Delete**. The model is downloaded again if you choose it later. The
  model in use can't be deleted: make an image with another one first.
- **On a page others can reach,** Download and Delete are hidden: on Spaces, with `--share`, and with `--listen` when there
  is no password.
- **If you have a model already,** put it in `models/Stable-diffusion` with the file name given in
  [config/models.yaml](config/models.yaml). Fluxxen uses your file as it is, and never replaces it.
- **To share models with Forge,** start with `--models-dir` and the path of Forge's own `models` folder.
- **Downloads from an older version** are found and reused. They also stay in Hugging Face's own folder,
  `~/.cache/huggingface/hub`, in case another program uses them. On the same disk this takes no extra space. **Delete**
  removes both copies, or no space would be freed.

### What each card uses

| Card memory | Copy | Mode | Tested with this setup |
|---|---|---|---|
| 32 GB | Q8 | Normal | RTX 5090: 2.5 s |
| 24 GB | Q8 | Low-memory | RTX 3090: 28.1 s, 13.2 GiB peak |
| 16 GB | Q6 | Low-memory | Not tested on a 16 GB card |
| 12 GB | Q5 | Low-memory | RTX 3060: 45.8 s, 9.5 GiB peak |

Times are for one 1024×1024 Schnell image. Low-memory mode keeps the models in normal memory (RAM) and moves
each part to the GPU when it is needed. Q6 also runs on the 3060, but its 11.3 GiB peak leaves little room.

Outside ZeroGPU, one model is loaded at a time. The first image after switching takes longer, and the first
use of any other model downloads it (about 13 to 15 GB for Q8). The prompt helper is another 4.6 GB, the first time
you use it. Larger custom sizes also need more memory than the table shows.

## Rented GPUs: Vast.ai and RunPod

Choose one NVIDIA GPU with **32 GB** or more for full speed, or 12 GB at least.

There is a ready-made Docker image: `ghcr.io/stokemctoke/fluxxen:latest`. It keeps models, images and LoRAs in
`/workspace`, and always asks for a password. Choose your own by setting `FLUXXEN_PASSWORD`, or find the generated one
in the machine's log. The user name is `fluxxen`.

### RunPod

1. Under **Templates**, make a new one with the image `ghcr.io/stokemctoke/fluxxen:latest`.
2. Set the **container disk** to 20 GB and the **volume disk** to 60 GB, mounted at `/workspace`.
3. Under **Expose HTTP ports**, enter `7860`.
4. Add the environment variable `FLUXXEN_PASSWORD`, and `HF_TOKEN` if you want your own LoRAs listed. Use a RunPod
   secret for the token.
5. Deploy it on a machine with CUDA 12.8 or higher. When the log shows `Running on local URL`, choose
   **Connect > HTTP 7860**.

### Vast.ai

1. Make a template with the image `ghcr.io/stokemctoke/fluxxen:latest`, launch mode **Docker entrypoint**, and at
   least **80 GB** of disk.
2. Under **Docker options**, add `-p 7860:7860 -e FLUXXEN_PASSWORD=your-password`, and `-e HF_TOKEN=...` for your own LoRAs.
3. Rent a machine with a CUDA version of **12.8 or higher**. That comes from the machine's driver, so a different image
   doesn't change it.
4. When the log shows `Open Fluxxen in your browser`, open the link next to it and sign in as `fluxxen`. Vast.ai gives
   port 7860 a different number on each machine, so `:7860` won't work in your browser. The link starts with `http://`,
   not `https://`.

This address isn't encrypted, so use a password you don't use anywhere else.

**With Jupyter or SSH instead:** use a plain Ubuntu or Vast.ai base image, with the same disk size and CUDA version as
above. Paste the contents of [scripts/vast-onstart.sh](scripts/vast-onstart.sh) into the template's on-start script.
It installs Fluxxen in `/workspace/fluxxen` when the machine starts, then starts it. Add `-p 7860:7860` to the
template's Docker options, and `-e FLUXXEN_PASSWORD=your-password` to choose the password. Without one, a password is
made up and kept in `/workspace/fluxxen/password.txt`. Open the link in `/workspace/logs/fluxxen_onstart.log` after
`Open Fluxxen in your browser`, or run this in the terminal to see the address and login:

```
/workspace/fluxxen/setup.sh info
```

To start it by hand instead (after stopping the running copy), run `cd /workspace/fluxxen && ./setup.sh start`. On a
rented machine it always listens for outside connections, asks for the password and keeps models in `/workspace/models`.

Like the one above, this address isn't encrypted. If no such link appears, click the machine's IP and ports button and
use the address to the left of `-> 7860/tcp`, with `http://` in front. If port 7860 isn't listed, start it with
`./setup.sh start --share` and open the `.gradio.live` link. Shared pages can't download or delete models in the Models panel.

Download the images you want to keep before you destroy a machine. A stopped one still charges for storage.

## LoRAs

LoRAs made for FLUX.1 Dev, Schnell or Krea work with all three models, though they look best on the one they were
made for. FLUX.2 Klein 4B and FLUX.3 Klein each need LoRAs made for them. Type `owner/name` or paste a Hugging Face link. If a repo holds several files, Fluxxen picks the finished
one and lets you choose another. LoRAs that don't fit the model are refused.

- **Your own LoRAs, listed for you.** Give Fluxxen your Hugging Face token and it finds the FLUX LoRAs on your
  account, private ones included, and puts them in the drop-down. There is no list to keep. Only the names are
  fetched at startup: a LoRA is downloaded the first time you use it.
  - A LoRA is listed if its model page names one of the models here, or the base version of either Klein, as the base model. If one is missing, type
    its `owner/name`. Restart Fluxxen to list new ones.
- **To add your token,** create one with **read** access at
  [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
  - **On your computer:** save it in a text file called `hf_token.txt` next to `app.py`, then restart. Git ignores
    this file. Keep it private.
  - **On a Space:** add it under **Settings > Variables and secrets** as a **secret** called `HF_TOKEN`.
  - **On a rented GPU:** set the environment variable `HF_TOKEN`.
- **Anyone who can open the page can use and see the names of your private LoRAs** while the token is set. A public
  Space ignores the token for this reason, but `--share` and `--listen` do not.
- **Files on your computer:** put `.safetensors` files in `models/Lora`, then restart. A `loras` folder from an older
  version still works.

## XYZ sheets

A sheet makes an image for every combination of up to three settings: X goes across, Y goes down, and Z repeats the whole
block. Open **XYZ**, choose a setting for one axis or more, give its values, and press **Generate**. Everything else
comes from the page, and every image has the same seed unless Seed is an axis.

| Axis | Values |
|---|---|
| Steps, Guidance, Seed | Numbers such as `4, 8, 12`, or a range such as `10 to 50 by 10`. Steps also takes `Speed, Balanced, Quality` |
| Model, Style | Picked from a list. Steps and guidance follow each model, unless you changed the guidance. A LoRA only works if all the models are of its kind |
| Words in the prompt | `cat, dog, fox` makes your prompt as it is, then with `dog` and with `fox` in place of `cat` |
| Prompts | The prompts in the box, with a blank line between them |
| LoRA 1, 2 or 3 weight | Numbers or a range, such as `0.4 to 1.2 by 0.2`. 0 leaves the LoRA out |
| LoRA 1, 2 or 3 file | The files in its repo, such as the steps of a training run, or your own in `models/Lora` |

- The most is 64 images, or 4 on a Hugging Face Space. Both limits are in [config/presets.yaml](config/presets.yaml).
- Images are made in the order that changes models and LoRAs least, so the sheet may not fill from left to right.
- **Download sheet** gives you one picture with labels, which is also saved in `outputs/`. Large sheets are made smaller to
  fit. **Download batch** has every image at full size.
- **Stop** keeps what is finished, and the sheet shows the gaps.

## Hugging Face Space

Runs on ZeroGPU in normal mode, with Q6 copies so that Schnell, Dev and Krea all fit on the GPU together.
With the Q8 copies used before, a Schnell image took between 6 and 24 seconds, with the first run the slowest.
That includes waiting for a GPU, so it varies.

The two Klein models aren't offered there by default, because ZeroGPU loads every model at startup and they don't all fit.
To choose which ones to load, set a variable called `FLUXXEN_MODELS` in the Space's settings, such as
`flux1-schnell,flux2-klein-4b`. The names are in [config/models.yaml](config/models.yaml).

To run your own, duplicate the Space or upload these files to a new Gradio Space with **ZeroGPU** hardware. To have
GitHub update it whenever `master` changes, add a repository secret called `HF_TOKEN` with write access to the Space,
and a repository variable called `HF_SPACE` with its `owner/name`. Changes to a `dev` branch go to a second Space with
`-test` at the end of its name, if you make one.

Never accept the "Update Gradio" prompt. It changes `sdk_version`, which must match `requirements.txt`.

## Licences

**Fluxxen** is open source under the [MIT licence](LICENSE). You can use it, change it, share it and sell it, as long as
you keep the copyright and licence notice with it.

**The models have their own licences.** FLUX.1 Schnell and FLUX.2 Klein 4B are Apache-2.0. FLUX.1 Dev and FLUX.1 Krea are for non-commercial use only, whichever copy is used.

FLUX.3 Klein is licensed by Black Forest Labs Inc. under the
[FLUX Kommunity License](https://huggingface.co/unsloth/flux-3-image-klein-GGUF/blob/main/LICENSE.md). It is free for
non-commercial use. It also lets people and companies with a yearly revenue under US$5 million sell the images they
make, if they filter or review them first. Read it before you put FLUX.3 Klein on a page that other people use.

## More

- Tests: `python -m pytest tests` (needs `pytest`)
- ZeroGPU timings and findings: [docs/zerogpu-notes.md](docs/zerogpu-notes.md)
- The M0 test Space: [spikes/m0-zerogpu](spikes/m0-zerogpu)
