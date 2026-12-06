"""Локальные модели для веб-приложения."""
import gc
import json
import re
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

from generate_ru import translate_prompt

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "model_cache"
for packages in (CACHE / "web_packages", CACHE / "translation_packages"):
    if packages.is_dir():
        sys.path.append(str(packages))

MODELS = {
    "nature": ("Stable Diffusion 1.5", "stable-diffusion-v1-5/stable-diffusion-v1-5", "Природа"),
    "portrait": ("DreamShaper 8", "Lykon/dreamshaper-8", "Портрет"),
    "anime": ("Waifu Diffusion", "hakurei/waifu-diffusion", "Аниме"),
}
FORMATS = {
    "square": ("Квадратный", (512, 512), (1000, 1000)),
    "landscape": ("Горизонтальный", (576, 384), (1500, 1000)),
    "vertical": ("Вертикальный", (384, 576), (1000, 1500)),
}
CLASSIFIER = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
CORRECTOR = "ai-forever/sage-fredt5-distilled-95m"
STEPS = 16
_pipeline = None
_pipeline_model = None


DIFFUSION_FILES = (
    "model_index.json", "scheduler/scheduler_config.json",
    "feature_extractor/preprocessor_config.json",
    "tokenizer/vocab.json", "tokenizer/merges.txt",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    "safety_checker/config.json", "safety_checker/model.fp16.safetensors",
)


def cached_model(repo, required_files):
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(repo, required_files[0], cache_dir=CACHE)
    if isinstance(config, str):
        folder = Path(config).parent
        if all((folder / name).is_file() for name in required_files):
            return str(folder)
    return repo

def analyze(prompt):
    from transformers import AutoTokenizer, pipeline

    source = cached_model(CLASSIFIER, ("config.json", "spm.model", "model.safetensors"))
    classifier = pipeline(
        "zero-shot-classification", model=source,
        tokenizer=AutoTokenizer.from_pretrained(source, cache_dir=CACHE, use_fast=False),
        device=-1, model_kwargs={"cache_dir": str(CACHE), "use_safetensors": True},
    )
    if re.search(r"\b(?:аниме|anime|манга|manga)\b", prompt, re.IGNORECASE):
        return "anime"
    labels = {
        "портрет человека": "portrait",
        "природный пейзаж": "nature",
        "рисованная иллюстрация в японском стиле": "anime",
    }
    result = classifier(prompt, list(labels), hypothesis_template="Это описание изображения: {}.")
    return labels[result["labels"][0]]


def correct(prompt):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source = cached_model(CORRECTOR, ("config.json", "vocab.json", "merges.txt", "model.safetensors"))
    tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=CACHE, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        source, cache_dir=CACHE, use_safetensors=True,
    ).eval()
    tokens = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**tokens, max_new_tokens=192)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip() or prompt


def get_pipeline(key):
    global _pipeline, _pipeline_model
    if key == _pipeline_model:
        return _pipeline

    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from safetensors.torch import load_file

    _pipeline = _pipeline_model = None
    gc.collect()
    torch.set_num_threads(4)
    source = MODELS[key][1]
    if key != "nature":
        source = cached_model(source, DIFFUSION_FILES)
    local_sd = CACHE / "modelscope-sd15"
    if key == "nature" and (local_sd / "model_index.json").is_file():
        source = str(local_sd)
    variant = {"variant": "fp16"} if key != "nature" else {}
    with patch("safetensors.torch.load_file", partial(load_file, backend="pread")):
        pipe = StableDiffusionPipeline.from_pretrained(
            source, torch_dtype=torch.float32, use_safetensors=True, cache_dir=CACHE, **variant,
        ).to("cpu")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    _pipeline, _pipeline_model = pipe, key
    return pipe


def render(key, image_format, prompt, seed, output, source=None):
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline
    from PIL import Image

    _, native_size, export_size = FORMATS[image_format]
    pipe = get_pipeline(key)
    options = {
        "prompt": prompt,
        "num_inference_steps": STEPS,
        "guidance_scale": 7.5,
        "generator": torch.Generator(device="cpu").manual_seed(seed),
    }
    if source is None:
        options.update(width=native_size[0], height=native_size[1])
    else:
        pipe = StableDiffusionImg2ImgPipeline.from_pipe(pipe)
        with Image.open(source) as image:
            options.update(image=image.convert("RGB").resize(native_size, Image.Resampling.LANCZOS),
                           strength=0.60)
    with torch.inference_mode():
        result = pipe(**options)
    if result.nsfw_content_detected and result.nsfw_content_detected[0]:
        raise ValueError("Модель отфильтровала изображение. Попробуйте изменить описание.")
    result.images[0].resize(export_size, Image.Resampling.LANCZOS).save(output, format="PNG")


if __name__ == "__main__":
    # Текстовые модели запускаются отдельно и освобождают память после ответа.
    import torch
    torch.set_num_threads(4)
    command, prompt = json.load(sys.stdin)
    operations = {"classify": analyze, "correct": correct,
                  "translate": lambda text: translate_prompt(text, CACHE)}
    print(json.dumps(operations[command](prompt), ensure_ascii=True))
