import argparse
import codecs
import gc
import json
import os
import re
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf
import tomli
from cached_path import cached_path
from tqdm import tqdm
from hydra.utils import get_class
from omegaconf import OmegaConf
from unidecode import unidecode

from f5_tts.infer.utils_infer import (
    cfg_strength,
    cross_fade_duration,
    device,
    fix_duration,
    infer_process,
    load_model,
    load_vocoder,
    mel_spec_type,
    nfe_step,
    preprocess_ref_audio_text,
    remove_silence_for_generated_wav,
    speed,
    sway_sampling_coef,
    target_rms,
)


parser = argparse.ArgumentParser(
    prog="python3 infer-cli.py",
    description="Commandline interface for E2/F5 TTS with Advanced Batch Processing.",
    epilog="Specify options above to override one or more settings from config.",
)
parser.add_argument(
    "-c",
    "--config",
    type=str,
    default=os.path.join(files("f5_tts").joinpath("infer/examples/basic"), "basic.toml"),
    help="The configuration file, default see infer/examples/basic/basic.toml",
)


# Note. Not to provide default value here in order to read default from config file

parser.add_argument(
    "-m",
    "--model",
    type=str,
    help="The model name: F5TTS_v1_Base | F5TTS_Base | E2TTS_Base | etc.",
)
parser.add_argument(
    "-mc",
    "--model_cfg",
    type=str,
    help="The path to F5-TTS model config file .yaml",
)
parser.add_argument(
    "-p",
    "--ckpt_file",
    type=str,
    nargs="+",
    help="The path(s) to model checkpoint .pt, leave blank to use default for one speaker",
)
parser.add_argument(
    "-v",
    "--vocab_file",
    type=str,
    help="The path to vocab file .txt, leave blank to use default",
)
parser.add_argument(
    "-r",
    "--ref_audio",
    type=str,
    nargs="+",
    help="The reference audio file(s), in speaker order for a JSON generation file.",
)
parser.add_argument(
    "-s",
    "--ref_text",
    type=str,
    nargs="+",
    help="The transcript(s) for the reference audio, in speaker order for a JSON generation file.",
)
parser.add_argument(
    "-t"
    "--ref_file",
    type=str,
    help='JSONL file with one {"audio_file": ..., "text": ...} per line, in speaker order. Replaces --ref_audio and --ref_text.',
)
parser.add_argument(
    "-f",
    "--gen_file",
    type=str,
    help="The file with text to generate",
)
parser.add_argument(
    "-o",
    "--output_dir",
    type=str,
    help="The path to output folder",
)
parser.add_argument(
    "-w",
    "--output_file",
    type=str,
    help="The name of output file",
)
parser.add_argument(
    "--save_chunk",
    action="store_true",
    help="To save each audio chunks during inference",
)
parser.add_argument(
    "--no_legacy_text",
    action="store_false",
    help="Not to use lossy ASCII transliterations of unicode text in saved file names.",
)
parser.add_argument(
    "--remove_silence",
    action="store_true",
    help="To remove long silence found in ouput",
)
parser.add_argument(
    "--load_vocoder_from_local",
    action="store_true",
    help="To load vocoder from local dir, default to ../checkpoints/vocos-mel-24khz",
)
parser.add_argument(
    "--vocoder_name",
    type=str,
    choices=["vocos", "bigvgan"],
    help=f"Used vocoder name: vocos | bigvgan, default {mel_spec_type}",
)
parser.add_argument(
    "--target_rms",
    type=float,
    help=f"Target output speech loudness normalization value, default {target_rms}",
)
parser.add_argument(
    "--cross_fade_duration",
    type=float,
    help=f"Duration of cross-fade between audio segments in seconds, default {cross_fade_duration}",
)
parser.add_argument(
    "--nfe_step",
    type=int,
    help=f"The number of function evaluation (denoising steps), default {nfe_step}",
)
parser.add_argument(
    "--cfg_strength",
    type=float,
    help=f"Classifier-free guidance strength, default {cfg_strength}",
)
parser.add_argument(
    "--sway_sampling_coef",
    type=float,
    help=f"Sway Sampling coefficient, default {sway_sampling_coef}",
)
parser.add_argument(
    "--speed",
    type=float,
    help=f"The speed of the generated audio, default {speed}",
)
parser.add_argument(
    "--fix_duration",
    type=float,
    help=f"Fix the total duration (ref and gen audios) in seconds, default {fix_duration}",
)
parser.add_argument(
    "--device",
    type=str,
    help="Specify the device to run on",
)
args = parser.parse_args()


# config file

config = tomli.load(open(args.config, "rb"))


# command-line interface parameters

model = args.model or config.get("model", "F5TTS_v1_Base")
ckpt_files = args.ckpt_file or config.get("ckpt_file", "")
if isinstance(ckpt_files, str):
    ckpt_files = [ckpt_files] if ckpt_files else []
vocab_file = args.vocab_file or config.get("vocab_file", "")

ref_audios = args.ref_audio or config.get("ref_audio", "infer/examples/basic/basic_ref_en.wav")
if isinstance(ref_audios, str):
    ref_audios = [ref_audios]
ref_texts = (
    args.ref_text
    if args.ref_text is not None
    else config.get("ref_text", "Some call me nature, others call me mother nature.")
)
if isinstance(ref_texts, str):
    ref_texts = [ref_texts]
if args.ref_file:
    if args.ref_audio or args.ref_text is not None:
        parser.error("--ref_file cannot be used with --ref_audio or --ref_text")
    with codecs.open(args.ref_file, "r", "utf-8") as f:
        refs = [json.loads(line) for line in f if line.strip()]
    if not refs:
        parser.error(f"No records found in --ref_file: {args.ref_file}")
    ref_audios = [ref["audio_file"] for ref in refs]
    ref_texts = [ref["text"] for ref in refs]
gen_file = args.gen_file or config.get("gen_file", "")

if ckpt_files:
    ckpt_parts = ckpt_files[0].removeprefix("F5-TTS/").split("/")
    if len(ckpt_parts) >= 3:
        dataset_name, ckpt_name = ckpt_parts[1:3]
        ckpt_name = ckpt_name.removesuffix(".pt")
    else:
        ckpt_path = Path(ckpt_files[0])
        dataset_name, ckpt_name = ckpt_path.parent.name or model, ckpt_path.stem
else:
    dataset_name, ckpt_name = model, "default"
output_dir = args.output_dir or os.path.join("tests", dataset_name, ckpt_name)
if args.output_file:
    output_file = args.output_file
elif gen_file:
    output_file = f"{Path(gen_file).stem}.wav"
else:
    output_file = config.get("output_file", f"infer_cli_{datetime.now().strftime(r'%Y%m%d_%H%M%S')}.wav")

save_chunk = args.save_chunk or config.get("save_chunk", False)
use_legacy_text = args.no_legacy_text or config.get("no_legacy_text", False)  # no_legacy_text is a store_false arg
if save_chunk and use_legacy_text:
    print(
        "\nWarning to --save_chunk: lossy ASCII transliterations of unicode text for legacy (.wav) file names, --no_legacy_text to disable.\n"
    )

remove_silence = args.remove_silence or config.get("remove_silence", False)
load_vocoder_from_local = args.load_vocoder_from_local or config.get("load_vocoder_from_local", False)

vocoder_name = args.vocoder_name or config.get("vocoder_name", mel_spec_type)
target_rms = args.target_rms or config.get("target_rms", target_rms)
cross_fade_duration = args.cross_fade_duration or config.get("cross_fade_duration", cross_fade_duration)
nfe_step = args.nfe_step or config.get("nfe_step", nfe_step)
cfg_strength = args.cfg_strength or config.get("cfg_strength", cfg_strength)
sway_sampling_coef = args.sway_sampling_coef or config.get("sway_sampling_coef", sway_sampling_coef)
speed = args.speed or config.get("speed", speed)
fix_duration = args.fix_duration or config.get("fix_duration", fix_duration)
device = args.device or config.get("device", device)


def resolve_example_path(path):
    if "infer/examples/" in path:
        return str(files("f5_tts").joinpath(path))
    return path


# patches for pip pkg user
ref_audios = [resolve_example_path(path) for path in ref_audios]
if "infer/examples/" in gen_file:
    gen_file = str(files("f5_tts").joinpath(f"{gen_file}"))
if "voices" in config:
    for voice in config["voices"]:
        voice_ref_audio = config["voices"][voice]["ref_audio"]
        if "infer/examples/" in voice_ref_audio:
            config["voices"][voice]["ref_audio"] = str(files("f5_tts").joinpath(f"{voice_ref_audio}"))



# output path

wave_path = Path(output_dir) / output_file
# spectrogram_path = Path(output_dir) / "infer_cli_out.png"
if save_chunk:
    output_chunk_dir = os.path.join(output_dir, f"{Path(output_file).stem}_chunks")
    if not os.path.exists(output_chunk_dir):
        os.makedirs(output_chunk_dir)


# load vocoder

if vocoder_name == "vocos":
    vocoder_local_path = "../checkpoints/vocos-mel-24khz"
elif vocoder_name == "bigvgan":
    vocoder_local_path = "../checkpoints/bigvgan_v2_24khz_100band_256x"

vocoder = load_vocoder(
    vocoder_name=vocoder_name, is_local=load_vocoder_from_local, local_path=vocoder_local_path, device=device
)


# load TTS model

model_cfg = OmegaConf.load(
    args.model_cfg or config.get("model_cfg", str(files("f5_tts").joinpath(f"configs/{model}.yaml")))
)
model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
model_arc = model_cfg.model.arch

repo_name, ckpt_step, ckpt_type = "F5-TTS", 1250000, "safetensors"

if model != "F5TTS_Base":
    assert vocoder_name == model_cfg.model.mel_spec.mel_spec_type

# override for previous models
if model == "F5TTS_Base":
    if vocoder_name == "vocos":
        ckpt_step = 1200000
    elif vocoder_name == "bigvgan":
        model = "F5TTS_Base_bigvgan"
        ckpt_type = "pt"
elif model == "E2TTS_Base":
    repo_name = "E2-TTS"
    ckpt_step = 1200000

if vocab_file.startswith("hf://"):
    vocab_file = str(cached_path(vocab_file))


# inference process


def crossfade_audio_segments(left, right, sample_rate, fade_duration):
    if fade_duration <= 0:
        return np.concatenate([left, right])

    fade_samples = int(fade_duration * sample_rate)
    if fade_samples <= 0 or fade_samples >= min(len(left), len(right)):
        return np.concatenate([left, right])

    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if left.ndim == 1:
        fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        left_tail = left[-fade_samples:] * fade_out
        right_head = right[:fade_samples] * fade_in
        return np.concatenate([left[:-fade_samples], left_tail + right_head, right[fade_samples:]])

    fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)[:, None]
    fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)[:, None]
    left_tail = left[-fade_samples:, :] * fade_out
    right_head = right[:fade_samples, :] * fade_in
    return np.concatenate([left[:-fade_samples, :], left_tail + right_head, right[fade_samples:, :]], axis=0)


def pan_audio(wave, ear, stereo=False):
    wave = np.asarray(wave, dtype=np.float32)
    if ear is None and not stereo:
        return wave
    if ear not in (None, "left", "right"):
        raise ValueError(f"Unsupported ear for hard panning: {ear}")
    if wave.ndim != 1:
        raise ValueError("Hard panning requires mono audio")

    stereo_wave = np.zeros((len(wave), 2), dtype=wave.dtype)
    if ear is None:
        stereo_wave[:, 0] = wave
        stereo_wave[:, 1] = wave
    else:
        stereo_wave[:, 0 if ear == "left" else 1] = wave
    return stereo_wave


def mix_audio_tracks(audio_tracks):
    if not audio_tracks:
        raise ValueError("Cannot mix an empty set of speaker audio tracks")

    sample_rate = audio_tracks[0][1]
    waves = []
    max_length = 0
    for wave, track_sample_rate in audio_tracks:
        if track_sample_rate != sample_rate:
            raise ValueError(
                f"Sample rate mismatch while mixing speaker tracks: {track_sample_rate} != {sample_rate}"
            )
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim != 1:
            raise ValueError("Mixing simultaneous speakers requires mono audio tracks")
        waves.append(wave)
        max_length = max(max_length, len(wave))

    mixed_wave = np.zeros(max_length, dtype=np.float32)
    active_tracks = np.zeros(max_length, dtype=np.int32)
    for wave in waves:
        mixed_wave[: len(wave)] += wave
        active_tracks[: len(wave)] += 1
    np.divide(mixed_wave, active_tracks, out=mixed_wave, where=active_tracks > 0)
    return mixed_wave, sample_rate


def join_audio_segments(audio_segments, output_path, fade_duration=cross_fade_duration, ear=None):
    if not audio_segments:
        return

    final_wave, sample_rate = audio_segments[0]
    final_wave = np.asarray(final_wave, dtype=np.float32)
    for segment, segment_sample_rate in audio_segments[1:]:
        if segment_sample_rate != sample_rate:
            raise ValueError(
                f"Sample rate mismatch while joining audio segments: {segment_sample_rate} != {sample_rate}"
            )
        final_wave = crossfade_audio_segments(
            final_wave, np.asarray(segment, dtype=np.float32), sample_rate, fade_duration
        )

    if ear is not None:
        final_wave = pan_audio(final_wave, ear)

    sf.write(str(output_path), final_wave, sample_rate)
    print(f"Joined audio written to {output_path}")


def load_tts_model(checkpoint_file):
    if not checkpoint_file:
        checkpoint_file = str(cached_path(f"hf://SWivid/{repo_name}/{model}/model_{ckpt_step}.{ckpt_type}"))
    elif checkpoint_file.startswith("hf://"):
        checkpoint_file = str(cached_path(checkpoint_file))

    print(f"Using {model} with checkpoint {checkpoint_file}...")
    return load_model(
        model_cls,
        model_arc,
        checkpoint_file,
        mel_spec_type=vocoder_name,
        vocab_file=vocab_file,
        device=device,
    )


def generate_audio_segments(texts, ref_audio, ref_text, ema_model):
    audio_segments = []
    for text in tqdm(texts, total=len(texts), desc="Generating samples"):
        audio_segment, final_sample_rate, _ = infer_process(
            ref_audio,
            ref_text,
            text,
            ema_model,
            vocoder,
            mel_spec_type=vocoder_name,
            target_rms=target_rms,
            cross_fade_duration=cross_fade_duration,
            nfe_step=nfe_step,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            speed=speed,
            fix_duration=fix_duration,
            device=device,
        )
        audio_segments.append((audio_segment, final_sample_rate))
    return audio_segments


def write_audio_segments(audio_segments, output_path, ear=None):
    if audio_segments:
        join_audio_segments(audio_segments, output_path, cross_fade_duration, ear=ear)
        if remove_silence:
            remove_silence_for_generated_wav(str(output_path))


def speaker_output_file(base_output_file, speaker_id):
    base_path = Path(base_output_file)
    return base_path.with_name(f"{base_path.stem}_{speaker_id}{base_path.suffix}")


def load_jsonl_utterances(gen_file):
    utterances = []
    with codecs.open(gen_file, "r", "utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                utterance = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL record on line {line_number} of {gen_file}: {error}") from error
            if not isinstance(utterance, dict) or set(utterance) - {"text", "speakers", "ear"}:
                raise ValueError(f"Invalid utterance fields on line {line_number} of {gen_file}")
            text = utterance.get("text")
            speaker_ids = utterance.get("speakers")
            ear = utterance.get("ear")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Utterance on line {line_number} of {gen_file} needs non-empty string text")
            if not isinstance(speaker_ids, list) or not speaker_ids:
                raise ValueError(f"Utterance on line {line_number} of {gen_file} needs a non-empty speakers list")
            if any(
                not isinstance(speaker_id, str)
                or not speaker_id.isascii()
                or not speaker_id.isdecimal()
                or int(speaker_id) < 1
                for speaker_id in speaker_ids
            ):
                raise ValueError(
                    f"Utterance on line {line_number} of {gen_file} needs positive string speaker IDs"
                )
            if len(set(speaker_ids)) != len(speaker_ids):
                raise ValueError(f"Utterance on line {line_number} of {gen_file} has duplicate speaker IDs")
            if ear not in (None, "left", "right"):
                raise ValueError(f"Utterance on line {line_number} of {gen_file} ear must be \"left\" or \"right\"")
            utterances.append({"text": text, "speakers": speaker_ids, "ear": ear})
    if not utterances:
        raise ValueError(f"No non-empty utterance records found in generation file: {gen_file}")
    return utterances


def main():
    if not gen_file:
        load_tts_model(ckpt_files[0] if ckpt_files else "")
        return

    generation_format = Path(gen_file).suffix.lower()
    if generation_format == ".jsonl":
        utterances = load_jsonl_utterances(gen_file)
        used_speaker_ids = sorted(
            {speaker_id for utterance in utterances for speaker_id in utterance["speakers"]}, key=int
        )
        expected_speaker_ids = [str(index) for index in range(1, len(used_speaker_ids) + 1)]
        if used_speaker_ids != expected_speaker_ids:
            raise ValueError("JSONL speaker IDs must be consecutive, starting at \"1\"")

        speaker_count = len(expected_speaker_ids)
        speaker_checkpoints = ckpt_files or ([""] if speaker_count == 1 else [])
        if len(speaker_checkpoints) != speaker_count:
            raise ValueError(f"Expected {speaker_count} --ckpt_file values, got {len(speaker_checkpoints)}")
        if len(ref_audios) != speaker_count:
            raise ValueError(f"Expected {speaker_count} --ref_audio values, got {len(ref_audios)}")
        if len(ref_texts) != speaker_count:
            raise ValueError(f"Expected {speaker_count} --ref_text values, got {len(ref_texts)}")

        tracks_by_utterance = [[] for _ in utterances]
        for speaker_id in used_speaker_ids:
            speaker_index = int(speaker_id) - 1
            utterance_indices = [
                index for index, utterance in enumerate(utterances) if speaker_id in utterance["speakers"]
            ]
            print(f"Speaker: {speaker_id}")
            processed_ref_audio, processed_ref_text = preprocess_ref_audio_text(
                ref_audios[speaker_index], ref_texts[speaker_index]
            )
            ema_model = load_tts_model(speaker_checkpoints[speaker_index])
            for utterance_index in utterance_indices:
                utterance = utterances[utterance_index]
                audio_segment = generate_audio_segments(
                    [utterance["text"]], processed_ref_audio, processed_ref_text, ema_model
                )[0]
                tracks_by_utterance[utterance_index].append(audio_segment)
            del ema_model
            gc.collect()

        use_stereo_output = any(utterance["ear"] is not None for utterance in utterances)
        audio_by_utterance = []
        for tracks, utterance in zip(tracks_by_utterance, utterances):
            audio, sample_rate = mix_audio_tracks(tracks)
            if use_stereo_output:
                audio = pan_audio(audio, utterance["ear"], stereo=True)
            audio_by_utterance.append((audio, sample_rate))
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        write_audio_segments(audio_by_utterance, Path(output_dir) / output_file)
        return

    is_multi_speaker = generation_format == ".json"
    if is_multi_speaker:
        with codecs.open(gen_file, "r", "utf-8") as f:
            speaker_texts = json.load(f)
        if not isinstance(speaker_texts, dict) or not speaker_texts:
            raise ValueError(f"Expected a non-empty JSON object of speaker IDs to text or speaker settings: {gen_file}")
        if any(not speaker_id.isdigit() or int(speaker_id) < 1 for speaker_id in speaker_texts):
            raise ValueError("JSON speaker IDs must be positive integers encoded as strings")

        speaker_ids = sorted(speaker_texts, key=int)
        if speaker_ids != [str(index) for index in range(1, len(speaker_ids) + 1)]:
            raise ValueError("JSON speaker IDs must be consecutive, starting at \"1\"")
        speaker_count = len(speaker_ids)
        speaker_checkpoints = ckpt_files or ([""] if speaker_count == 1 else [])
        if len(speaker_checkpoints) != speaker_count:
            raise ValueError(f"Expected {speaker_count} --ckpt_file values, got {len(speaker_checkpoints)}")
        if len(ref_audios) != speaker_count:
            raise ValueError(f"Expected {speaker_count} --ref_audio values, got {len(ref_audios)}")
        if len(ref_texts) != speaker_count:
            raise ValueError(f"Expected {speaker_count} --ref_text values, got {len(ref_texts)}")

        speaker_generations = {}
        speaker_ears = {}
        for speaker_id in speaker_ids:
            speaker = speaker_texts[speaker_id]
            if isinstance(speaker, str):
                text, ear = speaker, None
            elif isinstance(speaker, dict):
                if set(speaker) - {"text", "ear"}:
                    raise ValueError(f"Speaker {speaker_id} has unsupported fields in {gen_file}")
                text = speaker.get("text")
                ear = speaker.get("ear")
                if not isinstance(text, str):
                    raise ValueError(f"Speaker {speaker_id} must have a string \"text\" field in {gen_file}")
                if ear not in (None, "left", "right"):
                    raise ValueError(f"Speaker {speaker_id} ear must be \"left\" or \"right\" in {gen_file}")
            else:
                raise ValueError(f"Speaker {speaker_id} must be text or a speaker settings object in {gen_file}")

            texts = [line.strip() for line in text.splitlines() if line.strip()]
            if not texts:
                raise ValueError(f"No non-empty text found for speaker {speaker_id} in {gen_file}")
            speaker_generations[speaker_id] = texts
            speaker_ears[speaker_id] = ear

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        for index, speaker_id in enumerate(speaker_ids):
            print(f"Speaker: {speaker_id}")
            processed_ref_audio, processed_ref_text = preprocess_ref_audio_text(ref_audios[index], ref_texts[index])
            ema_model = load_tts_model(speaker_checkpoints[index])
            audio_segments = generate_audio_segments(
                speaker_generations[speaker_id], processed_ref_audio, processed_ref_text, ema_model
            )
            final_output_path = Path(output_dir) / speaker_output_file(output_file, speaker_id)
            write_audio_segments(audio_segments, final_output_path, ear=speaker_ears[speaker_id])
            del ema_model
            gc.collect()
        return

    if len(ckpt_files) > 1 or len(ref_audios) > 1 or len(ref_texts) > 1:
        raise ValueError("Multiple checkpoints and reference files require a JSON --gen_file")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    ref_audio, ref_text = preprocess_ref_audio_text(ref_audios[0], ref_texts[0])
    ema_model = load_tts_model(ckpt_files[0] if ckpt_files else "")
    with codecs.open(gen_file, "r", "utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        raise ValueError(f"No non-empty lines found in generation file: {gen_file}")

    audio_segments = generate_audio_segments(lines, ref_audio, ref_text, ema_model)
    write_audio_segments(audio_segments, Path(output_dir) / output_file)


if __name__ == "__main__":
    main()
