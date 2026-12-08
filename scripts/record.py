import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    GenerationConfig
)

from transformer_lens import HookedTransformer
from transformer_lens.past_key_value_caching import (
    HookedTransformerKeyValueCache
)


# MODEL CONFIGURATION
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "d1e200fcf95ef0d4326873ddf63e5562d5f1fdbb"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16


# DATASET CONFIGURATION
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "questions.jsonl"
OUTPUT_PATH = REPO_ROOT / "output" / "final"

# 1    : pengujian awal
# None : seluruh dataset
QUESTION_LIMIT = None


# GENERATION CONFIGURATION
STRATEGIES = {
    "direct": 1024,
    "cot": 1024,
    "structured": 1024
}


# CPU CONFIGURATION
# CPU_THREADS = (
#     len(os.sched_getaffinity(0))
#     if hasattr(os, "sched_getaffinity")
#     else os.cpu_count() or 1
# )
CPU_THREADS = 4


# DETERMINISTIC CONFIGURATION
SEED = 0

torch.set_num_threads(CPU_THREADS)
torch.set_num_interop_threads(1)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# PROMPT TEMPLATES
SYSTEM_PROMPT = "You are a helpful assistant."

PROMPTS = {
    "direct": (
        "Berikan jawaban akhir dari soal berikut."
        "\n\nSoal:\n"
        "{question}"
    ),

    "cot": (
        "Selesaikan soal berikut langkah demi langkah "
        "hingga memperoleh jawaban akhir."
        "\n\nSoal:\n"
        "{question}"
    ),

    "structured": (
        "Selesaikan soal berikut dengan terlebih dahulu "
        "merencanakan penyelesaiannya, kemudian lakukan "
        "penyelesaian hingga memperoleh jawaban akhir."
        "\n\nSoal:\n"
        "{question}"
    )
}


# GPU VALIDATION
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

torch.cuda.set_device(DEVICE)

if not torch.cuda.is_bf16_supported():
    raise RuntimeError("GPU does not support BF16.")

GPU_NAME = torch.cuda.get_device_name(DEVICE)

GPU_MEMORY = (
    torch.cuda.get_device_properties(DEVICE).total_memory
    / (1024 ** 3)
)

print("GPU:", GPU_NAME)
print(f"VRAM: {GPU_MEMORY:.2f} GiB")
print("CPU threads:", CPU_THREADS)


# LOAD TOKENIZER AND CONFIGURATION
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=REVISION
)

generation_config = GenerationConfig.from_pretrained(
    MODEL_NAME,
    revision=REVISION
)


# LOAD MODEL
model = HookedTransformer.from_pretrained_no_processing(
    MODEL_NAME,
    revision=REVISION,
    tokenizer=tokenizer,
    device=DEVICE,
    dtype=DTYPE,
    default_prepend_bos=False
)

model.eval()


# MODEL ARCHITECTURE
N_LAYERS = model.cfg.n_layers
D_MODEL = model.cfg.d_model
D_VOCAB = model.cfg.d_vocab_out

assert N_LAYERS == 28
assert D_MODEL == 3584
assert D_VOCAB == 152064


# END OF SEQUENCE TOKENS
EOS_IDS = generation_config.eos_token_id

if isinstance(EOS_IDS, int):
    EOS_IDS = [EOS_IDS]

if not EOS_IDS:
    raise RuntimeError("EOS token is not defined.")


# RESIDUAL STREAM HOOKS
HOOK_NAMES = [
    f"blocks.{layer}.hook_resid_post"
    for layer in range(N_LAYERS)
]

assert all(
    name in model.hook_dict
    for name in HOOK_NAMES
)


# CHAT TEMPLATE AND TOKENIZATION
def tokenize_prompt(prompt):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True
    )


# DISPLAY MODEL INFORMATION
print("Model:", MODEL_NAME)
print("Revision:", REVISION)
print("Layers:", N_LAYERS)
print("Hidden dimension:", D_MODEL)
print("Vocabulary size:", D_VOCAB)
print("EOS token IDs:", EOS_IDS)
print("Number of hooks:", len(HOOK_NAMES))
print("Precision:", DTYPE)
print("Model loaded successfully.")

# RECORD INTERNAL COMPUTATION
@torch.inference_mode()
def record_computation(prompt, max_new_tokens):

    # Tokenize prompt

    prompt_ids = tokenize_prompt(prompt)

    x = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=DEVICE
    )

    # Initialize KV cache

    kv_cache = HookedTransformerKeyValueCache.init_cache(
        model.cfg,
        device=DEVICE,
        batch_size=1
    )

    # Recording buffers

    residual_records = []
    logits_records = []
    generated_ids = []

    stop_reason = "max_new_tokens"

    # Autoregressive generation

    for step in range(max_new_tokens):

        # Forward pass

        logits, cache = model.run_with_cache(
            x,
            names_filter=HOOK_NAMES,
            return_cache_object=False,
            prepend_bos=False,
            past_kv_cache=kv_cache
        )

        # Record residual stream

        residual = torch.stack([
            cache[name][0]
            for name in HOOK_NAMES
        ]).cpu()

        residual_records.append(residual)

        # Record output logits

        next_logits = logits[0, -1]

        logits_records.append(
            next_logits.cpu()
        )

        # Greedy decoding

        next_token = int(
            torch.argmax(next_logits).item()
        )

        generated_ids.append(next_token)

        # Release temporary GPU tensors

        del cache, logits, next_logits

        # Check stopping condition

        if next_token in EOS_IDS:
            stop_reason = "eos"
            break

        # Prepare next input token

        x = torch.tensor(
            [[next_token]],
            dtype=torch.long,
            device=DEVICE
        )

    # Combine recorded tensors

    residual = torch.cat(
        residual_records,
        dim=1
    )

    logits = torch.stack(
        logits_records,
        dim=0
    )

    # Number of tokens

    N = len(prompt_ids)
    T = len(generated_ids)

    # Validate recorded dimensions

    assert residual.shape == (
        N_LAYERS,
        N + T - 1,
        D_MODEL
    )

    assert logits.shape == (
        T,
        D_VOCAB
    )

    # Validate numerical values

    assert torch.isfinite(residual).all()
    assert torch.isfinite(logits).all()

    # Decode generated tokens

    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    # Return recording results

    return {
        "residual": residual,
        "logits": logits,

        "prompt_ids": torch.tensor(
            prompt_ids,
            dtype=torch.long
        ),

        "generated_ids": torch.tensor(
            generated_ids,
            dtype=torch.long
        ),

        "text": generated_text,

        "stop_reason": stop_reason,

        "n_prompt_tokens": N,
        "n_generated_tokens": T
    }


# LOAD DATASET

with DATASET_PATH.open("r", encoding="utf-8") as f:
    questions = [
        json.loads(line)
        for line in f
        if line.strip()
    ]


# VALIDATE DATASET

assert len(questions) == 200
assert len({q["id"] for q in questions}) == 200

print("Total questions:", len(questions))


# SELECT QUESTIONS

if QUESTION_LIMIT is not None:
    questions = questions[:QUESTION_LIMIT]


# IMPORT LIBRARY VERSION INFORMATION

from importlib.metadata import version


# EXPERIMENT CONFIGURATION

total_experiments = len(questions) * len(STRATEGIES)
experiment_counter = 0

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

print("Total experiments:", total_experiments)


# RUN EXPERIMENTS

for question in questions:

    question_id = question["id"]
    question_text = question["question"]

    for strategy, max_new_tokens in STRATEGIES.items():

        experiment_counter += 1

        # Construct prompt

        prompt = PROMPTS[strategy].format(
            question=question_text
        )

        # Prepare output directory

        output_dir = OUTPUT_PATH / strategy
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{question_id}.pt"

        # Experiment metadata

        metadata = {
            "model": MODEL_NAME,
            "revision": REVISION,

            "question": question,
            "strategy": strategy,

            "system_prompt": SYSTEM_PROMPT,
            "prompt": prompt,
            "chat_template": tokenizer.chat_template,

            "temperature": 0.0,
            "do_sample": False,
            "top_k": 0,
            "top_p": 1.0,

            "decoding": "greedy",
            "max_new_tokens": max_new_tokens,
            "eos_ids": EOS_IDS,

            "dtype": str(DTYPE),
            "seed": SEED,
            "kv_cache": True,

            "device": DEVICE,
            "gpu": GPU_NAME,
            "gpu_memory_gib": GPU_MEMORY,
            "cpu_threads": CPU_THREADS,

            "deterministic": True,

            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "transformers_version": version("transformers"),
            "transformer_lens_version": version(
                "transformer-lens"
            ),

            "hook_names": HOOK_NAMES
        }

        # Resume interrupted experiments

        if output_file.exists():

            existing = torch.load(
                output_file,
                map_location="cpu",
                weights_only=True
            )

            if existing["metadata"] != metadata:
                raise RuntimeError(
                    f"Metadata mismatch: {output_file}"
                )

            del existing

            print(
                f"[{experiment_counter}/{total_experiments}] "
                f"SKIP {question_id} - {strategy}"
            )

            continue

        # Display experiment information

        print(
            f"[{experiment_counter}/{total_experiments}] "
            f"RECORDING {question_id} - {strategy}"
        )

        # Record internal computation

        result = record_computation(
            prompt,
            max_new_tokens
        )

        # Validate generation length

        assert (
            1 <= result["n_generated_tokens"]
            <= max_new_tokens
        )

        # Attach metadata

        result["metadata"] = metadata

        # Save recording results

        temporary_file = output_file.with_suffix(".tmp")

        torch.save(result, temporary_file)

        temporary_file.replace(output_file)

        # Display recording results

        print("Question ID:", question_id)
        print("Strategy:", strategy)

        print("Prompt tokens:", result["n_prompt_tokens"])
        print("Generated tokens:", result["n_generated_tokens"])

        print("Residual shape:", result["residual"].shape)
        print("Residual dtype:", result["residual"].dtype)

        print("Logits shape:", result["logits"].shape)
        print("Logits dtype:", result["logits"].dtype)

        print("Stop reason:", result["stop_reason"])

        print("Generated text:")
        print(result["text"])

        print("Saved:", output_file)
        print("-" * 60)

        # Release recording buffers

        del result


print("All experiments completed.")
