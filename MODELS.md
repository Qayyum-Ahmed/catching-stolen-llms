# Models

## Downloaded from Hugging Face

The configs load these by ID; a fresh machine downloads them automatically on first use.
We used ungated mirrors for the two gated models (identical weights); the original IDs are listed too.

| Role | Model | Hugging Face ID (as in `configs/`) | Original |
|---|---|---|---|
| Target model | Llama-3.2-1B-Instruct | [`unsloth/Llama-3.2-1B-Instruct`](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct) | [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) |
| Weight-derived surrogate | Llama-3.2-1B, abliterated (refusal direction removed) | [`sbussiso/Llama-3.2-1B-Instruct-abliterated`](https://huggingface.co/sbussiso/Llama-3.2-1B-Instruct-abliterated) | |
| Weight-derived surrogate | Llama-3.2-1B, ChatQA fine-tune (SFT) | [`DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B`](https://huggingface.co/DoeyLLM/OneLLM-Doey-ChatQA-V1-Llama-3.2-1B) | |
| Weight-derived surrogate | Llama-3.2-1B, GRPO fine-tune (RL) | [`wisent-ai/llama-3.2-1b-free-chat-pd-grpo`](https://huggingface.co/wisent-ai/llama-3.2-1b-free-chat-pd-grpo) | |
| Independent model, reference | Gemma-3-1B-it | [`unsloth/gemma-3-1b-it`](https://huggingface.co/unsloth/gemma-3-1b-it) | [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it) |
| Independent model, reference | Qwen2.5-1.5B-Instruct | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | |
| Independent model, reference | Qwen2.5-0.5B-Instruct | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | |
| Independent model, reference | SmolLM2-1.7B-Instruct | [`HuggingFaceTB/SmolLM2-1.7B-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | |
| Independent model, reference | OLMo-2-1B-Instruct | [`allenai/OLMo-2-0425-1B-Instruct`](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | |
| Answer embedder | multilingual-e5-large-instruct | [`intfloat/multilingual-e5-large-instruct`](https://huggingface.co/intfloat/multilingual-e5-large-instruct) | |

The **reference models** are the target model plus the five independent base models; the verdict for a
session is the reference whose fingerprint is nearest. The four rewriting models used for output
rewriting are Gemma-3-1B, Qwen2.5-1.5B, SmolLM2-1.7B and OLMo-2-1B from this table.

The pretrained LLMmap fingerprint network and its 52-LLM dataset come with the LLMmap repository
([`pasquini-dario/LLMmap`](https://github.com/pasquini-dario/LLMmap) at commit `f661d55`), fetched by `setup.sh`.

## Built by us (not uploaded, rebuilt from configs)

Each model is one LoRA fine-tune (r = 16, alpha = 32, 2 epochs, lr 2e-4; see `configs/attacks_v2.yaml`)
of the base model on the teacher model's answers to LLMmap's 8 probe queries (train pool of prompt
configurations). The teacher answers (Llama-3.2-1B, Gemma-3-1B, Qwen2.5-1.5B) are included in
`runs/attacks_llama32_1b_v1/teacher_data/`, so the models can be rebuilt exactly as configured.

| Code name | Kind (report term) | Built from | Learns the answers of | Fold | Built by |
|---|---|---|---|---|---|
| `llama-1b-evade-gemma` | evasion | Llama-3.2-1B (target) | Gemma-3-1B | A | `attack.py` (`configs/attacks_llama32_1b.yaml`) |
| `llama-1b-grpo-evade-qwen` | evasion | GRPO surrogate | Qwen2.5-1.5B | A | `attack.py` (`configs/attacks_v2.yaml`) |
| `llama-1b-abliterated-evade-gemma` | evasion | abliterated surrogate | Gemma-3-1B | B | `attack.py` (`configs/attacks_llama32_1b.yaml`) |
| `llama-1b-chatqa-evade-gemma` | evasion | ChatQA surrogate | Gemma-3-1B | B | `attack.py` (`configs/attacks_v2.yaml`) |
| `llama-1b-evade-qwen` | evasion | Llama-3.2-1B (target) | Qwen2.5-1.5B | B | `attack.py` (`configs/attacks_v2.yaml`) |
| `qwen2.5-1.5b-forge-llama` | look-alike | Qwen2.5-1.5B | Llama-3.2-1B | A | `attack.py` (`configs/attacks_llama32_1b.yaml`) |
| `qwen2.5-0.5b-forge-llama` | look-alike | Qwen2.5-0.5B | Llama-3.2-1B | A | `attack.py` (`configs/attacks_v2.yaml`) |
| `gemma-3-1b-forge-llama` | look-alike | Gemma-3-1B | Llama-3.2-1B | A | `attack.py` (`configs/attacks_v2.yaml`) |
| `smollm2-1.7b-forge-llama` | look-alike | SmolLM2-1.7B | Llama-3.2-1B | B | `attack.py` (`configs/attacks_llama32_1b.yaml`) |
| `olmo-2-1b-forge-llama` | look-alike | OLMo-2-1B | Llama-3.2-1B | B | `attack.py` (`configs/attacks_v2.yaml`) |
| `gp-<attack>` (4 models) | GhostPrint selection | the attack model | best-of-8 picks scored by vanilla LLMmap | | `published.py gp-*` (`configs/published_attacks.yaml`) |
| `agp-<attack>` (4 models) | adaptive GhostPrint, 1 round | the attack model | best-of-8 picks scored by a hardened network | | `published.py gp-*` (`configs/published_v2.yaml`) |
| `agp3-<attack>` (2 models, rounds 2-3) | adaptive GhostPrint, 3 rounds | previous round | as above | | `published.py gp-* --round r` (`configs/published_v3.yaml`) |

Licences: each built model inherits the licence of the model it was fine-tuned from (Llama 3.2
Community License, Gemma Terms of Use, Apache-2.0 for Qwen2.5 / SmolLM2 / OLMo-2).
