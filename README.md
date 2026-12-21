# Medical Mistral-7B Alignment with DPO & DeepSpeed ZeRO-2

Direct Preference Optimization (DPO) fine-tuning pipeline for **Mistral-7B** on medical preference data, optimized for dual-GPU (`2× T4`) environments using **DeepSpeed ZeRO-2**, **PEFT/LoRA**, **TRL**, and **Weights & Biases (W&B)** experiment tracking.

This project studies preference training on medical text. Training metrics alone cannot establish clinical accuracy.

## Overview

Aligning 7B-scale language models with DPO typically requires substantial GPU memory because both the policy and reference models must be evaluated during optimization. This repository demonstrates a memory-efficient distributed training setup using:

- **Base Model:** Mistral-7B
- **Alignment Method:** Direct Preference Optimization (DPO) via `trl`
- **Parameter Efficiency:** LoRA / QLoRA (`peft` + `bitsandbytes`)
- **Distributed Backend:** DeepSpeed ZeRO Stage 2 (`accelerate` + `deepspeed`) on `2× NVIDIA T4` GPUs
- **Observability & Evaluation:** Full training/validation metric extraction and visualization via Weights & Biases (`wandb`, `matplotlib`, `seaborn`)

## Repository Contents

- `dpo-mistal7b-med-deepspeed-zero2-wandb.ipynb` — End-to-end notebook covering environment setup, distributed DPO training with DeepSpeed ZeRO-2, and post-training W&B metric analysis and plotting.

## Requirements

- Python 3.10+
- 2× NVIDIA GPUs (tested on 2× T4 16GB)
- Key libraries: `torch`, `transformers`, `datasets`, `trl`, `peft`, `accelerate`, `deepspeed`, `bitsandbytes`, `wandb`, `pandas`, `matplotlib`, `seaborn`

## Usage

1. Open `dpo-mistal7b-med-deepspeed-zero2-wandb.ipynb` in Kaggle, Google Colab, or a multi-GPU Jupyter environment.
2. Configure your Hugging Face and Weights & Biases credentials as environment variables (`HF_TOKEN`, `WANDB_API_KEY`).
3. Run the training cell to launch distributed DPO fine-tuning with DeepSpeed ZeRO-2, followed by the analysis cell to export and plot training metrics.

## Related Work

- [DPO Distributed Training Benchmark (Standard vs. FSDP vs. DeepSpeed)](https://github.com/amirhoseinnaderali-pixel/DPO-Training-Benchmark-Performance-Comparison-of-Distributed-Training-Methods-for-LLMs)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
