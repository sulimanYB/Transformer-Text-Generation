# Transformer-Based Text Generation

## Overview

This project investigates autoregressive text generation using a pretrained GPT-2 Transformer model. Six decoding strategies are compared to evaluate their influence on lexical diversity, text repetition, perplexity and computational performance.

The objective is to identify the strengths, limitations and trade-offs associated with different decoding strategies through controlled experiments and quantitative and qualitative analysis.

## Objectives

- Implement text generation using a pretrained decoder-only Transformer.
- Compare deterministic and stochastic decoding strategies.
- Evaluate lexical diversity, repetition and perplexity.
- Measure generation latency and throughput.
- Analyse the trade-offs between different text generation strategies.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- NVIDIA CUDA

## Model

The pretrained GPT-2 base model is used for autoregressive text generation without additional training or fine-tuning.

| Model property | Value |
|---|---|
| Model | GPT-2 |
| Architecture | Decoder-only Transformer |
| Parameters | 124.44 million |
| Transformer layers | 12 |
| Attention heads | 12 |
| Hidden dimension | 768 |
| Vocabulary size | 50,257 |
| Maximum context length | 1,024 tokens |

Pretrained model: [GPT-2 on Hugging Face](https://huggingface.co/openai-community/gpt2)

## Experimental Methodology

Ten input prompts spanning five domains are used for text generation:

- Science and technology
- Healthcare
- Business
- General knowledge
- Creative writing

Each prompt is evaluated using six decoding strategies, producing a total of 60 text continuations.

A maximum of 100 newly generated tokens and a fixed random seed of 42 are used to maintain consistent experimental conditions.

### Decoding Strategies

| Strategy | Number of beams | Temperature | Top-k | Top-p |
|---|---:|---:|---:|---:|
| Greedy | 1 | — | — | — |
| Beam Search | 5 | — | — | — |
| Temperature | 1 | 0.7 | Disabled | Disabled |
| Top-k | 1 | 1.0 | 50 | Disabled |
| Top-p | 1 | 1.0 | Disabled | 0.9 |
| Combined Sampling | 1 | 0.7 | 50 | 0.9 |

Greedy decoding serves as the deterministic baseline. The sampling parameters represent selected experimental configurations rather than optimised hyperparameters.

## Evaluation Metrics

| Metric | Description |
|---|---|
| Distinct-1 | Proportion of unique words |
| Distinct-2 | Proportion of unique consecutive word pairs |
| Bigram Repetition Rate | Proportion of repeated bigrams |
| Perplexity | Predictability of generated tokens according to GPT-2 |
| Generation Latency | Time required to generate a text continuation |
| Generation Throughput | Number of tokens generated per second |

Perplexity is calculated using the original prompt as context, with only the generated continuation contributing to the loss calculation.

## Results

### Lexical Diversity, Repetition and Perplexity

| Strategy | Distinct-1 ↑ | Distinct-2 ↑ | Repetition ↓ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| Greedy | 0.4171 | 0.5428 | 0.4572 | 2.6594 |
| Beam Search | 0.2836 | 0.3511 | 0.6489 | **1.7904** |
| Temperature | 0.6590 | 0.9046 | 0.0954 | 8.0816 |
| Top-k | 0.7533 | 0.9771 | 0.0229 | 12.5414 |
| Top-p | **0.7892** | **0.9793** | **0.0207** | 18.7380 |
| Combined Sampling | 0.5677 | 0.8015 | 0.1985 | 4.8136 |

### Computational Performance

| Strategy | Generated Tokens | Latency (s) ↓ | Tokens/s ↑ |
|---|---:|---:|---:|
| Greedy | 100.0 | 0.8022 | 126.48 |
| Beam Search | 100.0 | 0.8724 | 114.74 |
| Temperature | 98.6 | 0.7679 | **128.84** |
| Top-k | 93.4 | **0.7588** | 123.06 |
| Top-p | 97.7 | 0.7848 | 125.13 |
| Combined Sampling | 100.0 | 0.8380 | 119.47 |

All reported values represent means across ten input prompts.

### Evaluation Visualisation

![Text Generation Evaluation](images/generation_evaluation.png)

*Comparison of lexical diversity, perplexity, generation latency and generation throughput across six decoding strategies.*

## Key Findings

- **Top-p sampling** achieved the highest lexical diversity, with Distinct-1 and Distinct-2 scores of 0.7892 and 0.9793, respectively.
- **Top-p sampling reduced bigram repetition by 95.5%** relative to greedy decoding.
- **Beam search** achieved the lowest perplexity (1.7904) but exhibited the highest bigram repetition rate (64.89%).
- **Temperature sampling** achieved the highest generation throughput at 128.84 tokens per second.
- **Top-k sampling** achieved the lowest mean generation latency of 0.7588 seconds.
- **Combined sampling** provided intermediate results across lexical diversity, repetition and perplexity.

The results demonstrate a clear trade-off between lexical diversity and model-based predictability. Low perplexity does not necessarily indicate superior generated text, particularly when the generated sequences are highly repetitive.

## Project Structure

```
Transformer-Text-Generation/
│
├── notebooks/
│   ├── 01_text_generation.ipynb
│   └── 02_generation_evaluation.ipynb
│
├── results/
│   ├── text_generation_results.csv
│   ├── generation_evaluation.csv
│   └── evaluation_summary.csv
│
├── images/
│   └── generation_evaluation.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/sulimanYB/Transformer-Text-Generation.git
cd Transformer-Text-Generation
```

Create and activate a Conda environment:

```bash
conda create -n transformer-text-generation python=3.11 -y
conda activate transformer-text-generation
```

Install the dependencies:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Usage

Run the notebooks in the following order:

1. [01_text_generation.ipynb](notebooks/01_text_generation.ipynb) — Load the pretrained model, configure decoding strategies, generate text and record computational performance.
2. [02_generation_evaluation.ipynb](notebooks/02_generation_evaluation.ipynb) — Calculate evaluation metrics, compare decoding strategies, visualise results and interpret findings.

The pretrained model and tokenizer are downloaded automatically from Hugging Face during the first execution.

GPU acceleration is supported when CUDA is available.

## Conclusion

This project demonstrates the practical implementation and evaluation of Transformer-based text generation using pretrained language models.

Stochastic sampling substantially improved lexical diversity and reduced repetition compared with deterministic decoding. However, these improvements were accompanied by higher perplexity.

The findings highlight the importance of selecting decoding strategies according to application-specific requirements rather than relying on a single evaluation metric.

The results represent a controlled comparative study using a single pretrained model, ten input prompts and a fixed random seed.
