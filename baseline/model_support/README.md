# BERT and GPT model integration sources

This directory collects the model preparation tools for
BERT-base, GPT-2, and GPT-2-Large alongside the baseline materials.

| File | Purpose |
| --- | --- |
| `utils/build_bert_engine.py` | Export BERT-base and build an FP16 TensorRT engine with batch sizes 1–8 and sequence length 128. |
| `utils/export_gpt2_next_token.py` | Export GPT-2 or GPT-2-Large as a next-token ONNX model, produce its decode table, and generate a sample request using the model tokenizer. |

The GPT exporter selects the model with `--model` (`openai-community/gpt2` or
`openai-community/gpt2-large`). Its other required arguments are `--onnx` and
`--decode-table`. The generated report includes `wire_input` and the reference
next token. The runtime loads the corresponding decode table through
`GAZSI_GPT2_DECODE_TABLE`.

The GPU input preparation and response formatting code is in [gpu_pipeline.cu](../../inference/gpu_pipeline.cu). The model runtime is in [tensorrt.cu](../../inference/tensorrt.cu).

The experimental settings and published measurements are documented in
[REPRODUCIBILITY.md](../../REPRODUCIBILITY.md) and the
[evaluation data supplement](../../data/evaluation/README.md).
