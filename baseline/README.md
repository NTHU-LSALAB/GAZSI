# Host Baseline

The host processes HTTP requests with Linux TCP and a nonblocking event loop. It prepares input on the CPU, uses pinned buffers and asynchronous copies, and runs TensorRT on the same GPU as the corresponding GAZSI experiment. The optimized path uses CUDA Graphs.

Run the following command at the repository root after setting the toolkit and TensorRT paths described in the [build instructions](../README.md).

~~~sh
bash build-host.sh
~~~

For the main comparison, the host submits up to eight ready requests immediately. The separate pipelined comparison lets the host prepare the next batch during inference.

~~~sh
./build-host/baseline_trt -O -e "$ENGINE" -p "$SERVICE_PORT" --max-batch 8 --batch-wait-us 0
./build-host/baseline_pipelined -O -e "$ENGINE" -p "$SERVICE_PORT" --max-batch 8 --batch-wait-us 0 --pipeline 2
~~~

See the [evaluation guide](../REPRODUCIBILITY.md) for input formats and other settings. The [model preparation tools](model_support/README.md) export BERT and GPT inputs. The GAZSI integration code is in [inference](../inference/).
