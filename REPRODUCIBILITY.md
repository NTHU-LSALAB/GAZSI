# Reproducing the GAZSI evaluation

Build the GPU service and host programs as described in the [README](README.md). Choose the workload and dispatch settings below, then compare the results with the [measurements](data/evaluation/README.md).

## Service and Baseline

Use the same FP16 TensorRT engine for a given model on both services. The input length is 128 tokens with a dynamic batch dimension from 1 through 8. Choose the GPU and NIC through local settings. Run each service separately. Start each configuration in a clean environment so that unused dispatch settings are unset.

~~~sh
export GAZSI_WAIT_RULE=best GAZSI_BATCH_OVERLAP=1 GAZSI_SPIN_WAIT=0
export GAZSI_SLICED_IO=1 GAZSI_QUIESCE_DATAPLANE=0
./build-service/build/gpu_packet_processing/GAZSI -g "$GPU_PCI" -n "$NIC_PCI" -q 2 -s -e "$ENGINE"
~~~

On the host, use the optimized path with pinned buffers, asynchronous transfers and CUDA Graphs. The second command is the separate BERT-base experiment with a pipeline depth of two.

~~~sh
./build-host/baseline_trt -O -e "$ENGINE" -p "$SERVICE_PORT" --max-batch 8 --batch-wait-us 0
./build-host/baseline_pipelined -O -e "$ENGINE" -p "$SERVICE_PORT" --max-batch 8 --batch-wait-us 0 --pipeline 2
~~~

For the single-request host use --max-batch 1 with no wait. For the waiting host use --max-batch 8 --batch-wait-us 2000. The optional XLIO comparison uses the batching host with the epoll compatibility library built from baseline/epoll_pwait2.c loaded ahead of XLIO.

| GAZSI setting | Overrides to the above environment |
|---|---|
| Adaptive dispatch | Leave the fixed target unset. |
| Immediate dispatch | GAZSI_FIXED_BATCH=8 and GAZSI_FIXED_MAX_WAIT_US=0 |
| One request | GAZSI_FIXED_BATCH=1 and GAZSI_FIXED_MAX_WAIT_US=0 |
| Fixed size 4 or 8 | GAZSI_FIXED_BATCH=4 or 8 and GAZSI_FIXED_MAX_WAIT_US=2000 |
| Separate long-budget check | Change the fixed-size budget to 100000 microseconds. |
| Tensor staging | Add GAZSI_HOST_STAGING=1 to immediate dispatch. |
| Pause packet processing through inference | Set GAZSI_SLICED_IO=0 and GAZSI_QUIESCE_DATAPLANE=1 with immediate dispatch. Keep two receive queues for the ablation. |
| Waiting rule only | For both adaptive and immediate dispatch, set GAZSI_NETWORK_LEAD_US=-1 and GAZSI_BATCH_OVERLAP=0. |
| Instrumented trace | Add GAZSI_BATCH_TRACE=1 to the specified policy in a separate run. |

For the fixed targets in the original Figure 9, the initial collection is capped at the target. Fixed-1 takes one request and dispatches immediately. The original Figure 9 used four receive queues and paused packet processing throughout inference. The [original dispatch controls](https://github.com/NTHU-LSALAB/GAZSI/commit/ec3ec72ecca65821f33629e0bea9c5f72c8a4bd6) document the target and budget for that study. The revised comparison uses two receive queues and resumes reception before inference completes. The fixed wait budget applies to the entire batch. A fixed target can fill before its budget expires. The adaptive rule evaluates the expected benefit of a wait after collecting requests already available. A full next batch may be prepared early. Model execution remains serial across the two batches.

## Inputs and measurements

Use HTTP GET on /inference with the query parameter d. The BERT-base request uses **What+is+the+sentiment+of+this+review**. For the POST comparison use the same text with spaces and the JSON body **{"prompt":"What is the sentiment of this review"}** at /inference. Use immediate dispatch for both methods. The returned BERT-base response contains the token count and selected embedding samples.

For decoder models each request carries token identifiers and makes one next-token prediction. Set GAZSI_GPT2_DECODE_TABLE to the matching model's lookup table on both services. The table starts with the eight bytes GZGPT2D1, followed by a vocabulary count of 50257, the byte count, 50258 offsets and the concatenated decoded bytes. Counts and offsets use 32-bit little-endian unsigned integers. The bounded table covers the input and output identifiers of these requests.

| Model | Value of d | Expected next-token identifier |
|---|---|---|
| GPT-2 | ids:464,2068,7586,21831,18045,625,262,16931 | 11 |
| GPT-2-Large | ids:464,2068,7586,21831,18045,625,262,16931 | 3290 |
| Qwen2.5-1.5B | ids:785,3974,13876,38835,34208,916,279,15678 | 5562 |
| Qwen2.5-3B | ids:785,3974,13876,38835,34208,916,279,15678 | 5562 |

Check responses before timing. For steady load, use one outstanding request per connection, up to four client threads, five seconds of warm-up, a fifteen-second measurement and a five-second timeout. For the comparison of GAZSI with the batching host, use 1, 2, 4, 8 and 16 connections for all models and also 32 for BERT-base and both Qwen2.5 models. At high concurrency, check the number of requests processed by the model against the requests issued, including those still outstanding when the client stops. Restart the service for each run. Compare the two immediate-dispatch paths to control batching, then compare the complete service with the same host configuration. Use the matched pipeline runs for the pipelined-host comparison. Section 4 and Appendix A give the platform, repeat counts and additional workload schedules.

## Interpreting the measurements

Appendix A records the settings used for each workload. The current implementation incorporates adaptive dispatch, early preparation of full batches and recognition of repeated requests while the model is running.

Use the [main series](data/evaluation/main/) for the batching host and the separate pipeline series for the pipelined comparison. See the [data guide](data/evaluation/README.md) for the statistical unit and the uncertainty estimates. Verify the revised measurement files from the repository root.

~~~sh
sha256sum -c measurements.sha256
~~~
