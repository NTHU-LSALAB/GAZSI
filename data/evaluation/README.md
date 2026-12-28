# Evaluation measurements

The study folders below contain the updated GAZSI measurements. Each folder includes one CSV of processed observations and one CSV of group statistics. For the earlier evaluation, see the [original measurements](#earlier-evaluation) at the end of this page. The two evaluations use different software versions and should be analyzed separately.

## Finding a result

| Study | Measurements | Runs | Summary |
| --- | --- | --- | --- |
| [main](main/) | BERT-base, host pipelining, dispatch policies and ablations | [CSV](main/run_measurements.csv) | [CSV](main/summary_ci95.csv) |
| [xlio](xlio/) | Host-side network acceleration | [CSV](xlio/run_measurements.csv) | [CSV](xlio/summary_ci95.csv) |
| [models](models/) | GPT-2, GPT-2-Large and Qwen2.5-1.5B | [CSV](models/run_measurements.csv) | [CSV](models/summary_ci95.csv) |
| [qwen3b](qwen3b/) | Qwen2.5-3B | [CSV](qwen3b/run_measurements.csv) | [CSV](qwen3b/summary_ci95.csv) |
| [builds](builds/) | Additional BERT-base consistency checks | [CSV](builds/run_measurements.csv) | [CSV](builds/summary_ci95.csv) |
| [pcie](pcie/) | PCIe traffic and throughput | [CSV](pcie/run_measurements.csv) | [CSV](pcie/summary_ci95.csv) |
| [packet-io](packet-io/) | Packet handling with and without inference | [CSV](packet-io/run_measurements.csv) | [CSV](packet-io/summary_ci95.csv) |
| [nsprobe](nsprobe/) | Tensor copies and kernel profiling | [CSV](nsprobe/run_measurements.csv) | [CSV](nsprobe/summary_ci95.csv) |
| [stage](stage/) | Batch timing and receive-queue occupancy | [CSV](stage/run_measurements.csv) | [CSV](stage/summary_ci95.csv) |
| [trace](trace/) | Instrumented dispatch and batch waiting | [CSV](trace/run_measurements.csv) | [CSV](trace/summary_ci95.csv) |
| [nopause](nopause/) | Active reception with and without adaptive waiting | [CSV](nopause/run_measurements.csv) | [CSV](nopause/summary_ci95.csv) |
| [budget](budget/) | Fixed batches with a 100 ms waiting budget | [CSV](budget/run_measurements.csv) | [CSV](budget/summary_ci95.csv) |
| [payload](payload/) | Sensitivity to input length | [CSV](payload/run_measurements.csv) | [CSV](payload/summary_ci95.csv) |
| [burst](burst/) | Response times under two burst loads | [CSV](burst/run_measurements.csv) | [CSV](burst/summary_ci95.csv) |
| [post](post/) | HTTP GET and JSON POST | [CSV](post/run_measurements.csv) | [CSV](post/summary_ci95.csv) |

The tables contain 5,208 numeric observations and 1,854 metric summaries. A run usually contributes several metrics. The count of observations is therefore larger than the number of runs.

### Comparing response times

Use `mean_ms` for both services at the same model and concurrency. Compute the percentage reduction as `100 * (1 - mean_gazsi / mean_baseline)` before rounding.

- **BERT-base with host pipelining.** In [main](main/), select `series=pipeline` for both services. Compare GAZSI with `policy=adaptive` against the host with `policy=max8-pipe2`. This gives reductions of 35.1%, 31.2% and 15.9% at 2, 4 and 8 concurrent requests. Keep these measurements separate from the main sweep, which has no series field.
- **Decoder models.** In [models](models/) and [qwen3b](qwen3b/), compare GAZSI with `policy=adaptive` against the host with `policy=max8`. Each request predicts one token. The host immediately submits up to eight ready requests. Triton uses its own tensor interface and serves as a separate reference.
- **Qwen2.5 at 32 concurrent requests.** For both models, GAZSI ignores retransmissions of requests still in progress. The extra Qwen2.5-1.5B runs at 16 concurrent requests marked `series=consistency` repeat the comparison with this check enabled. For both services, mean response time and throughput differed by less than 0.1% from the original measurements at 16. Use the rows without a series field for Figure 14. We excluded a preliminary Qwen2.5-1.5B run at 32 because retransmissions led to repeated inference.
- **Single-request batches.** We repeated the Qwen2.5-1.5B control with GAZSI restricted to one request per batch at concurrency 16. The previous three runs included repeated inference after TCP retransmission. The corrected runs replace those observations and are separate from the adaptive dispatch results in the model comparison.
- **Consistency checks.** The [additional BERT-base runs](builds/) check the consistency of the measurements. The primary results use the [main series](main/).

## Interpreting the tables

The measurement files record `study`, `system`, `model`, `condition`, `run`, `metric`, `unit` and `value`. To reproduce a summary, group by study, system, model, the complete condition string, metric and unit. The run number identifies a repetition within that group. The condition string contains key-value pairs separated by semicolons. Missing metrics have no measurement row.

### Workloads and policies

- In the steady-load tests, each connection has one request outstanding. Each measured interval lasts 15 seconds after a 5-second warm-up. The client measures response time from issuing a request to receiving the complete response. Throughput counts completed requests per second. The latency percentiles are calculated within each run.
- `adaptive` uses the GAZSI dispatch rule. `max8` immediately submits up to eight ready requests for GAZSI, the host Baseline and the XLIO host. Triton uses dynamic batching with a limit of eight. `max8-pipe2` uses the pipelined host with two batches in flight at most, each with up to eight requests. `batch1` submits one request at a time. `batch1-nograph` also disables CUDA Graphs.
- The host policy `max8-2ms` waits up to 2 ms for eight requests. The fixed GAZSI policies specify a target of four or eight and one waiting budget per batch. The [budget](budget/) study uses 100 ms. The corresponding fixed policies in [main](main/) use 2 ms.
- To isolate tensor placement and packet reception, compare `staging-max8` and `paused-max8-sameq` separately to GAZSI with `policy=max8` in the main sweep. The former stages tensors in host memory. The latter pauses packet processing for the full batch with the same queue count.
- `avg_batch` is the mean number of requests per model invocation. For `server_cpu_pct`, 100% means one fully occupied CPU core. The payload sweep counts input text bytes without HTTP framing. The POST study uses the same text for GET and JSON POST, with immediate batching for both services.

### Measurements with a different sampling unit

- **Bursts.** Each 60-second run has two bursts at a peak concurrency of 32 or 64, with a base concurrency of four. Each phase retains its run number. The first three phases are before, burst and after. The second burst and recovery are labeled burst2 and after2. Each phase median pools completed requests over the first five two-second windows of a base phase or all four windows of a burst. The two bursts in one run count as one repetition at each phase.
- **Dispatch.** Each trace summarizes one instrumented run. The waiting-batch median excludes batches that did not wait and is absent when none waited. The all-batch P50 and P99 include zero waits. The early preparation percentage counts batches prepared ahead of time. The [nopause](nopause/) comparison keeps reception active and disables early preparation for both policies.
- **Traffic.** PCIe RX and TX use the GPU perspective. For each run, divide 1,000 times the mean MB/s by requests/s to obtain decimal KB per request. In [packet-io](packet-io/), the packet-only control returns a fixed response without inference. BERT-base identifies the request workload. The memory activity percentage measures the fraction of sampled time spent reading or writing GPU memory. The monitor can round low activity to zero.
- **Profiling.** The copy counts cover host-to-device and device-to-host tensor copies per request. They exclude network traffic. In each kernel profiling round, all three packet-processing modes share one isolated reference. The percentage increase compares mean model-kernel execution time with that reference. Network overlap measures the fraction of model-kernel execution time that also contains packet processing. Active reception runs throughout inference, yielding resumes before inference ends, and paused reception resumes after the batch.
- **Stages.** Stage timings are internal intervals with early preparation disabled. For a stage's share across runs, sum the products of its mean duration and batch count, then divide by the corresponding sum for the whole batch. Backlog estimates are per receive queue at resumption. Six entries marked `scope=pooled` give median values over two runs. Each is one aggregate, separate from the per-run medians.

### Statistics

For each group, `n` counts observations of that metric across runs. The summary gives the arithmetic mean and the sample standard deviation with divisor `n - 1`. The standard deviation is blank when there is one observation. For three or more independent runs, the pointwise 95% confidence interval for the mean is

```text
mean +/- t(0.975, n - 1) * sample_sd / sqrt(n)
```

The two confidence limits are blank for smaller groups. The intervals use the same Student's t critical values as the earlier evaluation and assume independent, approximately normal observations. Within-run percentiles and burst medians are summarized across runs. Individual requests, batches and kernels do not add repetitions. Twelve attempts flagged for unrelated host activity were repeated under the same conditions and run numbers. Only the accepted repetitions contribute to the summaries.

## Earlier evaluation

The two CSV files directly in this directory retain the original measurements. The following notes apply only to these earlier files.

These processed measurements cover the repeated experiments listed below.
They were extracted from the recorded benchmark outputs and profiler summaries;
no new benchmark runs were performed to produce this supplement.

### Files

- [`run_measurements.csv`](run_measurements.csv): 383 metric observations,
  retaining the experiment, system, model, condition, run or profile number,
  metric, unit, and measured value. One run can contribute several metrics.
- [`summary_ci95.csv`](summary_ci95.csv): 77 summaries containing the repetition
  count, arithmetic mean, sample standard deviation, and lower and upper limits
  of the 95% confidence interval for the mean.
- [`REPRODUCIBILITY.md`](../../REPRODUCIBILITY.md): platform and execution settings.

### Experiment coverage

| `study` | Systems and conditions | Original section | Repetitions per condition |
| --- | --- | --- | --- |
| `primary_concurrency` | GAZSI and Baseline, BERT-base, concurrency 1, 2, 4, 8, 16, 32 | Section 4.2, primary comparison | 5 runs |
| `model_comparison` | GAZSI and Baseline, BERT-base, GPT-2, GPT-2-Large, concurrency 16 | Section 4.6 | 5 runs |
| `model_comparison` | Triton, BERT-base and GPT-2, concurrency 16 | Section 4.6, separate serving reference | 5 runs |
| `serving_reference` | Triton, BERT-base, concurrency 1, 2, 4, 8, 16, 32 | Sections 4.2 and 4.5.2 | 5 runs |
| `burst_reference` | Triton, BERT-base, schedules 4/32/4 and 4/64/4, with each phase summarized separately | Section 4.5.3 | 5 runs |
| `shared_gpu_model_kernel` | GAZSI, BERT-base, concurrency 8, four receive queues, batch one | Section 4.3, model-kernel comparison | 3 profile comparisons |

Triton is a separate serving reference with a different request representation.
Its observations are grouped separately from those for GAZSI and Baseline.
The primary concurrency experiment and the model comparison also retain separate
study identifiers, even when their model and concurrency are the same.

Results based on one recorded run or trace are outside this supplement's coverage.
Samples within a trace and individual kernel invocations are not counted as
independent experimental repetitions.

### Columns and units

Both tables identify a group by `study`, `system`, `model`, `condition`, `metric`,
and `unit`. Group by all six columns when reproducing the summaries.

In `run_measurements.csv`, `run` identifies the repeated run or profile
comparison within that group, and `value` is its observation. Burst phases from
the same run retain the same run identifier; they are summarized separately.

In `summary_ci95.csv`, `n` is the number of repetitions, `mean` is the arithmetic
mean, `sample_sd` uses the denominator `n - 1`, and `ci95_low` and `ci95_high` are
the lower and upper confidence limits.

| `metric` | Meaning | Unit |
| --- | --- | --- |
| `throughput` | Completed requests per second in one run | requests/s |
| `mean_ms` | Mean client response time in one run | ms |
| `run_p50_ms`, `run_p90_ms`, `run_p99_ms` | A run's response-time percentile | ms |
| `run_median_ms` | A burst phase's median response time in one run | ms |
| `model_kernel_increase` | Weighted mean model-kernel time increase with network processing on the same GPU | percent |

For the percentile and burst metrics, the confidence interval estimates the mean
of the per-run percentile or phase-median values. It does not estimate a
percentile from pooled request latencies. For `model_kernel_increase`, mean and
confidence limits are expressed in percent; standard deviation and interval
half-width are measured in percentage points. Those profile comparisons use the
recorded summaries rounded to six decimal places.

### Reproducing the confidence intervals

For each group, calculate the arithmetic mean and sample standard deviation of
its observations. The nominal 95% confidence interval for the mean is

```text
mean +/- t(0.975, n - 1) * sample_sd / sqrt(n)
```

The Student's t critical values used in the table are 2.7764451051977987 for
`n = 5` and 4.302652729696142 for `n = 3`. The calculation follows the
[NIST definition of confidence limits for a mean](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm).
It assumes independent, approximately normally distributed observations.
With three or five repetitions, those assumptions cannot be established reliably
from these samples alone. The individual observations are retained for inspection.
The intervals are pointwise, without adjustment for multiple comparisons.

The figures retain their stated error-bar definition of one sample standard
deviation. Confidence limits are reported separately in `summary_ci95.csv`.
