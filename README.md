# GAZSI: A GPU-Accelerated Zero-Copy Socket Inference Framework

GAZSI serves ordinary HTTP clients on one GPU. Request and response data stay in GPU memory from reception through input preparation, inference and transmission. The host coordinates batches and launches model execution. When the next batch is full, GAZSI can prepare it while the current one runs.

- [Build and run the experiments](REPRODUCIBILITY.md)
- [Host Baseline](baseline/README.md)
- [Measurements and summary statistics](data/evaluation/README.md)

## Build

Use a Linux C/C++ toolchain, CUDA, TensorRT development libraries, Meson, Ninja and the DOCA applications build framework with GPUNetIO, DPDK and GPU support. Configure the toolkit for the target GPU. The SDK build must detect both the CUDA runtime and the driver and generate code for the target GPU architecture. Configure package searches through the toolchain and the standard pkg-config search path.

For the GPU service, set DOCA_APPLICATIONS to the SDK applications source tree containing VERSION, common, meson.build and meson_options.txt. Set TENSORRT_ROOT to the TensorRT development prefix with the platform-specific include and lib subdirectories used by meson.build. Set OUT to an unused directory to build in a different location. The build script uses an isolated SDK project and leaves the installed SDK unchanged.

For both host services set TRT_INCLUDE and TRT_LIB to the TensorRT header and library directories. Set CUDA_ROOT to the toolkit prefix. Make all required shared libraries available to the loader. The model engine, model weights, decode tables and third-party libraries are supplied separately.

~~~sh
bash build-service.sh
bash build-host.sh
make -C tests policy
make -C tests simulation
~~~

The policy tests run on a CPU. The simulation targets use CUDA headers and simulate device work on a CPU. They check batch formation, early preparation, request timing and response contents. These checks do not measure service performance.

Run the GPU pipeline, slot ownership, retransmission, stage timing and TCP header checks with `make -C tests device`. These checks also require a CUDA-capable GPU and DPDK headers.

To compare batched and individual outputs, run `make -C tests outputtest ENGINE="$ENGINE"` with the BERT-base TensorRT engine. Set TENSORRT_ROOT as above and make the TensorRT shared libraries available to the loader.

## Using the service

Supply local device identifiers and an engine file in the environment. For the dispatch and batching settings, see the [evaluation guide](REPRODUCIBILITY.md).

~~~sh
./build-service/build/gpu_packet_processing/GAZSI -g "$GPU_PCI" -n "$NIC_PCI" -q 2 -s -e "$ENGINE"
~~~

The inference endpoint accepts GET requests with a query parameter named d, or POST requests containing plain text or a JSON prompt. Each request invokes the model once.

## License

BSD-3-Clause. See individual source files for details.

## Acknowledgments

Built on NVIDIA DOCA SDK and GPUNetIO technology.
