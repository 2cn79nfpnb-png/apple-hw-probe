# GPU 辅助 ARM64 指令翻译 — 原型与实测（2026-12-26）

## 做了什么

一个可运行、可校验的 **GPU AArch64 预解码器** + 基准：

- `decode_ref.h`：16 字节指令描述符 `GpuDec { cls, flags, imm, regs }` 与 CPU 参考解码器，覆盖 ADD/SUB/逻辑（立即数/寄存器）、MOVN/MOVZ/MOVK、ADR/ADRP、位域、LDP/STP、LDR/STR、B/BL、B.cond、BR/BLR/RET、CBZ/CBNZ、TBZ/TBNZ、FP/SIMD、系统/异常等常见类别，并标记 `ends_tb`（是否结束翻译块）、条件码、访存/链接/置标志位等。
- `decode.metal`：与 C 参考逐位一致的 Metal 计算内核，一个 GPU 线程解一条指令，1M 条指令逐字段 `memcmp` **0 差异**。
- `metal_bench.m`：在真实 GPU 上测小批量延迟（64/1K/64K/1M 条）和吞吐；包含 GPU 端时间（`GPUEndTime-GPUStartTime`）与含提交/等待的墙上时间。
- `cpu_bench.c`：同逻辑 CPU 基线（本云主机 x86 gcc -O3 4.29 ns/条 = 233 M/s；macos-15 runner 上 6.80 ns/条 = 147 M/s）。
- `cuda_bench.cu`：RTX 5070（CUDA）便携版，同一内核逻辑（本云主机无 GPU/NVCC，未编译运行，需在 AUGUS 上 `nvcc -O3 -arch=native -o cuda_bench cuda_bench.cu` 自测）。

## 实测（macos-15 runner，Apple M1 (Virtual) + **Apple Paravirtual device**（Metal，统一内存），Actions run 51814594682）

1M 条指令（一半随机 32 位字，一半 `suite_qemu.elf` 真实机器码），描述符与 CPU 参考完全一致：`VERIFY n=1048576 mismatches=0`。

| 批量 | GPU 墙上时间 | GPU 内核时间 | GPU ns/条 | 对比 CPU 6.8 ns/条 |
|---|---|---|---|---|
| 64 条 | 420 µs | 323 µs | 5048 | 慢 ~740× |
| 1,024 条 | 344 µs | 303 µs | 296 | 慢 ~43× |
| 65,536 条 | 386 µs | 324 µs | 4.94 | 快 ~1.4× |
| 1,048,576 条 | 924 µs | 829 µs | **0.79**（1.27 G 条/s） | **快 ~7.7×** |

关键现象：**GPU 调度固定开销约 300–320 µs/次**（虚拟化 GPU 更明显，独立 RTX 通常为几 µs–十几 µs + PCIe 拷贝），只有当一次性喂给它 ≥ 数万条指令时才划得来；吞吐确实比 CPU 高一个量级，但延迟对单 TB 翻译完全不可用。QEMU 一个 TB 通常只有几十~几百条指令（CPU 解码 <1 µs），走一次 GPU 需要几百 µs，直接慢 2–3 个数量级；而且 TCG 翻译耗时大头在 TCG IR 生成/优化/寄存器分配与宿主代码发射，前端预解码只占其中很小一部分，即便预解码免费也换不来可见加速。

## 结论

- GPU 能正确、高吞吐地做 ARM64 **批量预解码**（1M 条 0.79 ns/条），这是真实的 GPU 算力；但只能用于**大块代码的一次性离线/后台预扫描**（如加载时批量分析几 MB 镜像），对 QEMU 每条 TB 的即时翻译没有收益，因此没有把它 hook 进 TCG 热路径。
- 若后续在 RTX 5070 上验证 `cuda_bench.cu`，预期固定调度延迟比半虚拟 GPU 低一个量级、大批量吞吐更高，但单 TB 场景仍会被启动延迟和 PCIe 传输拖垮。
- GPU 对本项目真正的高收益点仍是半虚拟化图形（Stela vGPU / virtio-gpu + Vulkan），而不是 CPU 指令翻译。

## 复现

```bash
# macOS (Apple GPU / Metal)
clang -O3 -march=native -o cpu_bench gpu-tcg/cpu_bench.c
clang -O3 -march=native -fobjc-arc -framework Foundation -framework Metal -o metal_bench gpu-tcg/metal_bench.m
./cpu_bench bench/suite_qemu.elf
./metal_bench bench/suite_qemu.elf      # 需在仓库根目录运行（按相对路径读取 gpu-tcg/decode.metal）

# RTX 5070 (CUDA, 在 AUGUS 上)
nvcc -O3 -arch=native -o cuda_bench gpu-tcg/cuda_bench.cu
```

## 许可证

本项目与 QEMU 保持一致，采用 **GNU General Public License v2（GPLv2，或更高版本，SPDX: `GPL-2.0-or-later`）**，全文见同目录 `COPYING`。各源文件头部已加 SPDX 标识。
