# Windows and hardware

Open **Integrations** and choose **Refresh hardware** to see the CPU threads, memory, available storage, and graphics adapters TensorLathe detects on this PC. Windows, drivers, the format, and the selected workload all affect what can run.

| Device choice | What it does |
| --- | --- |
| **Automatic** | Lets TensorLathe select from eligible devices. Supported floating-point casts can compare strategies on a sample before choosing one. |
| **CPU** | Uses supported CPU conversion paths. Start here if a GPU backend is unavailable or you are troubleshooting a compatible cast. |
| **NVIDIA CUDA** | Uses a compatible NVIDIA CUDA adapter for supported conversion or configured runtime work. |
| **Vulkan** | Uses a Vulkan adapter and driver for eligible conversion operations. This can apply to NVIDIA, AMD, Intel, and integrated adapters when the path is supported. |

The public preview was exercised on an RTX 3090 and a Windows x64 CPU. AMD, Intel, integrated GPU, and multi-GPU performance still need physical-device validation. Format-specific quantization and runtime checks can have their own requirements. See [Performance and quality](Performance-and-Quality).

Use **Resource limits** in the recipe panel if you need spare capacity for other applications. **Maximum CPU threads** caps the CPU worker count. **Maximum GPUs** caps how many eligible adapters the applicable jobs can use. Many model backends use a single device. A supported multi-device floating-point cast can consider independent chunks across devices.

## Use TensorLathe from Explorer

Turn on **Explorer model actions** in **Integrations** to get per-user Explorer actions for supported files and folders. On Windows 11 the option can appear under **Show more options**. The action brings the existing TensorLathe workspace forward and opens your selection when the current job finishes. You can also drop a supported file or shard index onto the Workbench.

## See progress without keeping the app in front

Taskbar progress follows an active job. Turn on **Background completion notifications** in **Integrations** to get a Windows notification after a conversion or runtime check completes in the background. Choose the notification to open **Results**. Both Explorer integration and notifications can be turned off in the same view.

[Windows integration reference](https://github.com/chriscollins500/tensorlathe/blob/main/INTEGRATIONS.md) · [API and MCP](API-and-MCP)
