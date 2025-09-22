# A Study of Advanced Voxel Rendering Techniques

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This project is a high-performance voxel rendering engine built from scratch in Rust and Vulkan. It was developed as a Bachelor's Thesis with the goal of conducting a comparative analysis between two software rendering techniques: ray marching on a **Uniform Grid** and an advanced method using a **Sparse Voxel Octree (SVO)**.

![Showcase Image of Nuke Scene](images/nuke.png)
*The engine rendering the "Nuke" scene using the SVO technique, with hard shadows enabled and the real-time instrumentation panel.*

---

## The Study: An Unexpected Discovery

The core goal of this project wasn't just to build a renderer, but to use it as a lab to answer a key question: Is the complexity of an SVO always superior to the simplicity of a uniform grid?

The initial hypothesis was that the SVO, by being able to skip vast regions of empty space, would massively outperform the uniform grid in large-scale scenes. However, the experimental results revealed a much more nuanced and surprising conclusion:

**In the largest and most complex scenes, the uniform grid technique proved to be faster than this SVO implementation.**

This counter-intuitive finding is due to a critical factor in modern GPU architecture: **memory locality**. The uniform grid benefits from a sequential and highly predictable memory access pattern, which is ideal for GPU caches and prefetching hardware. In contrast, the SVO traversal generates random memory accesses across the node pools. The accumulated cost of this memory latency (due to *cache misses*) ultimately outweighed the time saved by the algorithm's clever space-skipping, proving that an efficient memory access pattern can be more important than theoretical algorithmic efficiency.

## Key Features

*   **Built in Vulkan 1.3:** Written from scratch for low-level control, extensive compatibility and high performance.
*   **Two Software Rendering Techniques:**
    *   **Uniform Grid Ray Marching:** A baseline renderer using the DDA algorithm on a 3D texture.
    *   **Sparse Voxel Octree (SVO) Ray Marching:** An advanced implementation inspired by the Laine & Karras paper, featuring a two-pass CPU builder and a stack-based traversal shader.
*   **Lighting and Shadows:** Diffuse lighting from a dynamic directional sun source, with support for hard shadows via secondary ray casts.
*   **`.vox` Model Loading:** Loads complex scenes and color palettes from the standard MagicaVoxel format.
*   **Real-Time Instrumentation UI:** A user interface built with `egui` that displays a detailed performance breakdown (CPU, GPU, stall times) and allows for real-time control over rendering techniques and scene parameters.
*   **Accurate GPU Profiling:** Uses Vulkan timestamp queries to precisely measure the execution time of compute shaders in milliseconds.

## Build and Run

#### Prerequisites
1.  **Rust Toolchain:** [https://www.rust-lang.org/tools/install](https://www.rust-lang.org/tools/install)
2.  **Vulkan SDK:** The Vulkan SDK (version 1.3 or higher) must be installed. [https://vulkan.lunarg.com/](https://vulkan.lunarg.com/)

#### Steps
1.  Clone the repository:
    ```sh
    git clone https://github.com/elzafro/voxel-thesis.git
    cd voxel-thesis
    ```
2.  Run the project:
    ```sh
    cargo run --release
    ```
    The `build.rs` script will automatically compile all GLSL shaders to SPIR-V using `glslc` before building the main project.

## Controls
*   **W, A, S, D:** Move camera forward/left/backward/right.
*   **Space / Left Shift:** Move camera up/down.
*   **Q / E:** Rotate camera yaw (left/right).
*   **Mouse:** Rotate camera yaw and pitch (if not disabled).

## Gallery
| Sponza | Dragon |
| :---: | :---: |
| ![Sponza Scene](images/sponza.png) | ![Dragon Scene](images/dragon.png) |
| St. Sophia Church | Nuke |
| ![St. Sophia Scene](images/church.png) | ![Nuke Scene](images/nuke.png) |


## Technical Details
*   **SVO Architecture:** The SVO is implemented with a two-pool architecture (`nodes` and `attachments`) and an 8-byte node descriptor, balancing memory compactness with a simpler build algorithm.
*   **Key Vulkan Extensions Used:**
    *   `VK_KHR_dynamic_rendering` for a simpler graphics rendering pipeline.
    *   `VK_KHR_timeline_semaphore` for robust frame-in-flight synchronization.
    *   `VK_KHR_buffer_device_address` & `GL_EXT_buffer_reference` to pass buffer pointers directly to shaders. Great alternative for traditional *Descriptor Sets*
    *   `GL_EXT_debug_printf` for critical shader debugging in environments like Wayland where traditional tools (RenderDoc) may not be supported.

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.

## Acknowledgements
*   The SVO implementation is heavily inspired by the work of **Samuli Laine and Tero Karras** in their paper "Efficient Sparse Voxel Octrees".
*   The base Vulkan renderer was developed with the help of the excellent examples by [**Sascha Willems**](https://github.com/saschawillems).
*   Huge inspiration from the works of [**Dennis Gustafsson**](https://voxagon.se/), [**frozein**](https://www.youtube.com/@frozein) and [**Douglas**](https://www.youtube.com/@DouglasDwyer).
*   Models from Douglas and a voxelised version from the [Stanford Dragon](https://graphics.stanford.edu/data/3Dscanrep/).
