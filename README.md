# VideoChat3 · Video Question Answering

**ADLCS course project · RKMVERI**  
Rik Halder and Pratik Sarkar

Upload a video, ask a question, and get a text answer about what happens on screen. This project explores how a pretrained multimodal language model uses visual details and event order to answer questions about a clip.

[Try the demo workflow](#using-the-gradio-demo) · [Set up inference](#installation) · [Read the paper](https://arxiv.org/abs/2607.14935)

## Project overview

The project combines a study of **TimeSuite** and **VideoChat3** with a Gradio interface for video question answering. The implementation focuses on inference with pretrained weights. TimeSuite provides background for the study of temporal understanding. The demo workflow uses VideoChat3.

## Features

| Task | Example prompt |
| --- | --- |
| Scene description | What objects are on the table at the start? |
| Action recognition | What does the person do with the cup? |
| Event ordering | Does the person pour the water before or after moving the cup? |
| Summarization | Describe the three main events in chronological order. |

## Input and output

**Input** — A video file and a natural-language question.  
**Output** — A generated text response based on the sampled frames and the question.

> **Illustrative example**  
> A clip shows someone placing a cup on a table, pouring water into it, and then closing a bottle.  
> **Question** — What happens immediately after the water is poured?  
> **Expected answer** — The person closes the bottle.
>
> This example describes a test case. It is not a recorded model response.

## Architecture

```mermaid
flowchart TD
    V[Uploaded video] --> F[Sample frames in time order]
    F --> E[Vision encoder]
    E --> P[Pixel shuffle and MLP projection]
    P --> T[Visual tokens with timing information]
    Q[User question] --> W[Text tokens]
    T --> M[Multimodal language model]
    W --> M
    M --> A[Text answer in Gradio]
```

The vision encoder represents the contents of each sampled frame. Pixel shuffle groups neighboring spatial features, and an MLP maps them into the language model’s embedding space. Timing information helps the model distinguish events that look similar but occur at different moments. The language model generates the answer one token at a time.

## Technical stack

| Component | Role |
| --- | --- |
| Python and Gradio | Connect the video upload and question fields to the inference workflow |
| Kaggle GPU notebook | Host the interactive course demo |
| PyTorch, Transformers and Accelerate | Load and run the reference model |
| Qwen VL utilities, Decord and OpenCV | Prepare visual inputs in the reference environment |

## Installation

The steps below follow the [official VideoChat3-4B model card](https://huggingface.co/MCG-NJU/VideoChat3-4B). They provide a standalone inference environment. The course notebook filename, exact checkpoint revision and pinned dependencies remain unverified.

On Linux or macOS, create an isolated Python environment. For GPU inference, select a compatible [PyTorch build](https://pytorch.org/get-started/locally/) for your system.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers accelerate qwen-vl-utils
python -m pip install decord opencv-python-headless gradio
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

In a Kaggle notebook, enable a GPU accelerator and use `%pip install` for missing dependencies in the active kernel. The first model download requires internet access unless the weights are already available locally.

## Running inference

1. Open the [official inference example](https://huggingface.co/MCG-NJU/VideoChat3-4B#quick-start) and follow the video input path. The reference checkpoint is `MCG-NJU/VideoChat3-4B`.
2. Review the checkpoint’s custom Python code before enabling `trust_remote_code=True`. For repeatable runs, pin the same reviewed revision for the model and processor.
3. Load the model and processor once per session. Set the model to evaluation mode.
4. Replace the example video with a local clip and enter a question. Keep the video metadata when preparing the model inputs so the processor can use timing information.
5. Generate the response and decode only the newly generated tokens. Compare the answer with the clip before trying a more detailed question.

## Using the Gradio demo

With the course notebook available, run the setup, model-loading and interface cells in order. Open the Gradio URL printed by the launch cell and sign in if prompted.

1. Upload a short clip with two or three distinct actions.
2. Ask **“What happens first?”** and submit the question.
3. Ask a second, self-contained question about the same clip, such as **“Which object does the person move last?”**
4. Replay the clip to check whether the answer identifies the correct object and event order.

Keep the notebook runtime active. If the interface becomes unavailable after a restart, rerun the initialization and launch cells and open the new URL.

## Performance and evaluation

The [VideoChat3 paper](https://arxiv.org/abs/2607.14935) reports benchmark results for the authors’ models. This course demo has no independently verified accuracy, latency or peak GPU memory figures to report.

To evaluate event ordering, record the expected order before running inference. Ask the same question on the original clip and a version with the actions reversed. Check whether the answer changes correctly. Record the checkpoint revision, sampling settings and GPU alongside each result.

## Limitations

- Brief actions can fall between sampled frames. Try a shorter clip around the event.
- More frames or higher resolution can increase memory use and response time.
- Generated answers may include plausible details that never appear in the video.
- The documented workflow covers uploaded clips and individual questions. YouTube links, persistent chat history and live streaming are unverified for this demo.

## Credits

Developed by **Pratik Sarkar** at **Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI)**.

The [VideoChat3 research team](https://github.com/MCG-NJU/VideoChat3) provides the original architecture, training methodology and pretrained weights. See the [model card](https://huggingface.co/MCG-NJU/VideoChat3-4B) for checkpoint details and usage terms.
