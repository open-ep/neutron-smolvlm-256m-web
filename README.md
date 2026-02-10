# IMX95 Neutron SmolVLM Web Chat — User Guide

## Overview

Interactive web chatbot powered by **SmolVLM-256M-Instruct** (ONNX) running on the **NXP i.MX95 Neutron NPU**.
Upload an image, ask a question, and receive streaming AI responses with real-time performance stats.

## Directory Structure

```
smolvlm_web
├── smolvlm_app.py  # Inference engine (SmolVLM class)
├── app.py
├── templates/
│   └── index.html
└── static/
    └── uploads/
```

## Prerequisites

- Python 3.13+
- NXP i.MX95 board with Neutron NPU (or x86/ARM64 for CPU-only mode)
- Tested devices: NXP IMX95 19x19 EVK, ADLINK LEC-IMX95 SOM
- Tested OS: Yocto 5.2 with kernel 6.12.34


## Install Dependencies

```bash
python3 -m pip install flask numpy pillow psutil onnxruntime
```

| Package | Purpose |
|---------|---------|
| `flask` | Web server + SSE streaming |
| `numpy` | Tensor operations |
| `pillow` | Image preprocessing |
| `psutil` | CPU/Memory monitoring |
| `onnxruntime` | ONNX model inference engine |


## Quick Start

### 1. Download SMolVLM-256M model and copy to the board

Copy the entire `SmolVLM-256M-Instruct/` to the board.
For example, place it at `/tmp/SmolVLM-256M-Instruct/`.

```bash
# Download model
$ huggingface-cli download HuggingFaceTB/SmolVLM-256M-Instruct  --local-dir ./SmolVLM-256M-Instruct
```


### 2. Copy files to the board

Copy the entire `smolvlm_web/` to the board.
For example, place it at `/root/smolvlm_web/`.

The web app (`smolvlm_web/`) can be placed anywhere. For example:

```bash
cp -r smolvlm_web /root/smolvlm_web
cp -r /root/smolvlm_web/smolvlm_app.py /tmp/SmolVLM-256M-Instruct/
```

### 3. Start the server

**Using Neutron NPU:**

```bash
cd /root/smolvlm_web
python3 app.py --model_path /tmp/SmolVLM-256M-Instruct --execution_provider neutron --port 5000
```

**Using CPU only (for testing):**

```bash
cd /root/smolvlm_web
python3 app.py --model_path /tmp/SmolVLM-256M-Instruct --execution_provider cpu --port 5000
```

You should see:

```
Loading SmolVLM model from /tmp/SmolVLM-256M-Instruct ...
Model loaded.
Starting server on http://0.0.0.0:5000
```

### 4. Open the chat UI

Open a browser and navigate to:

```
http://<board-ip>:5000
```

## Usage

### Upload Image + Ask Question

1. Click the **image button** (bottom-left) to select an image
2. A preview thumbnail appears above the input area
3. Type your question in the text box (e.g., `Describe this image in detail.`)
4. Press **Enter** or click the **send button**
5. The AI response streams in token-by-token
6. Performance stats appear below each response

### Text-Only Chat

Simply type a question without uploading an image and press **Enter**.

### Clear Conversation

Click the **Clear** button (top-right) to reset the chat history.

## Command-Line Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--model_path` | `-m` | (required) | Path to SmolVLM model directory |
| `--execution_provider` | `-e` | `cpu` | `cpu` or `neutron` |
| `--host` | | `0.0.0.0` | Host to bind |
| `--port` | `-p` | `5000` | Port number |
| `--max_tokens` | `-t` | `256` | Max tokens per response |

## Performance Stats

Each AI response displays:

- **Vision Encoding** — Time to encode the image through the vision encoder (ms)
- **Prefill** — Time for the first decoder pass processing the full prompt (ms)
- **Generate** — Time for autoregressive token generation (ms)
- **Speed** — ms/token and tokens/s


## Demo Video

https://github.com/user-attachments/assets/35f3f76b-c094-40f7-a459-70fc26c83915



