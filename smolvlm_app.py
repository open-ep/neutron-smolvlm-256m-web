#!/usr/bin/env python3.13
# Copyright (c) Facebook, Inc. and Microsoft Corporation.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified-by Wig Cheng <wigcheng@ieiworld.com> 2026/02/06

"""
SmolVLM-256M-Instruct VLM Application
Interactive application to generate descriptions for images using SmolVLM
Supports both CPU and NPU (Neutron) execution providers
"""

import argparse
import time
import os
import json
import numpy as np
import onnxruntime as ort
from typing import Dict, List, Tuple, Optional
from PIL import Image
import psutil
import threading

# Execution provider mapping
PROVIDER_MAP = {
    'cpu': "CPUExecutionProvider",
    'neutron': "NeutronExecutionProvider"
}


class ResourceMonitor:
    """Monitor CPU and Memory usage during inference"""

    def __init__(self):
        self.process = psutil.Process()
        self.cpu_percentages = []
        self.memory_percentages = []
        self.memory_mb = []
        self.monitoring = False
        self.monitor_thread = None

    def _monitor_loop(self):
        """Background thread to monitor resources"""
        while self.monitoring:
            # CPU percentage (per-process)
            cpu_percent = self.process.cpu_percent(interval=0.1)
            self.cpu_percentages.append(cpu_percent)

            # Memory usage
            mem_info = self.process.memory_info()
            mem_mb = mem_info.rss / 1024 / 1024  # Convert to MB
            self.memory_mb.append(mem_mb)

            # Memory percentage
            mem_percent = self.process.memory_percent()
            self.memory_percentages.append(mem_percent)

            time.sleep(0.1)  # Sample every 100ms

    def start(self):
        """Start monitoring"""
        self.cpu_percentages = []
        self.memory_percentages = []
        self.memory_mb = []
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def stop(self):
        """Stop monitoring and return statistics"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)

        if not self.cpu_percentages or not self.memory_mb:
            return {
                'cpu_avg': 0,
                'cpu_max': 0,
                'memory_avg_mb': 0,
                'memory_max_mb': 0,
                'memory_avg_percent': 0,
                'memory_max_percent': 0
            }

        return {
            'cpu_avg': sum(self.cpu_percentages) / len(self.cpu_percentages),
            'cpu_max': max(self.cpu_percentages),
            'memory_avg_mb': sum(self.memory_mb) / len(self.memory_mb),
            'memory_max_mb': max(self.memory_mb),
            'memory_avg_percent': sum(self.memory_percentages) / len(self.memory_percentages),
            'memory_max_percent': max(self.memory_percentages)
        }


class GPT2Tokenizer:
    """Simple GPT-2 tokenizer for decoding"""

    def __init__(self, model_dir: str):
        """Load tokenizer files"""
        # Load vocab
        vocab_path = os.path.join(model_dir, "vocab.json")
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.encoder = json.load(f)

        self.decoder = {v: k for k, v in self.encoder.items()}

        # Load merges
        merges_path = os.path.join(model_dir, "merges.txt")
        with open(merges_path, 'r', encoding='utf-8') as f:
            bpe_data = f.read()
        bpe_merges = [tuple(merge_str.split()) for merge_str in bpe_data.split('\n')[1:] if merge_str.strip()]
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))

        # Load added_tokens.json to get special token IDs
        added_tokens_path = os.path.join(model_dir, "added_tokens.json")
        with open(added_tokens_path, 'r', encoding='utf-8') as f:
            added_tokens = json.load(f)

        # Load config to get special token IDs
        config_path = os.path.join(model_dir, "config.json")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # Special tokens (from added_tokens.json and config)
        self.eos_token_id = 2  # <|im_end|>
        self.bos_token_id = 1  # <|im_start|>
        self.image_token_id = added_tokens.get("<image>", 49190)
        self.end_of_utterance_id = added_tokens.get("<end_of_utterance>", 49279)
        self.im_start_id = 1  # <|im_start|>
        self.im_end_id = 2  # <|im_end|>

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text"""
        tokens = []
        # Only break on actual EOS token (im_end), skip others
        special_tokens_to_skip = [self.bos_token_id, self.image_token_id,
                                  self.im_start_id, self.end_of_utterance_id]

        for tid in token_ids:
            # Break on EOS/im_end
            if tid == self.eos_token_id or tid == self.im_end_id:
                break
            # Skip other special tokens
            if skip_special_tokens and tid in special_tokens_to_skip:
                continue
            if tid in self.decoder:
                tokens.append(self.decoder[tid])

        text = ''.join(tokens)
        # Clean up GPT-2 encoding artifacts
        text = text.replace('Ġ', ' ')
        text = text.replace('Ċ', '\n')

        return text.strip()

    def decode_token(self, token_id: int) -> str:
        """Decode a single token ID to text without stripping whitespace"""
        if token_id in self.decoder:
            text = self.decoder[token_id]
            text = text.replace('Ġ', ' ')
            text = text.replace('Ċ', '\n')
            return text
        return ''

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        import re

        # Simple word tokenization
        words = re.findall(r"\w+|[^\w\s]", text)

        tokens = []
        for i, word in enumerate(words):
            # Try direct lookup
            if word in self.encoder:
                tokens.append(self.encoder[word])
                continue

            # Try with Ġ prefix (space before word in GPT-2)
            if i > 0 or True:  # Add space prefix for most words
                word_with_space = 'Ġ' + word
                if word_with_space in self.encoder:
                    tokens.append(self.encoder[word_with_space])
                    continue

            # Try lowercase
            if word.lower() in self.encoder:
                tokens.append(self.encoder[word.lower()])
                continue

            word_lower_space = 'Ġ' + word.lower()
            if word_lower_space in self.encoder:
                tokens.append(self.encoder[word_lower_space])
                continue

            # Character-level fallback
            for char in word:
                if char in self.encoder:
                    tokens.append(self.encoder[char])
                elif 'Ġ' + char in self.encoder:
                    tokens.append(self.encoder['Ġ' + char])

        # Filter to valid range (SmolVLM vocab_size is 49280)
        tokens = [t for t in tokens if 0 <= t < 49280]

        return tokens


class SmolVLM:
    """SmolVLM-256M-Instruct Vision-Language Model"""

    def __init__(self, model_dir: str, provider: str = 'cpu', verbose: bool = True):
        """
        Initialize SmolVLM

        Args:
            model_dir: Directory containing ONNX models and config
            provider: Execution provider ('cpu' or 'neutron')
            verbose: Print detailed logs
        """
        self.model_dir = model_dir
        self.provider = provider
        self.verbose = verbose
        self.onnx_dir = os.path.join(model_dir, "onnx")

        # Load configuration
        self.config = self._load_config()
        self.text_config = self.config.get("text_config", {})
        self.vision_config = self.config.get("vision_config", {})

        # Model parameters
        self.num_layers = self.text_config.get("num_hidden_layers", 30)
        self.num_heads = self.text_config.get("num_key_value_heads", 3)
        self.hidden_size = self.text_config.get("hidden_size", 576)
        self.num_attention_heads = self.text_config.get("num_attention_heads", 9)
        self.head_dim = self.text_config.get("head_dim", 64)
        self.vocab_size = self.text_config.get("vocab_size", 49280)

        # Load tokenizer
        if self.verbose:
            print("Loading tokenizer...")
        self.tokenizer = GPT2Tokenizer(model_dir)

        # Initialize ONNX sessions
        self._init_sessions()

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"SmolVLM-256M-Instruct initialized")
            print(f"Provider: {provider.upper()}")
            print(f"Layers: {self.num_layers}, KV Heads: {self.num_heads}")
            print(f"Hidden Size: {self.hidden_size}, Head Dim: {self.head_dim}")
            print(f"{'='*60}\n")

    def _load_config(self) -> Dict:
        """Load model configuration"""
        config_path = os.path.join(self.model_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"config.json not found at {config_path}")

        with open(config_path) as f:
            return json.load(f)

    def _init_sessions(self):
        """Initialize ONNX Runtime sessions"""
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provider = PROVIDER_MAP[self.provider]

        # Vision encoder
        vision_encoder_path = os.path.join(self.onnx_dir, "vision_encoder_q4.onnx")
        if not os.path.exists(vision_encoder_path):
            raise FileNotFoundError(f"Vision encoder not found: {vision_encoder_path}")

        self.vision_session = ort.InferenceSession(
            vision_encoder_path,
            providers=[provider],
            sess_options=session_options
        )

        # Embed tokens
        embed_tokens_path = os.path.join(self.onnx_dir, "embed_tokens_q4.onnx")
        if not os.path.exists(embed_tokens_path):
            raise FileNotFoundError(f"Embed tokens not found: {embed_tokens_path}")

        self.embed_session = ort.InferenceSession(
            embed_tokens_path,
            providers=[provider],
            sess_options=session_options
        )

        # Decoder model
        decoder_path = os.path.join(self.onnx_dir, "decoder_model_merged_q4.onnx")
        if not os.path.exists(decoder_path):
            raise FileNotFoundError(f"Decoder not found: {decoder_path}")

        self.decoder_session = ort.InferenceSession(
            decoder_path,
            providers=[provider],
            sess_options=session_options
        )

        if self.verbose:
            print(f"Loaded ONNX models:")
            print(f"  - Vision encoder: {os.path.basename(vision_encoder_path)}")
            print(f"  - Embed tokens: {os.path.basename(embed_tokens_path)}")
            print(f"  - Decoder: {os.path.basename(decoder_path)}")

    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Preprocess image for vision encoder (matches Idefics3ImageProcessor)"""
        img = Image.open(image_path).convert('RGB')

        # Get target size from vision encoder input shape
        vision_input = self.vision_session.get_inputs()[0]
        expected_shape = vision_input.shape

        if len(expected_shape) == 5:
            target_h = expected_shape[3] if isinstance(expected_shape[3], int) else 512
            target_w = expected_shape[4] if isinstance(expected_shape[4], int) else 512
        else:
            target_h, target_w = 512, 512

        # Aspect-ratio-preserving resize: fit longest edge to target size
        orig_w, orig_h = img.size
        max_edge = max(target_h, target_w)
        scale = max_edge / max(orig_w, orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)

        # Pad to target size (right/bottom padding with zeros)
        padded = Image.new('RGB', (target_w, target_h), (0, 0, 0))
        padded.paste(img, (0, 0))

        # Convert to numpy and rescale (rescale_factor = 1/255)
        img_array = np.array(padded).astype(np.float32) / 255.0

        # Normalize with correct SmolVLM mean/std (from preprocessor_config.json)
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        img_array = (img_array - mean) / std

        # HWC to CHW
        img_array = img_array.transpose(2, 0, 1).astype(np.float32)

        # Shape: [1, 1, 3, height, width]
        img_array = np.expand_dims(img_array, axis=0)
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def encode_image(self, image_path: str) -> Tuple[np.ndarray, float]:
        """Encode image using vision encoder"""
        img_tensor = self.preprocess_image(image_path)

        if self.verbose:
            print(f"\nEncoding image: {os.path.basename(image_path)}")
            print(f"Image tensor shape: {img_tensor.shape}")

        # Create pixel_attention_mask (all 1s for valid pixels)
        # Shape should match: [batch, num_images, height, width]
        batch_size, num_images, channels, height, width = img_tensor.shape
        pixel_attention_mask = np.ones((batch_size, num_images, height, width), dtype=np.bool_)

        start_time = time.time()
        outputs = self.vision_session.run(None, {
            'pixel_values': img_tensor,
            'pixel_attention_mask': pixel_attention_mask
        })
        encoding_time = time.time() - start_time

        if self.verbose:
            print(f"Vision encoding completed in {encoding_time*1000:.2f} ms")

        return outputs[0], encoding_time

    def generate_description(
        self,
        image_path: str,
        question: str = "Describe this image in detail.",
        max_new_tokens: int = 100,
        show_progress: bool = True
    ) -> Dict:
        """
        Generate description for an image

        Args:
            image_path: Path to input image
            question: Question about the image
            max_new_tokens: Maximum tokens to generate
            show_progress: Show generation progress

        Returns:
            Dictionary with generated text and metrics
        """
        print(f"\n{'='*60}")
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Question: {question}")
        print(f"Max tokens: {max_new_tokens}")
        print(f"{'='*60}")

        # Start resource monitoring
        monitor = ResourceMonitor()
        monitor.start()

        # Encode image
        image_embeds, vision_time = self.encode_image(image_path)

        # Prepare text prompt following SmolVLM-Instruct chat template format
        # Format: <|im_start|>User:<image>{question}<end_of_utterance>\nAssistant:
        # We'll construct this using token IDs directly
        prompt_parts = []

        # Add <|im_start|> token (token ID 1)
        prompt_parts.append(self.tokenizer.bos_token_id)

        # Add "User:" text
        user_tokens = self.tokenizer.encode("User:")
        prompt_parts.extend(user_tokens)

        # Add <image> token (49190)
        prompt_parts.append(self.tokenizer.image_token_id)

        # Add the question
        question_tokens = self.tokenizer.encode(question)
        prompt_parts.extend(question_tokens)

        # Add <end_of_utterance> token (49279)
        prompt_parts.append(self.tokenizer.end_of_utterance_id)

        # Add "\nAssistant:"
        assistant_tokens = self.tokenizer.encode("\nAssistant:")
        prompt_parts.extend(assistant_tokens)

        # Convert to numpy array
        prompt_tokens = prompt_parts
        input_ids = np.array([prompt_tokens], dtype=np.int64)

        if self.verbose:
            print(f"\nPrompt tokens: {len(prompt_tokens)}")
            print(f"Prompt token IDs: {prompt_tokens[:20]}...")  # Show first 20
            print(f"Image token ID: {self.tokenizer.image_token_id}")
            print(f"end_of_utterance ID: {self.tokenizer.end_of_utterance_id}")
            print(f"EOS token ID: {self.tokenizer.eos_token_id}")
            print(f"Image embeds shape: {image_embeds.shape}")
            print(f"Starting text generation...")

        # Get embeddings for prompt tokens
        text_embeds = self.embed_session.run(None, {'input_ids': input_ids})[0]

        # Replace <image> token embedding with actual image features
        # Find where image_token_id appears in the input_ids
        image_token_positions = np.where(input_ids[0] == self.tokenizer.image_token_id)[0]

        if len(image_token_positions) > 0:
            # Reshape image embeddings to match expected format
            # image_embeds shape: [batch, num_visual_tokens, hidden_size]
            num_visual_tokens = image_embeds.shape[1]

            # We need to replace the <image> token with all visual tokens
            # Split text_embeds at the image token position
            pos = image_token_positions[0]

            # Create new embeddings sequence: [text_before_image, visual_tokens, text_after_image]
            text_before = text_embeds[:, :pos, :]
            text_after = text_embeds[:, pos+1:, :]

            # Combine: before + image features + after
            inputs_embeds = np.concatenate([text_before, image_embeds, text_after], axis=1)
        else:
            # No image token found, just use text embeddings
            if self.verbose:
                print("WARNING: No <image> token found in prompt!")
            inputs_embeds = text_embeds

        if self.verbose:
            print(f"Final inputs_embeds shape: {inputs_embeds.shape}")

        batch_size = 1
        seq_length = inputs_embeds.shape[1]

        # Initialize KV cache
        past_key_values = {}
        for i in range(self.num_layers):
            past_key_values[f'past_key_values.{i}.key'] = np.zeros(
                (batch_size, self.num_heads, 0, self.head_dim), dtype=np.float32
            )
            past_key_values[f'past_key_values.{i}.value'] = np.zeros(
                (batch_size, self.num_heads, 0, self.head_dim), dtype=np.float32
            )

        # Generation loop
        all_token_ids = prompt_tokens.copy()
        generated_tokens = 0

        # Prefill = first decoder pass (processes full prompt + image)
        # Generate = subsequent decoder passes (one token at a time)
        prefill_time = 0.0
        prefill_tokens = seq_length  # number of input tokens processed during prefill
        generate_time = 0.0
        generate_token_times = []

        if show_progress:
            print(f"\nAnswer: ", end='', flush=True)

        # Track the cache length
        cache_length = 0

        for i in range(max_new_tokens):
            token_start = time.time()

            # Prepare decoder inputs
            # For first iteration, we process the full prompt with image embeddings
            # For subsequent iterations, we only process the new token with KV cache
            if i == 0:
                # First iteration: process combined image + text embeddings
                current_embeds = inputs_embeds
                input_length = inputs_embeds.shape[1]
                position_ids = np.arange(input_length, dtype=np.int64).reshape(1, -1)
                attention_mask = np.ones((batch_size, input_length), dtype=np.int64)
            else:
                # Subsequent iterations: process only new token
                current_embeds = text_embeds[:, -1:, :]
                input_length = 1
                position_ids = np.array([[cache_length]], dtype=np.int64)
                # Attention mask should cover cache + current token
                attention_mask = np.ones((batch_size, cache_length + 1), dtype=np.int64)

            decoder_inputs = {
                'inputs_embeds': current_embeds,
                'attention_mask': attention_mask,
                'position_ids': position_ids,
                **past_key_values
            }

            # Run decoder
            outputs = self.decoder_session.run(None, decoder_inputs)
            token_end = time.time()

            token_latency = token_end - token_start

            # Get next token
            logits = outputs[0]  # [batch_size, 1, vocab_size]
            next_token_id = int(np.argmax(logits[0, -1, :]))

            # Add to sequence
            all_token_ids.append(next_token_id)
            generated_tokens += 1

            # Record prefill vs generate timing
            if i == 0:
                prefill_time = token_latency
            else:
                generate_token_times.append(token_latency)

            # Streaming output: decode and print each new token incrementally
            if show_progress:
                token_text = self.tokenizer.decode_token(next_token_id)
                print(token_text, end='', flush=True)

            # Check for EOS
            if next_token_id == self.tokenizer.eos_token_id:
                if show_progress:
                    print()  # newline after streaming
                break

            # Update past KV cache
            output_idx = 1
            for j in range(self.num_layers):
                past_key_values[f'past_key_values.{j}.key'] = outputs[output_idx]
                output_idx += 1
                past_key_values[f'past_key_values.{j}.value'] = outputs[output_idx]
                output_idx += 1

            # Update cache length
            # The cache now contains all previous tokens
            cache_length = past_key_values[f'past_key_values.0.key'].shape[2]

            # Get embedding for next token
            next_token_ids = np.array([[next_token_id]], dtype=np.int64)
            text_embeds = self.embed_session.run(None, {'input_ids': next_token_ids})[0]
        else:
            # Reached max_new_tokens without EOS
            if show_progress:
                print()  # newline after streaming

        # Calculate generate phase total time
        generate_time = sum(generate_token_times)
        generate_tokens_count = len(generate_token_times)

        # Decode full text
        generated_text = self.tokenizer.decode(all_token_ids, skip_special_tokens=True)

        # Extract answer (remove prompt)
        # Try to find "Answer:" and take text after it
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:")[-1].strip()
        else:
            answer = generated_text

        # Calculate metrics
        total_time = prefill_time + generate_time
        gen_time_per_token = (generate_time / generate_tokens_count * 1000) if generate_tokens_count > 0 else 0
        gen_tokens_per_sec = (generate_tokens_count / generate_time) if generate_time > 0 else 0

        # Stop resource monitoring and get stats
        resource_stats = monitor.stop()

        # Print performance summary (NPU-style)
        print(f"\n{'='*60}")
        print(f"Performance Summary")
        print(f"{'='*60}")
        print(f"  Vision Encoding:     {vision_time*1000:>10.2f} ms")
        print(f"  Prefill Time:        {prefill_time*1000:>10.2f} ms  ({prefill_tokens} tokens)")
        print(f"  Generate Time:       {generate_time*1000:>10.2f} ms  ({generate_tokens_count} tokens)")
        print(f"  Time per Token:      {gen_time_per_token:>10.2f} ms/token")
        print(f"  Tokens per Second:   {gen_tokens_per_sec:>10.2f} token/s")
        print(f"  Total Tokens:        {generated_tokens:>10d}")
        print(f"{'='*60}")
        print(f"Resource Usage")
        print(f"{'='*60}")
        print(f"  CPU (avg/max):       {resource_stats['cpu_avg']:>6.1f}% / {resource_stats['cpu_max']:.1f}%")
        print(f"  Memory (avg/max):    {resource_stats['memory_avg_mb']:>6.1f} MB / {resource_stats['memory_max_mb']:.1f} MB")
        print(f"  Memory % (avg/max):  {resource_stats['memory_avg_percent']:>6.1f}% / {resource_stats['memory_max_percent']:.1f}%")
        print(f"{'='*60}\n")

        return {
            'answer': answer,
            'full_text': generated_text,
            'metrics': {
                'vision_time': vision_time,
                'prefill_time': prefill_time,
                'prefill_tokens': prefill_tokens,
                'generate_time': generate_time,
                'generate_tokens': generate_tokens_count,
                'total_time': vision_time + total_time,
                'time_per_token': gen_time_per_token,
                'tokens_per_sec': gen_tokens_per_sec,
                'total_generated': generated_tokens,
                'cpu_avg': resource_stats['cpu_avg'],
                'cpu_max': resource_stats['cpu_max'],
                'memory_avg_mb': resource_stats['memory_avg_mb'],
                'memory_max_mb': resource_stats['memory_max_mb'],
                'memory_avg_percent': resource_stats['memory_avg_percent'],
                'memory_max_percent': resource_stats['memory_max_percent']
            }
        }


    def generate_streaming(
        self,
        image_path: Optional[str] = None,
        question: str = "Describe this image in detail.",
        max_new_tokens: int = 100
    ):
        """
        Generator that yields tokens one by one for SSE streaming.

        Yields:
            dict with either:
              - {'type': 'token', 'text': str}  for each generated token
              - {'type': 'stats', 'data': dict}  final performance statistics
        """
        vision_time = 0.0

        if image_path:
            # Encode image
            image_embeds, vision_time = self.encode_image(image_path)

        # Prepare text prompt
        prompt_parts = []
        prompt_parts.append(self.tokenizer.bos_token_id)

        user_tokens = self.tokenizer.encode("User:")
        prompt_parts.extend(user_tokens)

        if image_path:
            prompt_parts.append(self.tokenizer.image_token_id)

        question_tokens = self.tokenizer.encode(question)
        prompt_parts.extend(question_tokens)

        prompt_parts.append(self.tokenizer.end_of_utterance_id)

        assistant_tokens = self.tokenizer.encode("\nAssistant:")
        prompt_parts.extend(assistant_tokens)

        prompt_tokens = prompt_parts
        input_ids = np.array([prompt_tokens], dtype=np.int64)

        # Get embeddings for prompt tokens
        text_embeds = self.embed_session.run(None, {'input_ids': input_ids})[0]

        if image_path:
            # Replace <image> token embedding with actual image features
            image_token_positions = np.where(input_ids[0] == self.tokenizer.image_token_id)[0]
            if len(image_token_positions) > 0:
                pos = image_token_positions[0]
                text_before = text_embeds[:, :pos, :]
                text_after = text_embeds[:, pos+1:, :]
                inputs_embeds = np.concatenate([text_before, image_embeds, text_after], axis=1)
            else:
                inputs_embeds = text_embeds
        else:
            inputs_embeds = text_embeds

        batch_size = 1
        seq_length = inputs_embeds.shape[1]

        # Initialize KV cache
        past_key_values = {}
        for i in range(self.num_layers):
            past_key_values[f'past_key_values.{i}.key'] = np.zeros(
                (batch_size, self.num_heads, 0, self.head_dim), dtype=np.float32
            )
            past_key_values[f'past_key_values.{i}.value'] = np.zeros(
                (batch_size, self.num_heads, 0, self.head_dim), dtype=np.float32
            )

        # Generation loop
        all_token_ids = prompt_tokens.copy()
        generated_tokens = 0
        prefill_time = 0.0
        prefill_tokens = seq_length
        generate_time = 0.0
        generate_token_times = []
        cache_length = 0

        for i in range(max_new_tokens):
            token_start = time.time()

            if i == 0:
                current_embeds = inputs_embeds
                input_length = inputs_embeds.shape[1]
                position_ids = np.arange(input_length, dtype=np.int64).reshape(1, -1)
                attention_mask = np.ones((batch_size, input_length), dtype=np.int64)
            else:
                current_embeds = text_embeds[:, -1:, :]
                input_length = 1
                position_ids = np.array([[cache_length]], dtype=np.int64)
                attention_mask = np.ones((batch_size, cache_length + 1), dtype=np.int64)

            decoder_inputs = {
                'inputs_embeds': current_embeds,
                'attention_mask': attention_mask,
                'position_ids': position_ids,
                **past_key_values
            }

            outputs = self.decoder_session.run(None, decoder_inputs)
            token_end = time.time()
            token_latency = token_end - token_start

            logits = outputs[0]
            next_token_id = int(np.argmax(logits[0, -1, :]))

            all_token_ids.append(next_token_id)
            generated_tokens += 1

            if i == 0:
                prefill_time = token_latency
            else:
                generate_token_times.append(token_latency)

            # Check for EOS
            if next_token_id == self.tokenizer.eos_token_id:
                break

            # Yield the token text
            token_text = self.tokenizer.decode_token(next_token_id)
            yield {'type': 'token', 'text': token_text}

            # Update KV cache
            output_idx = 1
            for j in range(self.num_layers):
                past_key_values[f'past_key_values.{j}.key'] = outputs[output_idx]
                output_idx += 1
                past_key_values[f'past_key_values.{j}.value'] = outputs[output_idx]
                output_idx += 1

            cache_length = past_key_values[f'past_key_values.0.key'].shape[2]

            # Get embedding for next token
            next_token_ids = np.array([[next_token_id]], dtype=np.int64)
            text_embeds = self.embed_session.run(None, {'input_ids': next_token_ids})[0]

        # Calculate stats
        generate_time = sum(generate_token_times)
        generate_tokens_count = len(generate_token_times)
        gen_time_per_token = (generate_time / generate_tokens_count * 1000) if generate_tokens_count > 0 else 0
        gen_tokens_per_sec = (generate_tokens_count / generate_time) if generate_time > 0 else 0

        yield {
            'type': 'stats',
            'data': {
                'vision_time_ms': round(vision_time * 1000, 2),
                'prefill_time_ms': round(prefill_time * 1000, 2),
                'prefill_tokens': prefill_tokens,
                'generate_time_ms': round(generate_time * 1000, 2),
                'generate_tokens': generate_tokens_count,
                'time_per_token_ms': round(gen_time_per_token, 2),
                'tokens_per_sec': round(gen_tokens_per_sec, 2),
                'total_tokens': generated_tokens
            }
        }


def interactive_mode(model: SmolVLM, max_tokens: int = 100):
    """
    Interactive mode - continuously process images

    Args:
        model: Initialized SmolVLM model
        max_tokens: Maximum tokens to generate per response
    """
    print(f"\n{'#'*60}")
    print(f"# SmolVLM-256M-Instruct - Interactive Mode")
    print(f"# Provider: {model.provider.upper()}")
    print(f"{'#'*60}")
    print(f"\nModel is ready! You can now process images.")
    print(f"Commands:")
    print(f"  - Enter image path to analyze")
    print(f"  - Type 'quit' or 'exit' to exit")
    print(f"  - Type 'help' for help")
    print(f"\n{'#'*60}\n")

    while True:
        try:
            # Get image path
            image_path = input("Enter image path (or 'quit' to exit): ").strip()

            if not image_path:
                continue

            # Check for exit commands
            if image_path.lower() in ['quit', 'exit', 'q']:
                print("\nExiting interactive mode. Goodbye!")
                break

            # Help command
            if image_path.lower() == 'help':
                print("\nHelp:")
                print("  - Enter the full or relative path to an image file")
                print("  - You can then optionally enter a custom question")
                print("  - Press Enter to use default question: 'Describe this image in detail.'")
                print("  - Type 'quit' or 'exit' to exit the program")
                print()
                continue

            # Validate image path
            if not os.path.isfile(image_path):
                print(f"Error: Image file not found: {image_path}")
                print("Please enter a valid image path.\n")
                continue

            # Get optional question
            question = input("Enter question (or press Enter for default): ").strip()
            if not question:
                question = "Describe this image in detail."

            print(f"\nNote: Using question: '{question}'")
            print("(For best results, use default question by pressing Enter)\n")

            # Process image
            try:
                result = model.generate_description(
                    image_path,
                    question,
                    max_tokens,
                    show_progress=True
                )

                # Ready for next image
                print(f"\n{'-'*60}")
                print("Ready for next image!\n")

            except Exception as e:
                print(f"\nError processing image: {e}")
                import traceback
                traceback.print_exc()
                print("\nPlease try another image.\n")

        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Exiting...")
            break
        except EOFError:
            print("\n\nEOF detected. Exiting...")
            break


def main():
    parser = argparse.ArgumentParser(
        description="SmolVLM-256M-Instruct - Image Description Application"
    )
    parser.add_argument(
        "--model_path", "-m",
        type=str,
        required=True,
        help="Path to SmolVLM model directory (required)"
    )
    parser.add_argument(
        "--image", "-i",
        type=str,
        default=None,
        help="Path to input image (optional, omit for interactive mode)"
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        default="Describe this image in detail.",
        help="Question to ask about the image"
    )
    parser.add_argument(
        "--max_tokens", "-t",
        type=int,
        default=100,
        help="Maximum number of tokens to generate"
    )
    parser.add_argument(
        "--execution_provider", "-e",
        choices=['cpu', 'neutron'],
        default="cpu",
        help="Execution provider (cpu or neutron)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed logs"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Minimal output (answer only, only works in single-image mode)"
    )

    args = parser.parse_args()

    # Validate model path
    if not os.path.isdir(args.model_path):
        print(f"Error: Model directory not found: {args.model_path}")
        return

    # Initialize model (this is done once!)
    print(f"\n{'='*60}")
    print(f"Initializing SmolVLM-256M-Instruct with {args.execution_provider.upper()}...")
    print(f"This may take a moment, please wait...")
    print(f"{'='*60}\n")

    verbose = args.verbose and not args.quiet
    model = SmolVLM(
        args.model_path,
        provider=args.execution_provider,
        verbose=verbose
    )

    # Check if running in single-image mode or interactive mode
    if args.image:
        # Single image mode
        if not os.path.isfile(args.image):
            print(f"Error: Image file not found: {args.image}")
            return

        result = model.generate_description(
            args.image,
            args.question,
            args.max_tokens,
            show_progress=not args.quiet
        )

        if args.quiet:
            print(result['answer'])
    else:
        # Interactive mode (no image specified)
        interactive_mode(model, args.max_tokens)


if __name__ == "__main__":
    main()
