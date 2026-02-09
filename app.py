#!/usr/bin/env python3
"""
SmolVLM Web Chat — Flask server with SSE streaming
"""

import argparse
import json
import os
import sys
import threading
import traceback
import uuid
from queue import Queue, Empty

from flask import Flask, render_template, request, jsonify, Response, send_from_directory

app = Flask(__name__)
SmolVLM = None  # loaded at startup from --model_path

# Global state
model = None
tasks = {}        # task_id -> Queue
tasks_lock = threading.Lock()

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
MAX_TOKENS = 256


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.form.get('prompt', '').strip()
    if not prompt:
        return jsonify({'error': 'prompt is required'}), 400

    image_path = None
    filename = None
    if 'image' in request.files:
        f = request.files['image']
        if f.filename:
            filename = f"{uuid.uuid4().hex}_{f.filename}"
            image_path = os.path.join(UPLOAD_DIR, filename)
            f.save(image_path)

    task_id = uuid.uuid4().hex
    q = Queue()

    with tasks_lock:
        tasks[task_id] = q

    # Run inference in background thread
    def run_inference():
        try:
            for chunk in model.generate_streaming(
                image_path=image_path,
                question=prompt,
                max_new_tokens=MAX_TOKENS
            ):
                q.put(chunk)
        except Exception as e:
            traceback.print_exc()
            q.put({'type': 'error', 'text': str(e)})
        finally:
            q.put(None)  # sentinel

    t = threading.Thread(target=run_inference, daemon=True)
    t.start()

    resp = {'task_id': task_id}
    if filename:
        resp['image_url'] = f'/uploads/{filename}'
    return jsonify(resp)


@app.route('/stream/<task_id>')
def stream(task_id):
    with tasks_lock:
        q = tasks.get(task_id)
    if q is None:
        return jsonify({'error': 'invalid task_id'}), 404

    def generate():
        while True:
            try:
                item = q.get(timeout=120)
            except Empty:
                yield "event: error\ndata: {\"text\":\"timeout\"}\n\n"
                break
            if item is None:
                yield "event: done\ndata: {}\n\n"
                break
            if item['type'] == 'token':
                payload = json.dumps({'text': item['text']})
                yield f"event: token\ndata: {payload}\n\n"
            elif item['type'] == 'stats':
                payload = json.dumps(item['data'])
                yield f"event: stats\ndata: {payload}\n\n"
            elif item['type'] == 'error':
                payload = json.dumps({'text': item['text']})
                yield f"event: error\ndata: {payload}\n\n"
                break

        # Cleanup
        with tasks_lock:
            tasks.pop(task_id, None)

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/clear', methods=['POST'])
def clear():
    return jsonify({'status': 'ok'})


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


def main():
    global model, SmolVLM

    parser = argparse.ArgumentParser(description="SmolVLM Web Chat Server")
    parser.add_argument('--model_path', '-m', type=str, required=True,
                        help='Path to SmolVLM model directory (contains smolvlm_app.py)')
    parser.add_argument('--execution_provider', '-e', choices=['cpu', 'neutron'],
                        default='cpu', help='Execution provider')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind')
    parser.add_argument('--port', '-p', type=int, default=5000, help='Port')
    parser.add_argument('--max_tokens', '-t', type=int, default=256,
                        help='Max tokens per response')
    args = parser.parse_args()

    # Dynamically import SmolVLM from model_path directory
    model_dir = os.path.abspath(args.model_path)
    sys.path.insert(0, model_dir)
    from smolvlm_app import SmolVLM as _SmolVLM
    SmolVLM = _SmolVLM

    global MAX_TOKENS
    MAX_TOKENS = args.max_tokens

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    print(f"Loading SmolVLM model from {args.model_path} ...")
    model = SmolVLM(args.model_path, provider=args.execution_provider, verbose=False)
    print("Model loaded.")

    print(f"Starting server on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
