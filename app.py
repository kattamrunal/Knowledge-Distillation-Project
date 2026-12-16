import ast
import base64
import io
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
NOTEBOOK_FILE = "Knowledge_DIstillation_in_Deep_Learning.ipynb"


def load_notebook(path):
    ns = {"__name__": "__nb__"}
    skip_vars = {"images", "labels", "fig", "axes", "sample_batch", "sample_labels", "preds", "train_data", "train_loader", "student", "optimizer"}
    with open(path, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        src = "".join(line for line in cell["source"] if not line.lstrip().startswith("%"))
        tree = ast.parse(src)
        tree.body = [
            n for n in tree.body
            if (isinstance(n, ast.Import) and not any(a.name.startswith("matplotlib") for a in n.names))
            or isinstance(n, (ast.ImportFrom, ast.ClassDef, ast.FunctionDef))
            or (isinstance(n, ast.Assign) and not any(
                (isinstance(t, ast.Name) and t.id in skip_vars)
                or (isinstance(t, ast.Tuple) and any(isinstance(e, ast.Name) and e.id in skip_vars for e in t.elts))
                for t in n.targets
            ))
        ]
        if tree.body:
            exec(compile(tree, path, "exec"), ns)
    return ns


nb = load_notebook(os.path.join(BASE_DIR, NOTEBOOK_FILE))
transform = nb["transform"]
test_data = nb["test_data"]
test_loader = nb["test_loader"]
train_loader = None
student = None
last_logits = None
distill_lock = threading.Lock()


def prepare_image(b64_data, auto_center=True, invert="auto"):
    img = Image.open(io.BytesIO(base64.b64decode(b64_data.split(",", 1)[-1]))).convert("L")
    arr = np.array(img)
    if invert is True or (invert == "auto" and np.mean([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]) > 127):
        img = ImageOps.invert(img)
        arr = 255 - arr
    if not auto_center:
        return img.resize((28, 28), Image.Resampling.BILINEAR)
    ys, xs = np.where(arr > 18)
    if len(xs) == 0:
        return Image.new("L", (28, 28), 0)
    crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    scale = 20.0 / max(crop.size)
    dw, dh = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
    box = Image.new("L", (28, 28), 0)
    box.paste(crop.resize((dw, dh), Image.Resampling.BILINEAR), ((28 - dw) // 2, (28 - dh) // 2))
    b = np.array(box, dtype=np.float32)
    s = float(b.sum())
    if s > 0:
        yy, xx = np.mgrid[0:28, 0:28]
        dx, dy = round(13.5 - float((xx * b).sum()) / s), round(13.5 - float((yy * b).sum()) / s)
        out = Image.new("L", (28, 28), 0)
        out.paste(box, (dx, dy))
        return out
    return box


def logits_payload(logits, temp, latency_ms, preview_img=None):
    pred = int(logits.argmax(dim=1).item())
    probs = torch.softmax(logits, dim=1)[0]
    soft_probs = torch.softmax(logits / max(0.1, float(temp)), dim=1)[0]
    res = {
        "prediction": pred,
        "confidence": float(probs[pred].item()),
        "probabilities": [float(p) for p in probs],
        "soft_probabilities": [float(p) for p in soft_probs],
        "logits": [float(v) for v in logits[0]],
        "latency_ms": latency_ms,
    }
    if preview_img is not None:
        res["preview_pixels"] = np.array(preview_img, dtype=np.uint8).flatten().tolist()
    return res


def predict_image(img, temp):
    global last_logits
    t0 = time.perf_counter()
    x = transform(img).unsqueeze(0)
    _ = nb["predict"](student, x)
    with torch.no_grad():
        last_logits = student(x)
    return logits_payload(last_logits, temp, round((time.perf_counter() - t0) * 1000, 3), img)


def per_class_acc(model):
    cc, ct = [0] * 10, [0] * 10
    with torch.no_grad():
        for x, y in test_loader:
            m = nb["predict"](model, x) == y
            for d in range(10):
                mask = y == d
                ct[d] += int(mask.sum().item())
                cc[d] += int((m & mask).sum().item())
    return sum(cc), sum(ct), [round(cc[d] / ct[d] * 100, 2) for d in range(10)]


def run_evaluation():
    t0 = time.perf_counter()
    acc = round(float(nb["evaluate"](student, test_loader, "Student")), 2)
    correct, total, per_class = per_class_acc(student)
    return {"accuracy": acc, "correct": correct, "total": total, "duration_ms": round((time.perf_counter() - t0) * 1000, 1), "per_class": per_class}


def stream_distillation(emit):
    global train_loader, student
    if train_loader is None:
        tr_data = nb["datasets"].MNIST(root=os.path.join(BASE_DIR, "data"), train=True, download=False, transform=transform)
        train_loader = nb["DataLoader"](tr_data, batch_size=64, shuffle=True)

    t0 = time.perf_counter()
    total_batches = len(train_loader)
    T, alpha = float(nb["temperature"]), float(nb["alpha"])
    emit({"stage": "init", "total_batches": total_batches, "temperature": T, "alpha": alpha})

    t_model = nb["TeacherMLP"](hidden1=512, hidden2=256)
    s_model = nb["StudentMLP"](hidden=128)
    orig_kl, orig_ce = nb["kl_loss"], nb["ce_loss"]
    stats = {"soft": 0.0, "hard": 0.0, "soft_sum": 0.0, "hard_sum": 0.0, "total_sum": 0.0, "n": 0}

    def kl_hook(a, b):
        v = orig_kl(a, b)
        stats["soft"] = float(v.item()) * (T ** 2)
        return v

    def ce_hook(a, b):
        v = orig_ce(a, b)
        h = float(v.item())
        stats["hard"] = h
        stats["n"] += 1
        stats["soft_sum"] += stats["soft"]
        stats["hard_sum"] += h
        stats["total_sum"] += alpha * stats["soft"] + (1.0 - alpha) * h
        return v

    class TrackedLoader:
        def __init__(self, stage, capture=False):
            self.stage, self.capture = stage, capture

        def __len__(self):
            return total_batches

        def __iter__(self):
            for i, (x, y) in enumerate(train_loader, 1):
                yield x, y
                if i == 1 or i % 25 == 0 or i == total_batches:
                    payload = {"stage": self.stage, "batch": i, "total": total_batches, "pct": round(i / total_batches * 100, 1)}
                    if self.capture and stats["n"] > 0:
                        n = stats["n"]
                        payload.update({
                            "soft_loss": round(stats["soft_sum"] / n, 4),
                            "hard_loss": round(stats["hard_sum"] / n, 4),
                            "total_loss": round(stats["total_sum"] / n, 4),
                            "batch_loss": round(alpha * stats["soft"] + (1.0 - alpha) * stats["hard"], 4),
                        })
                        if i == 1 or i % 50 == 0 or i == total_batches:
                            with torch.no_grad():
                                payload["digit"] = int(y[0].item())
                                payload["t_soft"] = [round(float(v), 4) for v in torch.softmax(t_model(x[:1]) / T, dim=1)[0]]
                                payload["s_soft"] = [round(float(v), 4) for v in torch.softmax(s_model(x[:1]) / T, dim=1)[0]]
                    emit(payload)

    try:
        nb["train_teacher"](t_model, TrackedLoader("teacher"), epochs=1)
        t_acc = round(float(nb["evaluate"](t_model, test_loader, "Teacher")), 2)
        emit({"stage": "teacher_done", "teacher_acc": t_acc})

        nb["optimizer"] = torch.optim.Adam(s_model.parameters(), lr=1e-3)
        nb["kl_loss"] = kl_hook
        nb["ce_loss"] = ce_hook
        nb["distill"](s_model, t_model, TrackedLoader("distill", capture=True), epochs=1)

        s_acc = round(float(nb["evaluate"](s_model, test_loader, "Student (Distilled)")), 2)
        s_model.eval()
        student = s_model
        _, _, t_per_class = per_class_acc(t_model)
        _, _, s_per_class = per_class_acc(s_model)
        epoch_loss = round(stats["total_sum"] / max(1, stats["n"]), 4)
        emit({"stage": "done", "teacher_acc": t_acc, "student_dist_acc": s_acc, "epoch_loss": epoch_loss, "teacher_per_class": t_per_class, "student_per_class": s_per_class, "duration_s": round(time.perf_counter() - t0, 2)})
    finally:
        nb["kl_loss"], nb["ce_loss"] = orig_kl, orig_ce


def get_samples(count=12):
    items = []
    for idx in random.sample(range(len(test_data)), min(count, len(test_data))):
        raw = test_data.data[idx].numpy()
        img = Image.fromarray(raw, mode="L")
        res = predict_image(img, nb["temperature"])
        items.append({"index": idx, "label": int(test_data.targets[idx].item()), **res})
    return items


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, rel_path):
        rel = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
        full = os.path.realpath(os.path.join(FRONTEND_DIR, rel))
        if not full.startswith(os.path.realpath(FRONTEND_DIR)) or not os.path.isfile(full):
            return self.send_error(404)
        mime = {".html": "text/html", ".css": "text/css", ".js": "application/javascript"}.get(os.path.splitext(full)[1].lower(), "application/octet-stream")
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self._send_json({}, 204)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/info":
            s_params = sum(p.numel() for p in (student or nb["StudentMLP"](hidden=128)).parameters())
            self._send_json({
                "status": "connected",
                "notebook": NOTEBOOK_FILE,
                "distilled_ready": student is not None,
                "student_params": s_params,
                "teacher_params": sum(p.numel() for p in nb["teacher"].parameters()),
                "temperature": nb["temperature"],
                "alpha": nb["alpha"],
                "test_samples": len(test_data),
            })
        elif path in ("/api/samples", "/api/evaluate"):
            if student is None:
                return self._send_json({"error": "Run distillation first"}, 409)
            self._send_json({"samples": get_samples(12)} if path == "/api/samples" else run_evaluation())
        elif path == "/api/distill":
            if not distill_lock.acquire(blocking=False):
                return self._send_json({"error": "Distillation already running"}, 409)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                stream_distillation(lambda ev: (self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode()), self.wfile.flush()))
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                distill_lock.release()
        else:
            self._serve_file(path)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self._send_json({"error": "Not found"}, 404)
        if student is None:
            return self._send_json({"error": "Run distillation first"}, 409)
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            temp = float(data.get("temperature", nb["temperature"]))
            if data.get("recompute") and last_logits is not None:
                return self._send_json(logits_payload(last_logits, temp, 0.0))
            if "sample_index" in data:
                img = Image.fromarray(test_data.data[int(data["sample_index"])].numpy(), mode="L")
            elif "image" in data:
                img = prepare_image(data["image"], auto_center=bool(data.get("auto_center", True)), invert=data.get("invert", "auto"))
            else:
                return self._send_json({"error": "Provide 'image', 'sample_index', or 'recompute'"}, 400)
            self._send_json(predict_image(img, temp))
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 8000))
    print(f"Loaded {NOTEBOOK_FILE} -> http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
