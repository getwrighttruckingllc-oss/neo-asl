import json
import os
import re
import time
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import BartConfig, BartModel


class _SignBartProjection(nn.Module):
    def __init__(self, num_joints: int, d_model: int):
        super().__init__()
        self.proj_x1 = nn.Linear(num_joints, d_model)
        self.proj_y1 = nn.Linear(num_joints, d_model)

    def forward(self, x_coords: torch.Tensor, y_coords: torch.Tensor):
        return self.proj_x1(x_coords), self.proj_y1(y_coords)


class _SignBartClassifier(nn.Module):
    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        self.out_proj = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor):
        return self.out_proj(x)


class _SignBartNet(nn.Module):
    def __init__(self, cfg_dict: dict):
        super().__init__()
        num_joints = len(cfg_dict.get("joint_idx", [])) or 48
        d_model = int(cfg_dict.get("d_model", 128))
        num_classes = len(cfg_dict.get("id2label", {})) or 100

        bart_cfg = BartConfig(
            vocab_size=int(cfg_dict.get("vocab_size", 4)),
            max_position_embeddings=int(cfg_dict.get("max_position_embeddings", 256)),
            encoder_layers=int(cfg_dict.get("encoder_layers", 2)),
            encoder_ffn_dim=int(cfg_dict.get("encoder_ffn_dim", 256)),
            encoder_attention_heads=int(cfg_dict.get("encoder_attention_heads", 16)),
            decoder_layers=int(cfg_dict.get("decoder_layers", 2)),
            decoder_ffn_dim=int(cfg_dict.get("decoder_ffn_dim", 256)),
            decoder_attention_heads=int(cfg_dict.get("decoder_attention_heads", 16)),
            d_model=d_model,
            activation_function=cfg_dict.get("activation_function", "gelu"),
            dropout=float(cfg_dict.get("dropout", 0.0)),
            attention_dropout=float(cfg_dict.get("attention_dropout", 0.0)),
            activation_dropout=float(cfg_dict.get("activation_dropout", 0.1)),
            pad_token_id=int(cfg_dict.get("pad_token_id", 1)),
            bos_token_id=int(cfg_dict.get("bos_token_id", 0)),
            eos_token_id=int(cfg_dict.get("eos_token_id", 2)),
            decoder_start_token_id=int(cfg_dict.get("decoder_start_token_id", 2)),
        )
        bart = BartModel(bart_cfg)
        self.encoder = bart.encoder
        self.decoder = bart.decoder
        self.projection = _SignBartProjection(num_joints, d_model)
        self.classification_head = _SignBartClassifier(d_model, num_classes)

    def forward(self, x_coords: torch.Tensor, y_coords: torch.Tensor) -> torch.Tensor:
        enc_in, dec_in = self.projection(x_coords, y_coords)
        enc_out = self.encoder(inputs_embeds=enc_in)
        dec_out = self.decoder(
            inputs_embeds=dec_in,
            encoder_hidden_states=enc_out.last_hidden_state,
        )
        pooled = dec_out.last_hidden_state.mean(dim=1)
        return self.classification_head(pooled)


class SignBartEngine:
    """CPU-only SignBart-ASL-100 inference engine (zero GPU VRAM)."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.is_ready = False
        self.classes: list[str] = []
        self.id2label: dict[int, str] = {}
        self.num_joints = 48
        self.net: _SignBartNet | None = None
        self._load()

    def _load(self):
        cfg_path = os.path.join(self.model_dir, "config.json")
        weights_path = os.path.join(self.model_dir, "model.safetensors")
        if not (os.path.isfile(cfg_path) and os.path.isfile(weights_path)):
            return
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.num_joints = len(cfg.get("joint_idx", [])) or 48
        raw_map = cfg.get("id2label", {})
        self.id2label = {int(k): str(v) for k, v in raw_map.items()}
        self.classes = [self.id2label[i] for i in sorted(self.id2label.keys())]

        net = _SignBartNet(cfg)
        state = load_file(weights_path, device="cpu")
        net.load_state_dict(state, strict=True)
        net.eval()
        self.net = net
        self.is_ready = True

    @staticmethod
    def _clean_label(raw: str) -> str:
        return re.sub(r"\d+$", "", raw).strip()

    def predict(self, frames_126: list[list[float]]) -> dict:
        if not self.is_ready or self.net is None:
            return {"ok": False, "error": "SignBart model not loaded"}
        if not frames_126:
            return {"ok": False, "error": "No frames provided"}

        t_len = len(frames_126)
        x_arr = torch.zeros((1, t_len, self.num_joints), dtype=torch.float32)
        y_arr = torch.zeros((1, t_len, self.num_joints), dtype=torch.float32)

        # If 96 floats (48 Holistic joints x 2: 6 pose + 21 left + 21 right), load directly.
        # Otherwise fall back to 126-float 2-hand vector.
        for t, vec in enumerate(frames_126):
            if len(vec) == 96:
                for j in range(min(48, self.num_joints)):
                    x_arr[0, t, j] = float(vec[j * 2])
                    y_arr[0, t, j] = float(vec[j * 2 + 1])
            else:
                for j in range(min(42, self.num_joints)):
                    base = j * 3
                    if base + 1 < len(vec):
                        x_arr[0, t, j] = float(vec[base])
                        y_arr[0, t, j] = float(vec[base + 1])

        with torch.no_grad():
            logits = self.net(x_arr, y_arr)
            probs = torch.softmax(logits, dim=-1)[0]
            top_vals, top_idxs = torch.topk(probs, k=min(3, probs.shape[0]))

        top3 = []
        for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            raw = self.id2label.get(int(idx), str(idx))
            top3.append({
                "label": self._clean_label(raw),
                "raw_label": raw,
                "confidence": round(float(val), 4),
            })

        best = top3[0]
        return {
            "ok": True,
            "label": best["label"],
            "raw_label": best["raw_label"],
            "confidence": best["confidence"],
            "top3": top3,
        }


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    eng = SignBartEngine(os.path.join(base, "models", "signbart_asl_100"))
    t0 = time.perf_counter()
    res = eng.predict([[0.0] * 126 for _ in range(16)])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"READY={eng.is_ready} CLASSES={len(eng.classes)} MS={dt_ms:.1f} RES={res}")
