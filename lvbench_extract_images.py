import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from decord import VideoReader, cpu
from tqdm import tqdm
import numpy as np
import clip

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from decord import VideoReader, cpu
from tqdm import tqdm
import numpy as np
import clip

import os
import json
import re
from torch.utils.data import Dataset
from decord import VideoReader, cpu


class VideoDataset(Dataset):
    def __init__(self, video_folder, question_file, processor, fps=2):
        self.video_folder = video_folder
        self.processor = processor
        self.fps = fps
        self.questions = self._load_and_flatten_new_structure(question_file)

    # —— 把 (A)/(B)/(C)/(D) 改为  A  B （不加句点）——
    @staticmethod
    def _normalize_mc_options(q_text: str) -> str:
        # 行首或换行后出现的 (A)/(B) 等替换为 "A "
        pattern = re.compile(r'(^|\n)\s*[\(（]\s*([A-Da-d])\s*[\)）]\s*[\.\s]*')
        return pattern.sub(lambda m: f"{m.group(1)}{m.group(2).upper()} ", q_text)

    @staticmethod
    def _load_jsonl_or_array(path):
        """只针对新结构文件：支持 JSON 数组或 JSON Lines（每行一个对象）。"""
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            return []

        # 先尝试整体解析（数组或单对象）
        try:
            obj = json.loads(text)
            return [obj] if isinstance(obj, dict) else obj
        except json.JSONDecodeError:
            pass

        # 回退为逐行解析
        items = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
        return items

    def _load_and_flatten_new_structure(self, question_file):
        """
        只接受新结构：
        { "key": <video_id>, "type": "...", "qa": [ { "uid": "...", "question": "...", "answer": "A" }, ... ] }
        展平成“每题一条”，并把题目里的 (A)(B) 前缀改成 A B。
        """
        entries = self._load_jsonl_or_array(question_file)
        flat = []
        for entry in entries:
            if not isinstance(entry, dict) or "key" not in entry or "qa" not in entry:
                # 不是新结构就忽略
                continue
            vid = entry["key"]
            for qa in entry.get("qa", []):
                qtext = qa.get("question", "")
                qtext = self._normalize_mc_options(qtext)
                flat.append({
                    "videoID": vid,                    # 下游保持使用 videoID
                    "question_id": qa.get("uid"),      # 或者用 qa.get("id")
                    "question": qtext,                 # 已把 (A)(B) … 改为 A  B …
                    "answer": qa.get("answer"),        # 已是 'A'/'B'/'C'/'D'
                })
        return flat

    def __len__(self):
        return len(self.questions)

    def sample_indices(self, video_path):
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total_frame_num = len(vr)
        avg_fps = float(vr.get_avg_fps() or 0.0)
        avg_fps = max(avg_fps, 1e-6)
        step = max(int(round(avg_fps / self.fps)), 1)  # 每 self.fps 取一帧
        frame_idx = list(range(0, total_frame_num, step))
        return frame_idx, total_frame_num

    def __getitem__(self, idx):
        s = self.questions[idx]
        video_name = s["videoID"]
        qid = s.get("question_id") or str(idx)

        # 找视频；找不到就抛出 IndexError，方便外层 try/except 跳过本样本
        video_path = None
        for ext in [".mp4", ".webm", ".avi", ".mov", ".mkv"]:
            p = os.path.join(self.video_folder, f"{video_name}{ext}")
            if os.path.exists(p):
                video_path = p
                break
        if video_path is None:
            raise IndexError(f"Skip: video file not found for {video_name}")

        frame_idx, total_frame_num = self.sample_indices(video_path)
        return {
            "video_name": video_name,
            "video_path": video_path,
            "frame_idx": frame_idx,
            "question_id": qid,
            "question": s.get("question"),
            "answer": s.get("answer"),
            "total_frames": total_frame_num,
        }

def collate_fn(x):
    return x

# ================= 主流程：2fps 提特征并保存（JSON） =================
def run_inference(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = VideoDataset(args.video_folder, args.question_file, preprocess, fps=args.fps)
    dl = DataLoader(dataset, batch_size=1, num_workers=args.num_workers, collate_fn=collate_fn)

    for batch in tqdm(dl):
        item = batch[0]
        vid = item["video_name"]
        qid = item["question_id"]
        video_path = item["video_path"]
        frame_idx = item["frame_idx"]

        out_path = os.path.join(args.output_dir, f"{vid}.json")
        if os.path.exists(out_path):
            print(f"[SKIP] {qid} 已存在，跳过")
            continue

        feats_dict = {}  # {"frame_idx(str)": [feat...]}

        try:
            vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        except Exception as e:
            print(f"[WARN] cannot open {video_path}: {e}")
            continue

        with torch.no_grad():
            for fidx in frame_idx:
                try:
                    # 读取该帧
                    arr = vr.get_batch([fidx]).asnumpy()[0]      # (H, W, C)
                    img = Image.fromarray(arr)
                    # 预处理 + 编码
                    tensor = preprocess(img).unsqueeze(0).to(device)  # (1,3,224,224)
                    feat = model.encode_image(tensor)                 # (1, D)
                    feat = feat.float().cpu().numpy()[0].tolist()     # -> list
                    feats_dict[str(fidx)] = feat
                except Exception:
                    # 单帧失败跳过
                    continue

        if not feats_dict:
            print(f"[WARN] {vid} 无可用帧，跳过")
            continue

        # 仅保存 {frame_idx_str: feature_vector_list}
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(feats_dict, f)  # 如需可读性可加 indent=2
        except Exception as e:
            print(f"[ERR] 写入 {out_path} 失败: {e}")
            continue

        print(f"{qid} | saved {len(feats_dict)} feats -> {out_path}")

    print(f"Done -> {args.output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_folder', default='./datasets/LVBench/data/all_videos/')
    parser.add_argument('--question_file', default='./datasets/LVBench/data/video_info.meta.jsonl')
    parser.add_argument('--output_dir', default='./lvbench_feature_2fps', help="保存 question_id.npy 的目录")
    parser.add_argument('--fps', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()

    run_inference(args)