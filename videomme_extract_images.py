import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from decord import VideoReader, cpu
from tqdm import tqdm
import numpy as np
import clip

# ================= Dataset：仅做等间隔采样（默认 2fps） =================
class VideoDataset(Dataset):
    def __init__(self, video_folder, question_file, processor, fps=2):
        self.video_folder = video_folder
        self.questions = json.load(open(question_file, "r"))
        self.processor = processor
        self.fps = fps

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
        qid = s.get("question_id", str(idx))  # 兼容无 question_id 的情况

        # 找视频
        video_path = None
        for ext in [".mp4", ".webm", ".avi", ".mov", ".mkv"]:
            p = os.path.join(self.video_folder, f"{video_name}{ext}")
            if os.path.exists(p):
                video_path = p
                break
        if video_path is None:
            raise FileNotFoundError(f"Video file not found: {video_name}")

        frame_idx, total_frame_num = self.sample_indices(video_path)
        return {
            "video_name": video_name,
            "video_path": video_path,
            "frame_idx": frame_idx,          # 原始帧索引
            "question_id": qid,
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
    parser.add_argument('--video_folder', default='./datasets/VideoMME/data/')
    parser.add_argument('--question_file', default='./datasets/VideoMME/videomme.json')
    parser.add_argument('--output_dir', default='./videomme_feature_2fps', help="保存 question_id.npy 的目录")
    parser.add_argument('--fps', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    run_inference(args)