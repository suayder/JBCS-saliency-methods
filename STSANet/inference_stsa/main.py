import argparse
import os
import time
import psutil
import tempfile

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from fvcore.nn import FlopCountAnalysis
from tqdm import tqdm

from STSA_model import STSANet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
logs = []
computeflops = True # it is just a flat to avoid compute flops at every iteration.

def video_inference(args):

    save_dir = tempfile.TemporaryDirectory()

    vram_load, _ = get_vram_usage_mb()
    model_load_time = time.time()

    model = STSANet()
    
    model.load_state_dict(torch.load(args.file_weight))

    model = model.to(device)
    model.eval()

    model_load_time = time.time() - model_load_time
    logs.append(f'model_load: {model_load_time}s')
    
    vram_shot, _ = get_vram_usage_mb()
    logs.append(f'model_vram (MB): {vram_shot-vram_load}')

    torch.backends.cudnn.benchmark = False
    # colocar para ler o video

    print (f'processing {args.video_path}', flush=True)
    video_cap = cv2.VideoCapture(args.video_path)
    if not video_cap.isOpened():
        raise IOError(f"Cannot open video file {args.video_path}")
    
    snippet = []
    times = []
    for i in tqdm(range(int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT)-args.clip_size))):
        ret, frame = video_cap.read()
        if not ret:
            print('video iteration ended')
            break

        # TODO: trabalhar no torch transform
        torch_img, img_size = torch_transform(frame)
        snippet.append(torch_img)

        if len(snippet)==args.clip_size:
            clip = torch.FloatTensor(torch.stack(snippet, dim=0)).unsqueeze(0)
            clip = clip.permute((0,2,1,3,4))
    
            smap, inference_logs = process(model, clip, args, img_size)
            times.append(inference_logs)
            
            img_save(smap, frame, save_dir.name, i)
    
            del snippet[0]
    
        l = np.array(times)
    l_sum = np.nansum(l, axis=0)
    l_mean = np.nanmean(l, axis=0)
    logs.append(f'frames_per_second {i/l_sum[0]}')
    logs.append(f'frame_inference_time {l_mean[0]}')
    logs.append(f"model_gpu_flops: {l_mean[1]}")
    logs.append(f'vram_peak(MB): {torch.cuda.max_memory_allocated()/1024**2}')
    _, vram_reserved = get_vram_usage_mb()
    logs.append(f'vram_reserved(MB): {vram_reserved}')
    
    # images to video
    images = sorted(os.listdir(save_dir.name))
    images_to_video(list(map(lambda x: os.path.join(save_dir.name, x), images)))

def torch_transform(frame):
    img_transform = transforms.Compose([
            transforms.Resize((224, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
    ])
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    sz = img.size
    img = img_transform(img)
    return img, sz

def blur(img):
    k_size = 11
    bl = cv2.GaussianBlur(img,(k_size,k_size),0)
    return torch.FloatTensor(bl)

def process(model, clip, args, img_size):
    global computeflops
    model_time = time.time()
    with torch.no_grad():
        smap = model(clip.to(device)).cpu().data[0]
    model_time = time.time() - model_time
    
    if computeflops:
        flops = FlopCountAnalysis(model, clip.to(device))
        flops = flops.total()
        computeflops = False
    else:
        flops = np.nan

    smap = smap.numpy()
    smap = cv2.resize(smap, (img_size[0], img_size[1]))
    smap = blur(smap)

    return smap, (model_time, flops)

def img_save(smap, frame, save_dir, frame_number):
    
    scaled_map = ((smap - smap.min()) * (1 / (smap.max() - smap.min()) * 255)).numpy().astype('uint8')
    scaled_map[scaled_map<178] = 0
    #overlay
    heatmap = cv2.applyColorMap(scaled_map, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(frame, 1,  heatmap, 0.3, 0)
    
    im = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    
    im.save(os.path.join(save_dir, f'{str(frame_number).zfill(5)}.png'))

def images_to_video(image_files, output_path="output.mp4", fps=30):

    first_frame = cv2.imread(image_files[0])
    if first_frame is None:
        raise ValueError("Could not read the first image.")
    height, width, layers = first_frame.shape

    # Define video codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # for .mp4 files
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img_file in image_files:
        frame = cv2.imread(img_file)
        if frame is None:
            print(f"Warning: Could not read {img_file}, skipping.")
            continue
        frame_resized = cv2.resize(frame, (width, height))  # ensure size consistency
        out.write(frame_resized)

    out.release()
    print(f"Video saved at {output_path}")

def get_ram_usage_mb():
    process = psutil.Process()
    return process.memory_info().rss / (1024 ** 2)

def get_vram_usage_mb():
    if torch.cuda.is_available():
        gpu_id = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(gpu_id) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(gpu_id) / (1024 ** 2)
        return allocated, reserved
    return 0, 0

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file_weight',default="best.pth", type=str)
    parser.add_argument('--video_path',default='video.mp4', type=str)
    parser.add_argument('--output_path',default='output_video.mp4', type=str)
    parser.add_argument('--nhead',default=4, type=int)
    parser.add_argument('--transformer_in_channel',default=32, type=int)
    parser.add_argument('--num_parts',default=4, type=int)
    parser.add_argument('--decoder_upsample',default=1, type=int)
    parser.add_argument('--num_hier',default=3, type=int)
    parser.add_argument('--clip_size',default=32, type=int)
    
    args = parser.parse_args()
    print(args)
    try:
        video_inference(args)
    finally:
        with open('inference_stats.log', 'w') as f:
            for log in logs:
                f.write(log + '\n')