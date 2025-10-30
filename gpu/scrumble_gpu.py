from glob import glob
import torch
import time
import argparse
import sys
import math 
from tqdm import tqdm
import subprocess

M10 = 2631579

def read_args():
    global M10
    args = argparse.ArgumentParser()
    args.add_argument("--interval", type=float, default=0.1)
    args.add_argument("--tensor_size", type=int, default=10, help="x 10M")
    args.add_argument("--mem_lim", type=int, default=0, help="x 10M")
    args.add_argument("--gpu_id", type=int, default=0)
    args.add_argument("--stop", action='store_true')
    return args.parse_args()

def disp_gpu_info():
    cmd = """
    nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.total,memory.free,memory.used\
    --format=csv
    """

    subprocess.run(cmd, shell=True)

def scrumble_gpu():
    args = read_args()
    global M10
    disp_gpu_info()

    tensor_size = args.tensor_size
    # tensor_size = math.sqrt(tensor_size)
    gpu_id = args.gpu_id
    interval = args.interval
    tensor_list = []

    mem_lim = args.mem_lim
    gpu_id = args.gpu_id

    # print(torch.cuda.)
    # import ipdb; ipdb.set_trace()

    with tqdm(total=mem_lim//tensor_size, desc="tensor creating...") as pbar:
        cnt = 0
        while cnt * tensor_size <= mem_lim:
            try:
                device = torch.device(f"cuda:{gpu_id}")
                tensor_list.append(torch.randn(tensor_size * M10).to(device))
                cnt += 1
                pbar.n = cnt
                pbar.update(0)
            except:
                time.sleep(interval)
        
    print("calculation")
    if not args.stop:
        while True:
            try:
                torch.matmul(tensor_list[0], tensor_list[1])
            except KeyboardInterrupt:
                break

    del tensor_list
    # tensor_list.append(torch.randn(2631579*1200).to(device))
    

if __name__ == "__main__":
    scrumble_gpu()
