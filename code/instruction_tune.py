# To avoid too much CPU usage
import os
os.environ["OMP_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4" 

import numpy as np
import torch.nn as nn
import torch, time, sys
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import nullcontext
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as ddp

from models import CustomLLaMA
from datasets import EHRLLMInstTuneDataset, EHRLLMInstTune_collate_fn

torch.backends.mha.set_fastpath_enabled(False)

def linear_decay_schedule(current_step: int, total_steps: int, warmup_steps: int):
    if current_step < warmup_steps:
        return max(0.0001, current_step / warmup_steps) 
    return max(0.1, (total_steps - current_step) / (total_steps - warmup_steps))

def train(args, model, train_data, valid_data, hyperparameter_dict):
    if args.distributed:
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
    else:
        rank = 0

    if args.gradient_accumulation_steps > 1:
        grad_acc_steps = args.gradient_accumulation_steps
        use_gradient_accumulation = True
    else:
        grad_acc_steps = 1
        use_gradient_accumulation = False
    
    epochs, lr, wd, batch_size, device = hyperparameter_dict['epochs'], hyperparameter_dict['lr'], hyperparameter_dict['wd'], hyperparameter_dict['batch_size'], hyperparameter_dict['device']

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_data, shuffle = True)
        valid_sampler = torch.utils.data.distributed.DistributedSampler(valid_data, shuffle = True)
        model_ref = model.module
    else:
        train_sampler, valid_sampler = None, None
        model_ref = model

    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = wd)

    train_collator = EHRLLMInstTune_collate_fn(model_ref.tokenizer, is_train = True)
    valid_collator = EHRLLMInstTune_collate_fn(model_ref.tokenizer, is_train = False)

    train_loader = DataLoader(train_data, batch_size, shuffle = (train_sampler is None), pin_memory=True, sampler = train_sampler, \
                              collate_fn=train_collator, drop_last = False) 
    valid_loader = DataLoader(valid_data, 1, shuffle = (valid_sampler is None), pin_memory=True, sampler = valid_sampler, \
                              collate_fn=valid_collator, drop_last = False)

    print(f"Rank {rank} len train loder:{len(train_loader)}")

    cur_num_steps = 0
    num_steps_per_epoch = len(train_loader) // grad_acc_steps
    total_steps = epochs * num_steps_per_epoch
    
    print(f"***** Epochs: {epochs} *****")
    print(f"***** Total steps: {total_steps} *****")

    warmup_steps = 0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: linear_decay_schedule(step, total_steps, warmup_steps))
    if rank == 0:
        print(f"Total steps:{total_steps}, warmup_steps:{warmup_steps}")

    scheduler.step(0)
    if rank == 0:
        print("Current lr:", optimizer.param_groups[0]['lr'])

    avg_loss, avg_det = 0, 0
    start_time = time.time()
    model.train()
    
    if args.distributed:
        dist.barrier()

    valid_hp_dict = {
        'temperature': args.temperature, 'num_beams': args.num_beams, 'max_new_token_len': args.max_new_tokens, 'min_new_token_len': args.min_new_tokens
    }
    acc_count = 0
    for epoch in range(1, epochs+1):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        
        for idx, data in enumerate(train_loader):
            with model.no_sync() if args.distributed and use_gradient_accumulation and acc_count != grad_acc_steps else nullcontext():
                loss = model(data, is_train = True, device = device, hp_dict = None)
                loss = loss / grad_acc_steps
                loss.backward()

                acc_count += 1
            
            if acc_count % grad_acc_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad()

                acc_count = 0
                cur_num_steps += 1

                scheduler.step(cur_num_steps)

            avg_loss += loss.item()
            avg_det += 1

            if rank == 0 and idx !=0 and idx % 50 == 0:
                print(f'[Train][{cur_num_steps}] Ep: {epoch} {idx:4d}/{len(train_loader):4d} loss:{avg_loss/avg_det:.4f} (Elapsed time: {time.time() - start_time:.2f}s)')
                sys.stdout.flush()
                avg_loss, avg_det = 0., 0.
        
        '''
            Validation
        '''
        if args.distributed:
            dist.barrier()

        with torch.no_grad():
            model.eval()

            if args.distributed:
                valid_sampler.set_epoch(epoch)

            for idx, data in enumerate(valid_loader):
                model(data, is_train = False, device = device, hp_dict = valid_hp_dict)
                
                if idx == 1:
                    break
            
        if args.distributed:
            dist.barrier()

        # Save the model
        if rank == 0:
            torch.save(model_ref.state_dict(), f"{args.model_save_path}/epochs_{epoch}.pt")

        cur_num_steps += 1

        model.train()

        if args.distributed:
            dist.barrier()
            
    return model

def start(args, train_data, valid_data, lr, wd, device):
    if args.distributed:
        rank = dist.get_rank()
    else:
        rank = 0

    if rank == 0:
        if not os.path.exists(args.model_save_path):
            os.makedirs(args.model_save_path)
            print(f"***** Model path:{args.model_save_path} *****")

    print(f"lr:{lr} wd:{wd}")
    hp_dict = {'epochs': args.max_epoch, 'lr':lr, 'wd':wd, 'batch_size': args.batch_size, 'device': device}
    
    model_func = args.model_func
    finetune_model = model_func(args).to(device)
    if args.distributed:
        finetune_model = ddp(finetune_model, device_ids=[device], find_unused_parameters=False)
    
    train(args, finetune_model, train_data, valid_data, hp_dict)

import datetime
def main(rank, args):
    if args.distributed:
        dist.init_process_group(backend='nccl', rank = rank, world_size = args.world_size, timeout=datetime.timedelta(seconds=18000))
        world_size = dist.get_world_size()
        print(f"rank: {rank}, world size: {world_size}, batch size: {args.batch_size}")
    device = torch.device(f'cuda:{rank}')

    train_data = EHRLLMInstTuneDataset(f"./mimic{args.dataset_version}_all_medis.txt", args.aug_data_path, is_train = True)
    valid_data = EHRLLMInstTuneDataset(f"./mimic{args.dataset_version}_all_medis.txt", args.aug_data_path, is_train = False)

    # To avoid raising error when the dataset is not divisible by world size
    if len(train_data) % args.world_size != 0:
        ori_size = len(train_data)
        copy_size = args.world_size - (len(train_data) % args.world_size)

        # Sample copy_size data and append 
        if world_size > 1: np.random.seed(0)
        copy_idx = np.random.choice(len(train_data), copy_size)
        for _idx in copy_idx:
            train_data.input_list.append(train_data.input_list[_idx])
            train_data.output_list.append(train_data.output_list[_idx])

        print(f"Rank {rank} Train data size {ori_size} -> {len(train_data)} (random idx: {copy_idx})")

    if len(valid_data) % args.world_size != 0:
        new_size = len(valid_data) - (len(valid_data) % args.world_size)
        valid_data.input_list = valid_data.input_list[:new_size]
        valid_data.output_list = valid_data.output_list[:new_size]
        if rank == 0:
            print(f"Valid data size is not divisible by world size. New size: {new_size}")

    if rank == 0:
        print(f"train: {len(train_data)}")

    start(args, train_data, valid_data, args.lr, args.wd, device)

import argparse, os
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_version', type = int, required = True) 

    parser.add_argument('--model_save_path', type=str, required=True)
    parser.add_argument('--lr', type = float, default = 2e-4) 
    parser.add_argument('--wd', type = float, default = 1e-4) 

    parser.add_argument('--max_epoch', default = 3, type = int)

    parser.add_argument('--batch_size', type=int, default=1)

    # Distributed training
    parser.add_argument('--port_num', type=str, default='12355')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    
    # Hyperparameters for validate
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--max_new_tokens', type=int, default=256) 
    parser.add_argument('--min_new_tokens', type=int, default=16) 
    parser.add_argument('--num_beams', type=int, default=4) 

    # For llama
    parser.add_argument('--llm_model', type=str) # Llama-3.1-8B-Instruct, Llama-3.1-8B

    # For augmented data
    parser.add_argument('--aug_data_path', type=str) # ./mimic3_aug_data/ or ./mimic4_aug_data/

    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16) 
    parser.add_argument('--lora_dropout', type=float, default=0.1)

    args = parser.parse_args()

    print(args)

    args.model_func = CustomLLaMA
    args.augment_method = None
    
    world_size = torch.cuda.device_count()
    args.world_size = world_size

    if world_size > 1:
        print(f"Use {world_size} GPUs")
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = args.port_num
        args.distributed = True
        args.batch_size = args.batch_size // world_size

        mp.spawn(main, nprocs=world_size, args=(args,)) # rank, args
    else:
        args.distributed = False
        main(0, args)
