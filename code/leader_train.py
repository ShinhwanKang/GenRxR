import os
# To avoid too much CPU usage
os.environ["OMP_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "4" 
os.environ["NUMEXPR_NUM_THREADS"] = "4" 

import time, torch, sys
import pandas as pd
import numpy as np
import torch.nn as nn
import torch, dill
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import nullcontext
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as ddp

from models import LEADER_TEACHER
from utils import compute_ddi
from metrics import multi_label_metric, macro_metric
from datasets import get_finetune_dataset, LEADERDataset, LEADER_collate_fn

torch.backends.mha.set_fastpath_enabled(False)

def constant_scheduler():
    return 1.0

def train(args, model, train_data, valid_data, ddi_A, hyperparameter_dict):
    if args.distributed:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank)
    else:
        rank = 0
        world_size = 1

    if args.gradient_accumulation_steps > 1:
        grad_acc_steps = args.gradient_accumulation_steps
        use_gradient_accumulation = True
    else:
        grad_acc_steps = 1
        use_gradient_accumulation = False
    
    lr, wd, batch_size, epochs, device = hyperparameter_dict['lr'], hyperparameter_dict['wd'], hyperparameter_dict['batch_size'], hyperparameter_dict['epochs'], hyperparameter_dict['device']
    
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_data, shuffle = True)
        valid_sampler = torch.utils.data.distributed.DistributedSampler(valid_data, shuffle = False)
        model_ref = model.module
    else:
        train_sampler, valid_sampler = None, None
        model_ref = model

    if args.llm_weight_decay == -1:
        optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = wd)
    else:
        llm_params, other_params = [], []
        for n, p in model_ref.named_parameters():
            if "llm_decoder" in n:
                llm_params.append(p)
            else:
                other_params.append(p)
        print(f"LLM params:{len(llm_params)}, Other params:{len(other_params)}")

        optimizer = torch.optim.AdamW([
            {'params': other_params, 'lr': lr, 'weight_decay': wd},
            {'params': llm_params, 'lr': lr, 'weight_decay': args.llm_weight_decay}])
    
    train_collator = LEADER_collate_fn(model_ref.tokenizer, model_ref.diag_voc, model_ref.proc_voc, model_ref.medi_voc, is_train = True)
    valid_collator = LEADER_collate_fn(model_ref.tokenizer, model_ref.diag_voc, model_ref.proc_voc, model_ref.medi_voc, is_train = False)

    train_loader = DataLoader(train_data, batch_size, shuffle = (train_sampler is None), pin_memory=True, sampler = train_sampler, \
                              collate_fn=train_collator, drop_last = False) 
    valid_batch_size = args.valid_batch_size
    valid_loader = DataLoader(valid_data, valid_batch_size, shuffle = False, pin_memory=True, drop_last=False, sampler = valid_sampler, \
                              collate_fn=valid_collator)
    print(f"Rank {rank} len train loder, valid_loader:{len(train_loader)}/{len(valid_loader)}")
    
    # LEADER: 2e-4, maximum input length: 2048, batch size 32, max training steps: 3000/4000
    cur_num_steps = 0
    num_steps_per_epoch = len(train_loader) // grad_acc_steps
    total_steps = num_steps_per_epoch * epochs
    if args.dataset_version == 3:
        total_steps = 3000
    elif args.dataset_version == 4:
        total_steps = 4000

    valid_step = args.valid_step

    best_perf = -1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: constant_scheduler())
    if rank == 0:
        print(f"Total steps:{total_steps}")

    scheduler.step(0)
    if rank == 0:
        print("Current lr:", optimizer.param_groups[0]['lr'])

    avg_loss, avg_det = 0, 0
    start_time = time.time()
    valid_sub_info = valid_data.sub_info
    model.train()
    
    sigmoid_func = torch.nn.Sigmoid()

    if args.distributed:
        dist.barrier()

    finish_flag = False
    acc_count = 0
    for epoch in range(1, epochs+1):
        if finish_flag:
            break

        if args.distributed:
            train_sampler.set_epoch(epoch)
        
        for idx, data in enumerate(train_loader):
            if cur_num_steps == total_steps:
                finish_flag = True
                if args.distributed:
                    dist.barrier()
                break

            with model.no_sync() if args.distributed and use_gradient_accumulation and acc_count != grad_acc_steps else nullcontext():
                loss = model(data, device, is_train = True)
                loss = loss / grad_acc_steps
                loss.backward()

                acc_count += 1

            if acc_count % grad_acc_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad()
                
                acc_count = 0
                cur_num_steps += 1

            avg_loss += loss.item()
            avg_det += 1

            if rank == 0 and idx !=0 and idx % 10 == 0:
                print(f'Rank: {rank} [Train] Ep: {epoch} {idx:4d}/{len(train_loader):4d} bce:{avg_loss/avg_det:.4f}')
                sys.stdout.flush()
                avg_loss, avg_det = 0., 0.

            '''
                Validation step
            '''      
            if cur_num_steps != 0 and cur_num_steps % valid_step == 0 and acc_count == 0:
                if args.distributed:
                    dist.barrier()

                print(f"Rank: {rank} Elapsed time for train step:{time.time()-start_time}")

                ja_list, prauc_list, f1_list = [], [], []
                with torch.no_grad():
                    model.eval()

                    if args.distributed:
                        dist.barrier()

                    valid_start = time.time()
                    gt_y, y_pred_onehot = [], []

                    if args.distributed:
                        valid_sampler.set_epoch(epoch)
                    for valid_idx, data in enumerate(valid_loader):
                        start = time.time()
                        
                        logits = model(data, device, is_train = False) 
                        logits = sigmoid_func(logits)

                        logits = logits.float()
                        logits = logits.cpu().float().numpy()
                        flatten_y_pred = []
                        for _logit in logits:
                            _logit = (_logit > 0.5)
                            flatten_y_pred.append(_logit)
                        y_pred_onehot.extend(flatten_y_pred)
                            
                        one_hot_flatten_y = torch.tensor(data['labels_one_hot']).to(device)
                        gt_y.append(one_hot_flatten_y)

                        if rank == 0:
                            print(f"Rank: {rank} {valid_idx}/{len(valid_loader)} {len(logits)} {len(one_hot_flatten_y)} Elapsed time for ONE validation step:{time.time()-start}")
                        sys.stdout.flush()

                        if args.distributed and valid_idx % 5 == 0:
                            dist.barrier()

                    gt_y = torch.cat(gt_y, dim = 0).to(rank)

                    y_pred = torch.tensor(y_pred_onehot).to(rank)

                    if args.distributed:
                        dist.barrier()

                    if args.distributed:                         
                        gathered_gt_y = [torch.zeros_like(gt_y).to(rank) for _ in range(world_size)]
                        dist.all_gather(gathered_gt_y, gt_y)
                        gathered_gt_y = torch.cat(gathered_gt_y, dim = 0)
                        gathered_gt_y = gathered_gt_y.detach().cpu().float().numpy()

                        gathered_y_pred = [torch.zeros_like(torch.tensor(y_pred)).to(rank) for _ in range(world_size)]
                        dist.all_gather(gathered_y_pred, y_pred)
                        gathered_y_pred = torch.cat(gathered_y_pred, dim = 0)
                        gathered_y_pred = gathered_y_pred.detach().cpu().numpy()
                    else:
                        gathered_gt_y = gt_y.detach().cpu().float().numpy()
                        gathered_y_pred = y_pred.detach().cpu().numpy()

                    if args.distributed:
                        dist.barrier()

                    start = time.time()
                    for _idx in set(valid_sub_info):
                        partial_y_pred = gathered_y_pred[valid_sub_info == _idx]
                        partial_valid_y = gathered_gt_y[valid_sub_info == _idx]

                        ja, prauc, _, _, avg_f1 = multi_label_metric(
                            partial_valid_y, partial_y_pred, None
                        )
                        ja_list.append(ja)
                        prauc_list.append(prauc)
                        f1_list.append(avg_f1)

                    all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(gathered_y_pred, ddi_A)
                    if all_cnt == 0:
                        ddi_rate = 0
                    else:
                        ddi_rate = dd_cnt / all_cnt
                    
                    all_macro_ja, all_macro_f1, all_macro_prauc = macro_metric(gathered_gt_y, gathered_y_pred, None)

                    if rank == 0:
                        print("Ep[{}]({})\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(epoch, cur_num_steps, 0., np.mean(ja_list), np.mean(f1_list), 0., ddi_rate, med_cnt/visit_cnt, all_macro_ja, all_macro_f1, all_macro_prauc))
                        print(f"Elapsed time for validation:{time.time()-valid_start}")
                        sys.stdout.flush()
                    
                    # Save the model
                    if args.save_model and rank == 0:
                        torch.save(model_ref.state_dict(), f"{args.model_save_path}/model_{np.mean(ja_list):.5f}_{np.mean(f1_list):.5f}_{ddi_rate:.5f}_{med_cnt/visit_cnt:.3f}_{all_macro_ja:.5f}_{all_macro_f1:.5f}.pt")

                    if args.distributed:
                        dist.barrier()

                    if np.mean(ja_list) > best_perf:
                        best_perf = np.mean(ja_list)

                    model.train()

                    if args.distributed:
                        dist.barrier()

            if args.distributed:
                dist.barrier()
    
    return model, best_perf

def start(args, train_data, valid_data, ddi_A, diag_voc, proc_voc, medi_voc, lr, wd, device):
    if args.distributed:
        rank = dist.get_rank()
    else:
        rank = 0

    if args.save_model and rank == 0:
        if not os.path.exists(args.model_save_path):
            os.makedirs(args.model_save_path)
            print(f"***** Model path:{args.model_save_path} *****")
    else:
        args.model_save_path = None

    print(f"lr:{lr} wd:{wd}")

    model_func = args.model_func
    finetune_model = model_func(args, diag_voc, proc_voc, medi_voc).to(device)

    if args.distributed:
        finetune_model = ddp(finetune_model, device_ids=[device], find_unused_parameters = False)
        
    hp_dict = {'lr':lr, 'wd':wd, 'epochs':args.epochs, 'batch_size': args.batch_size, 'device': device}

    best_model, best_valid_ja = train(args, finetune_model, train_data, valid_data, ddi_A, hp_dict)

import datetime
def main(rank, args):
    if args.distributed:
        dist.init_process_group(backend='nccl', rank = rank, world_size = args.world_size, timeout=datetime.timedelta(seconds=18000))
        world_size = dist.get_world_size()
        print(f"rank: {rank}, world size: {world_size}, batch size: {args.batch_size}")
    device = torch.device(f'cuda:{rank}')
    
    ROOT_PATH = ".."
    INPUT_DATA_PATH = f"{ROOT_PATH}/processed_data/mimic{args.dataset_version}"
    
    table_data = pd.read_pickle(f'{INPUT_DATA_PATH}/records_table.pkl')

    if args.dataset_version == 3:
        table_data = table_data[['SUBJECT_ID', 'HADM_ID', 'ICD9_TEXT', 'ATC3', 'PRO_TEXT']]
    
    elif args.dataset_version == 4:
        table_data = table_data[['SUBJECT_ID', 'HADM_ID', 'ICD_TEXT', 'ATC3', 'PRO_TEXT']]

    subject_id_list = table_data['SUBJECT_ID'].unique().tolist()

    ## data split
    split_point = int(len(subject_id_list) * 2 / 3)
    train_sub_ids = subject_id_list[:split_point]
    eval_len = int(len(subject_id_list[split_point:]) / 2)
    test_sub_ids = subject_id_list[split_point:split_point + eval_len]
    val_sub_ids = subject_id_list[split_point+eval_len:]

    print(len(train_sub_ids), len(val_sub_ids), len(test_sub_ids))

    vocabs = dill.load(open(f'{INPUT_DATA_PATH}/voc_final.pkl', "rb"))
    diag_voc, proc_voc, medi_voc = vocabs["diag_voc"], vocabs["pro_voc"], vocabs["med_voc"]
    ddi_A = dill.load(open(f"{INPUT_DATA_PATH}/ddi_A_final.pkl", "rb"))

    train_data, valid_data, _, med_cnt = get_finetune_dataset(args, table_data, train_sub_ids, val_sub_ids, test_sub_ids, diag_voc, proc_voc, medi_voc)
    
    if len(train_data['X']) % args.world_size != 0:
        ori_size = len(train_data['X'])
        copy_size = args.world_size - (len(train_data['X']) % args.world_size)

        # Sample copy_size data and append 
        if world_size > 1: np.random.seed(0)
        copy_idx = np.random.choice(len(train_data['X']), copy_size)
        for _idx in copy_idx:
            train_data['X'].append(train_data['X'][_idx])
            train_data['y'].append(train_data['y'][_idx])
            train_data['weights'].append(train_data['weights'][_idx])

        print(f"Rank {rank} Train data size {ori_size} -> {len(train_data['X'])} (random idx: {copy_idx})")

    if len(valid_data['X']) % args.world_size != 0:
        new_size = len(valid_data['X']) - (len(valid_data['X']) % args.world_size)
        valid_data['X'] = valid_data['X'][:new_size]
        valid_data['y'] = valid_data['y'][:new_size]
        valid_data['sub_info'] = valid_data['sub_info'][:new_size]
        valid_data['single_flag'] = valid_data['single_flag'][:new_size]
        if rank == 0:
            print(f"Valid data size is not divisible by world size. New size: {new_size}")
    
    print(f"Rank: {rank} Data loading...")
    train_data = LEADERDataset(train_data, diag_voc, proc_voc, medi_voc, is_train = True, max_history_len=args.max_history_len)
    valid_data = LEADERDataset(valid_data, diag_voc, proc_voc, medi_voc, is_train = False,max_history_len=args.max_history_len)
    
    if rank == 0:
        print(f"train: {len(train_data)}, valid: {len(valid_data)}")

    start(args, train_data, valid_data, ddi_A, diag_voc, proc_voc, medi_voc, args.lr, args.wd, device)


import argparse, os
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_version', type = int, required = True)

    parser.add_argument('--lr', type = float, default = 2e-4) 
    parser.add_argument('--wd', type = float, default = 0) 
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--valid_step', default = 1000, type = int) 
    parser.add_argument('--batch_size', type=int, default=1) 
    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--model_save_path', type=str, required=True)

    # Distributed training
    parser.add_argument('--port_num', type=str, default='12355')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    
    # Hyperparameters for validate
    parser.add_argument('--valid_batch_size', type=int, default=8)

    # For encoder
    parser.add_argument('--max_history_len', type=int, default=3)

    # For llama
    parser.add_argument('--llm_model', type=str, default='Llama-3.1-8B-Instruct') # Llama-3.1-8B-Instruct, Llama-3.1-8B
    parser.add_argument('--llm_weight_decay', default = -1 , type = float)
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.1) 

    args = parser.parse_args()

    print(args)

    args.model_func = LEADER_TEACHER
    
    # Medications to target
    if args.target_medis is not None:
        if args.target_medis.endswith('.txt'):
            with open(f"{args.target_medis}") as f:
                file_data = f.readlines()
            args.target_medis = [line.strip() for line in file_data]
        else:
            args.target_medis = args.target_medis.split(',')
    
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