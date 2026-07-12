# To avoid too much CPU usage
import os
os.environ["OMP_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "4" 
os.environ["NUMEXPR_NUM_THREADS"] = "4" 

import pandas as pd
import numpy as np
import torch.nn as nn
import sys, time, torch, dill
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import nullcontext
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as ddp

torch.backends.mha.set_fastpath_enabled(False)

from models import EHRLLMMedRec
from utils import compute_ddi, linear_decay_schedule
from metrics import multi_label_metric, macro_metric
from datasets import get_finetune_dataset, EHRLLMFinetuneDataset, EHRLLMFinetune_collate_fn

def train(args, model, train_data, valid_data, ddi_A, hyperparameter_dict, medi_voc):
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

    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = wd)

    train_collator = EHRLLMFinetune_collate_fn(model_ref.tokenizer, model_ref.diag_voc, model_ref.proc_voc, model_ref.medi_voc, is_train = True)
    valid_collator = EHRLLMFinetune_collate_fn(model_ref.tokenizer, model_ref.diag_voc, model_ref.proc_voc, model_ref.medi_voc, is_train = False)

    train_loader = DataLoader(train_data, batch_size, shuffle = (train_sampler is None), pin_memory=True, sampler = train_sampler, \
                              collate_fn=train_collator, drop_last = False) 

    valid_batch_size = args.valid_batch_size
    valid_loader = DataLoader(valid_data, valid_batch_size, shuffle = False, pin_memory=True, drop_last=False, sampler = valid_sampler, \
                              collate_fn=valid_collator)
    print(f"Rank {rank} len train loder, valid_loader:{len(train_loader)}/{len(valid_loader)}")

    cur_num_steps = 0
    num_steps_per_epoch = len(train_loader) // grad_acc_steps
    total_steps = num_steps_per_epoch * epochs
    warmup_steps = int(total_steps * 0.05)

    valid_step = int(num_steps_per_epoch * args.valid_step)

    best_perf = -1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: linear_decay_schedule(step, total_steps, warmup_steps))
    if rank == 0:
        print(f"Total steps:{total_steps}, warmup_steps:{warmup_steps}")

    scheduler.step(0)
    if rank == 0:
        print("Current lr:", optimizer.param_groups[0]['lr'])

    avg_loss, avg_det = 0, 0
    start_time, step_start_time = time.time(), time.time()
    valid_sub_info = valid_data.sub_info
    model.train()
    
    valid_medi_set = set(medi_voc.text2idx.keys())

    valid_hp_dict = {'num_beams': args.num_beams, 'max_new_token_len': args.max_new_tokens, 'min_new_token_len': args.min_new_tokens}

    if args.distributed:
        dist.barrier()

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
                print(f'Rank: {rank} [Train] Ep: {epoch} {idx:4d}/{len(train_loader):4d} loss:{avg_loss/avg_det:.4f} (Elapsed time for one step:{time.time()-step_start_time:.2f}s)')
                sys.stdout.flush()
                avg_loss, avg_det = 0., 0.
                step_start_time = time.time()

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
                        
                        pred_medication = model(data, is_train = False, device = device, hp_dict = valid_hp_dict) 
                           
                        one_hot_flatten_y= []
                        for _y in data['target']:
                            multi_one_hot = np.zeros(len(medi_voc.idx2text.keys()))
                            multi_one_hot[_y[:-1]] = 1 # Exclude [EOS] token
                            one_hot_flatten_y.append(multi_one_hot.tolist()) # Exclude [EOS] token
                        one_hot_flatten_y = torch.tensor(one_hot_flatten_y).to(device)
                        gt_y.append(one_hot_flatten_y)

                        print(f"Rank: {rank} {valid_idx}/{len(valid_loader)} {len(pred_medication)} {len(one_hot_flatten_y)} Elapsed time for ONE validation step:{time.time()-start}")
                        sys.stdout.flush()

                        flatten_y_pred, flatten_y_logit = [], []
                        for _pred_text_list in pred_medication:
                            _one_hot_pred = np.zeros(len(medi_voc.idx2text.keys()))
                            for _idx, _pred_text in enumerate(_pred_text_list): # Exclude [SOS] token
                                if _pred_text in valid_medi_set:
                                    _pred_label = medi_voc.text2idx[_pred_text]
                                    _one_hot_pred[_pred_label] = 1
                                else: # Invalid token
                                    continue
                            flatten_y_pred.append(_one_hot_pred)
                        y_pred_onehot.extend(flatten_y_pred)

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

                        # Prediction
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

                    # ddi rate
                    all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(gathered_y_pred, ddi_A)
                    if all_cnt == 0:
                        ddi_rate = 0
                    else:
                        ddi_rate = dd_cnt / all_cnt
                    
                    # All macro (|adm|x|m|)
                    all_macro_ja, all_macro_f1, all_macro_prauc = macro_metric(gathered_gt_y, gathered_y_pred, None)

                    if rank == 0:
                        print("Ep[{}]({})\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(epoch, cur_num_steps, 0., np.mean(ja_list), np.mean(f1_list), 0., ddi_rate, med_cnt/visit_cnt, all_macro_ja, all_macro_f1, all_macro_prauc))
                        print(f"Elapsed time for validation:{time.time()-valid_start}")
                        sys.stdout.flush()
                    
                    is_save_model_flag = False
                    if np.mean(ja_list) > best_perf:
                        best_perf = np.mean(ja_list)
                        is_save_model_flag = True
                    
                    # Save the model
                    if args.save_model and rank == 0 and is_save_model_flag:
                        torch.save(model_ref.state_dict(), f"{args.save_model_path}/model_{np.mean(ja_list):.5f}_{np.mean(f1_list):.5f}_{ddi_rate:.5f}_{med_cnt/visit_cnt:.3f}_{all_macro_ja:.5f}_{all_macro_f1:.5f}.pt")
                
                    model.train()

                    if args.distributed:
                        dist.barrier()

            if args.distributed:
                dist.barrier()
    
    return model, best_perf

def start(args, train_data, valid_data, ddi_A, diag_voc, proc_voc, medi_voc, medi_cnt, lr, wd, device):
    # group ratio
    dim_emb = args.dim_emb

    if args.distributed:
        rank = dist.get_rank()
    else:
        rank = 0

    if args.save_model and rank == 0:
        if not os.path.exists(args.save_model_path):
            os.makedirs(args.save_model_path)
            print(f"***** Model path:{args.save_model_path} *****")
    else:
        args.save_model_path = None

    print(f"lr:{lr} wd:{wd}")

    hp_dict = {'lr':lr, 'wd':wd, 'epochs':args.epochs, 'batch_size': args.batch_size, 'medi_cnt': medi_cnt, 'device': device}
    
    model_func = args.model_func
    finetune_model = model_func(args, diag_voc, proc_voc, medi_voc, dim_emb).to(device)

    if args.pretrained_model_path is not None:
        finetune_model.load_state_dict(torch.load(args.pretrained_model_path, map_location='cpu'))
        print(f"Load the pretrained model:{args.pretrained_model_path}")
    elif args.pretrained_llama_path is not None:
        finetune_model.load_state_dict(torch.load(args.pretrained_llama_path, map_location='cpu'), strict=False)
        print(f"Load the pretrained llama model:{args.pretrained_llama_path}")

    if args.distributed:
        finetune_model = ddp(finetune_model, device_ids=[device], find_unused_parameters = False)
    
    best_model, best_valid_ja = train(args, finetune_model, train_data, valid_data, ddi_A, hp_dict, medi_voc)

import datetime
def main(rank, args):
    if args.distributed:
    # DDP
        dist.init_process_group(backend='nccl', rank = rank, world_size = args.world_size, timeout=datetime.timedelta(seconds=18000))
        world_size = dist.get_world_size()
        print(f"rank: {rank}, world size: {world_size}, batch size: {args.batch_size}")
    device = torch.device(f'cuda:{rank}')
    
    ROOT_PATH = "."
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

    train_data, valid_data, _, med_cnt = get_finetune_dataset(args, table_data, train_sub_ids, val_sub_ids, test_sub_ids, diag_voc, proc_voc, medi_voc, use_counterfactual=args.use_counterfactual, target_medis=args.target_medis)
    
    # To avoid raising error when the dataset is not divisible by world size
    if len(train_data['X']) % args.world_size != 0:
        ori_size = len(train_data['X'])
        copy_size = args.world_size - (len(train_data['X']) % args.world_size)

        if world_size > 1: np.random.seed(0)
        copy_idx = np.random.choice(len(train_data['X']), copy_size)
        for _idx in copy_idx:
            train_data['X'].append(train_data['X'][_idx])
            train_data['y'].append(train_data['y'][_idx])
            train_data['weights'].append(train_data['weights'][_idx])

        # if rank == 0:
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

    train_data = EHRLLMFinetuneDataset(train_data, diag_voc, proc_voc, medi_voc, is_train = True, max_history_len=args.max_history_len)
    valid_data = EHRLLMFinetuneDataset(valid_data, diag_voc, proc_voc, medi_voc, is_train = False, max_history_len=args.max_history_len)
    
    if rank == 0:
        print(f"train: {len(train_data)}, valid: {len(valid_data)}")

    start(args, train_data, valid_data, ddi_A, diag_voc, proc_voc, medi_voc, med_cnt, args.lr, args.wd, device)

import argparse, os
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_version', type = int, required = True)

    parser.add_argument('--lr', type = float, default = 2e-4) 
    parser.add_argument('--wd', type = float, default = 1e-6) 
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--valid_step', default = 1.0, type = float)
    parser.add_argument('--batch_size', type=int, default=1) 
    
    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--save_model_path', default=None, type=str) # If specified, save the model to this path

    # Distributed training
    parser.add_argument('--port_num', type=str, default='12355')
    parser.add_argument('--gradient_accumulation_steps', type=int, default = 4)
    
    # Hyperparameters for validate
    parser.add_argument('--valid_batch_size', type=int, default=8)
    parser.add_argument('--max_new_tokens', type=int, default=128) 
    parser.add_argument('--min_new_tokens', type=int, default=16) 
    parser.add_argument('--num_beams', type=int, default=4) 

    # For encoder
    parser.add_argument('--dim_emb', type=int, default=256)
    parser.add_argument('--max_history_len', type=int, default=3)
    parser.add_argument('--agg_func', type=str)
    parser.add_argument('--enc_dropout', type=float, default=0.3)

    # For collaborative model
    parser.add_argument('--coll_model_path', type=str, default = None)
    parser.add_argument('--freeze_coll_model', action='store_true')

    # For llama
    parser.add_argument('--llm_model', type=str) # Llama-3.1-8B-Instruct, Llama-3.1-8B
    parser.add_argument('--llm_weight_decay', default = -1 , type = float) # if specified, use this value else, use wd
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16) 
    parser.add_argument('--lora_dropout', type=float, default=0.1) 

    # Target
    parser.add_argument('--use_counterfactual', action='store_true') # Use counterfactual data
    parser.add_argument('--aug_data_path', type=str, default = None) # ./mimic3_aug_data/ or ./mimic4_aug_data/
    parser.add_argument('--target_medis', type=str, default = None) # Target medications to augment
    parser.add_argument('--lambda_aug', type=float, default = 0.1) # weight for loss of augmentation data
    parser.add_argument('--num_augs', type=int, default=-1)

    # Pretrained model
    parser.add_argument('--pretrained_model_path', type=str, default = None)
    parser.add_argument('--pretrained_llama_path', type=str, default = None)

    args = parser.parse_args()

    print(args)

    args.model_func = EHRLLMMedRec
    args.test = False
    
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
