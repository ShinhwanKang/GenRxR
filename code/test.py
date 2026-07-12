import os
# To avoid too much CPU usage
os.environ["OMP_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "4" 
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import pandas as pd
import numpy as np
import pickle as pkl
import torch, dill, time
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as ddp

from models import EHRLLMMedRec
from datasets import get_finetune_dataset, EHRLLMFinetuneDataset, EHRLLMFinetune_collate_fn
from metrics import multi_label_metric, macro_metric
from utils import compute_ddi, print_performance_for_target_medis

torch.backends.mha.set_fastpath_enabled(False)

def test(args, best_model, test_data, hp_dict, ddi_A):
    if args.distributed:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        model_ref = best_model.module
        test_sampler = torch.utils.data.distributed.DistributedSampler(test_data, shuffle = False)
    else:
        rank = 0
        world_size = 1
        model_ref = best_model
        test_sampler = None

    device = hp_dict['device']
    
    test_collator = EHRLLMFinetune_collate_fn(model_ref.tokenizer, model_ref.diag_voc, model_ref.proc_voc, model_ref.medi_voc, is_train = False)

    test_loader = DataLoader(test_data, args.batch_size, shuffle = False, pin_memory=True,  sampler = test_sampler, collate_fn=test_collator)
    test_sub_info = test_data.sub_info
    test_single_flag = test_data.single_flag

    '''
        Test step
    '''
    best_model.eval()

    valid_medi_set = set(model_ref.medi_voc.text2idx.keys())
    medi_voc = model_ref.medi_voc
    test_loss_list, jac_list, prauc_list, f1_list, ddi_list, num_rec_drugs_list = [], [], [], [], [], []

    test_hp_dict = {'num_beams': args.num_beams, 'max_new_token_len': args.max_new_tokens, 'min_new_token_len': args.min_new_tokens}

    with torch.no_grad():
        test_start = time.time()
        gt_y, y_pred_onehot = [], []

        if args.distributed:
            dist.barrier()

        if args.distributed:
            test_sampler.set_epoch(0)
        for data_idx, data in enumerate(test_loader):
            _start = time.time()

            pred_medication = best_model(data, is_train = False, device = device, hp_dict = test_hp_dict)
            print(f"Rank {rank} {data_idx}/{len(test_loader)} Elapsed time for one step:{time.time()-_start}")

            # Flatten y
            one_hot_flatten_y= []
            for _y in data['target']:
                multi_one_hot = np.zeros(len(medi_voc.idx2text.keys()))
                multi_one_hot[_y[:-1]] = 1 # Exclude [EOS] token
                one_hot_flatten_y.append(multi_one_hot.tolist()) # Exclude [EOS] token
            one_hot_flatten_y = torch.tensor(one_hot_flatten_y).to(device)
            gt_y.append(one_hot_flatten_y)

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
        print(f"Rank {rank} Elapsed time for test:{time.time()-test_start}")

        if args.distributed:
            dist.barrier()

        gt_y = torch.cat(gt_y, dim = 0).to(rank)
        y_pred = torch.tensor(y_pred_onehot).to(rank)

        if args.distributed:
            dist.barrier()

        if args.distributed:                         
            # Grount truth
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

        if rank == 0:
            start = time.time()
            sg_pred_list, sg_y_list = [], []
            sg_ja_list, sg_f1_list = [], []
            for _idx in range(1, np.sum(test_single_flag > 0)): 
                partial_y_pred = gathered_y_pred[test_single_flag == _idx]
                sg_pred_list.append(torch.tensor(partial_y_pred))

                partial_test_y = gathered_gt_y[test_single_flag == _idx]
                sg_y_list.append(partial_test_y)

                ja, prauc, _, _, avg_f1 = multi_label_metric(
                    partial_test_y, partial_y_pred, None
                )
                sg_ja_list.append(ja)
                sg_f1_list.append(avg_f1)

            # ddi rate
            all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(torch.cat(sg_pred_list, dim = 0), ddi_A)

            sg_loss = 0.
            sg_ja = np.mean(sg_ja_list)
            sg_prauc = 0.
            sg_f1 = np.mean(sg_f1_list)
            sg_ddi = dd_cnt / all_cnt if all_cnt > 0 else 0
            sg_num_rec_drugs = med_cnt/visit_cnt
            print(f"Elapsed time for single visit:{time.time()-start}")

            start = time.time()
            mt_pred_list, mt_y_list = [], []
            mt_ja_list, mt_f1_list = [], []
            for _idx in range(1, np.sum(test_single_flag > 0)):
                if np.sum(test_single_flag == -_idx) == 0:
                    continue
                partial_y_pred = gathered_y_pred[test_single_flag == -_idx]
                mt_pred_list.append(torch.tensor(partial_y_pred))

                partial_test_y = gathered_gt_y[test_single_flag == -_idx]
                mt_y_list.append(partial_test_y)

                ja, prauc, _, _, avg_f1 = multi_label_metric(
                    partial_test_y, partial_y_pred, None
                )
                mt_ja_list.append(ja)
                mt_f1_list.append(avg_f1)
            # ddi rate
            all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(torch.cat(mt_pred_list, dim=0), ddi_A)
            
            mt_loss = 0.
            mt_ja = np.mean(mt_ja_list)
            mt_prauc = 0.
            mt_f1 = np.mean(mt_f1_list)
            mt_ddi = dd_cnt / all_cnt if all_cnt > 0 else 0
            mt_num_rec_drugs = med_cnt/visit_cnt

            start = time.time()
            _pred_list = []
            _ja_list, _f1_list = [], []
            for _idx in list(set(test_sub_info)):
                partial_y_pred = gathered_y_pred[test_sub_info == _idx]
                partial_test_y = gathered_gt_y[test_sub_info == _idx]

                _pred_list.append(torch.tensor(partial_y_pred))

                ja, prauc, _, _, avg_f1 = multi_label_metric(
                    partial_test_y, partial_y_pred, None
                )
                _ja_list.append(ja)
                _f1_list.append(avg_f1)
            
            # ddi rate
            all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(torch.cat(_pred_list, dim = 0), ddi_A)

            jac_list = _ja_list
            f1_list = _f1_list
            ddi_list = [dd_cnt / all_cnt if all_cnt > 0 else 0]
            num_rec_drugs_list = [med_cnt/visit_cnt]

            all_macro_ja, all_macro_f1, all_macro_prauc = macro_metric(gathered_gt_y, gathered_y_pred, None)

            print("Split\tLoss\tJacc.\tF1\tPRAUC\tDDI\t# Drugs")
            print("All Test(mean)\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(np.mean(test_loss_list), np.mean(jac_list), np.mean(f1_list), np.mean(prauc_list), np.mean(ddi_list), np.mean(num_rec_drugs_list), all_macro_ja, all_macro_f1, all_macro_prauc))
            print("All Test(std)\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(np.std(test_loss_list), np.std(jac_list), np.std(f1_list), np.std(prauc_list), np.std(ddi_list), np.std(num_rec_drugs_list)))
            print("Single Test\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(sg_loss, sg_ja, sg_f1, sg_prauc, sg_ddi, sg_num_rec_drugs))
            print("Multi Test\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(mt_loss, mt_ja, mt_f1, mt_prauc, mt_ddi, mt_num_rec_drugs))

            result_dict = dict()
            result_dict['loss'] = 0.
            result_dict['jaccard'] = np.mean(jac_list)
            result_dict['f1'] = np.mean(f1_list)
            result_dict['prauc'] = np.mean(prauc_list)
            result_dict['ddi'] = np.mean(ddi_list)
            result_dict['num_rec_drugs'] = np.mean(num_rec_drugs_list)

            result_dict['all_macro_jaccard'] = all_macro_ja
            result_dict['all_macro_f1'] = all_macro_f1
            result_dict['all_macro_prauc'] = all_macro_prauc

            result_dict['sg_loss'] = 0.
            result_dict['sg_jaccard'] = sg_ja
            result_dict['sg_f1'] = sg_f1
            result_dict['sg_prauc'] = sg_prauc
            result_dict['sg_ddi'] = sg_ddi
            result_dict['sg_num_rec_drugs'] = sg_num_rec_drugs

            result_dict['mt_loss'] = 0.
            result_dict['mt_jaccard'] = mt_ja
            result_dict['mt_f1'] = mt_f1
            result_dict['mt_prauc'] = mt_prauc
            result_dict['mt_ddi'] = mt_ddi
            result_dict['mt_num_rec_drugs'] = mt_num_rec_drugs

            if args.print_medis is not None:
                target_medi_result_dict = print_performance_for_target_medis(args.print_medis, gathered_y_pred, gathered_gt_y, medi_voc)

                for target_medi in args.print_medis:
                    if target_medi in target_medi_result_dict:
                        result_dict[target_medi] = target_medi_result_dict[target_medi]

            return result_dict
        else:
            return None

def start(args, test_data, ddi_A, diag_voc, proc_voc, medi_voc, output_path, device):
    # group ratio
    dim_emb = args.dim_emb

    if args.distributed:
        rank = dist.get_rank()
    else:
        rank = 0

    with open(f"{output_path}", 'a') as f:
        final_result_dict = dict()

        hp_dict = {'device': device}
        
        avg_result_dict = dict()

        for _type in ['', 'sg_', 'mt_']:
            for k in ['loss', 'jaccard', 'f1', 'prauc', 'ddi', 'num_rec_drugs']:
                avg_result_dict[_type+k] = []
        for k in ['macro_jaccard', 'macro_f1', 'macro_prauc']: 
            avg_result_dict['all_'+k] = []
        
        if args.print_medis is not None:
            for target_medi in args.print_medis:
                avg_result_dict[target_medi] = dict()
                for target_metric in ['f1', 'tp', 'tn', 'fp', 'fn', "#T"]:
                    avg_result_dict[target_medi][target_metric] = []

        num_iterations = 1
        print(f"num_iterations:{num_iterations}")
        for _ in range(num_iterations):
            model_func = args.model_func
            finetuned_model = model_func(args, diag_voc, proc_voc, medi_voc, dim_emb).to(device)
            
            # Load the finetuned model
            finetuned_model.load_state_dict(torch.load(args.finetuned_model, map_location='cpu'))
            print(f"***** Load the finetuned model: {args.finetuned_model} *****")
            
            if args.distributed:
                finetuned_model = ddp(finetuned_model, device_ids=[device], find_unused_parameters = False)
            
            result_dict = test(args, finetuned_model, test_data, hp_dict, ddi_A)

            if rank == 0:
                for _type in ['', 'sg_', 'mt_']:
                    for k in ['loss', 'jaccard', 'f1', 'prauc', 'ddi', 'num_rec_drugs']:
                        avg_result_dict[_type+k].append(result_dict[_type+k])
                for k in ['macro_jaccard', 'macro_f1', 'macro_prauc']:
                    avg_result_dict['all_'+k].append(result_dict['all_'+k])

                if args.print_medis is not None:
                    for target_medi in args.print_medis:
                        for target_metric in ['f1', 'tp', 'tn', 'fp', 'fn', "#T"]:
                            if target_medi in result_dict and target_metric in result_dict[target_medi]:
                                avg_result_dict[target_medi][target_metric].append(result_dict[target_medi][target_metric])
                            else:
                                avg_result_dict[target_medi][target_metric].append(0.)

        if rank == 0:
            # Log the validation value
            msg = f"{args.min_new_tokens}\t{args.max_new_tokens}\t{args.num_beams}\t\n"
            msg += f"{args.finetuned_model}\n"
            for _type in ['', 'sg_', 'mt_']:
                if _type != '':
                    msg = f"{_type}\t"
                for _k in ['jaccard', 'f1', 'ddi', 'num_rec_drugs']:
                    k = _type + _k
                    final_result_dict[k] = dict()
                    final_result_dict[k]['mean'] = np.mean(np.array(avg_result_dict[k]))
                    final_result_dict[k]['std'] = np.std(np.array(avg_result_dict[k]))
                    msg += f"{final_result_dict[k]['mean']:.5f}\t"
                    
                if _type == '':
                    for k in ['macro_jaccard', 'macro_f1']:
                        final_result_dict['all_'+k] = dict()
                        final_result_dict['all_'+k]['mean'] = np.mean(np.array(avg_result_dict['all_'+k]))
                        final_result_dict['all_'+k]['std'] = np.std(np.array(avg_result_dict['all_'+k]))
                        msg += f"{final_result_dict['all_'+k]['mean']:.5f}\t"
                        
                f.write(msg+"\n")

            if args.print_medis is not None:
                for target_medi in args.print_medis:
                    msg = f"{target_medi}\t"
                    for target_metric in ['f1', 'tp', 'tn', 'fp', 'fn', "#T"]:
                        mean = np.mean(np.array(avg_result_dict[target_medi][target_metric]))
                        msg += f"{mean:.5f}\t"
                    f.write(msg+"\n")
                f.flush()
            print()
    return final_result_dict

import datetime
def main(rank, args):
    if args.distributed:
    # DDP
        dist.init_process_group(backend='nccl', rank = rank, world_size = args.world_size, timeout=datetime.timedelta(seconds=180000))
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

    safedrug_voc = dill.load(open(f'{INPUT_DATA_PATH}/voc_final.pkl', "rb"))
    diag_voc, proc_voc, medi_voc = safedrug_voc["diag_voc"], safedrug_voc["pro_voc"], safedrug_voc["med_voc"]
    ddi_A = dill.load(open(f"{INPUT_DATA_PATH}/ddi_A_final.pkl", "rb"))

    if args.print_medis == 'all':
        args.print_medis = [atc3_code for atc3_code in medi_voc.idx2text.values()]
        print("*** Print the performance of all medications ***")

    _, _, test_data, med_cnt = get_finetune_dataset(args, table_data, train_sub_ids, val_sub_ids, test_sub_ids, diag_voc, proc_voc, medi_voc)
    
    assert len(test_data['X']) % args.world_size == 0, f"Rank: {rank} Test data size is not divisible by world size. New size: {len(test_data['X'])}"
    
    if len(test_data['X']) % args.world_size != 0:
        new_size = len(test_data['X']) - (len(test_data['X']) % args.world_size)
        test_data['X'] = test_data['X'][:new_size]
        test_data['y'] = test_data['y'][:new_size]
        test_data['sub_info'] = test_data['sub_info'][:new_size]
        test_data['single_flag'] = test_data['single_flag'][:new_size]
        print(f"Rank: {rank} Test data size is not divisible by world size. New size: {new_size}")

    print(f"Rank: {rank} Data loading...")
    test_data = EHRLLMFinetuneDataset(test_data, diag_voc, proc_voc, medi_voc, is_train = False, max_history_len=args.max_history_len)
    
    if rank == 0:
        print(f"test: {len(test_data)}")

    start(args, test_data, ddi_A, diag_voc, proc_voc, medi_voc, args.output_path, device)

import argparse, os
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_version', type=int, required=True) 

    parser.add_argument('--output_path', type=str, default=None)
    parser.add_argument('--print_medis', type=str, required = True)
    parser.add_argument('--batch_size', type=int, default=8)

    # Distributed training
    parser.add_argument('--port_num', type=str, default='12355')
    
    # Hyperparameters for validate
    parser.add_argument('--max_new_tokens', type=int, default=128) 
    parser.add_argument('--min_new_tokens', type=int, default=16) 
    parser.add_argument('--num_beams', type=int, default=4) 

    # For encoder
    parser.add_argument('--dim_emb', type=int, default=256)
    parser.add_argument('--max_history_len', type=int, default=3)
    parser.add_argument('--agg_func', type=str)
    parser.add_argument('--enc_dropout', default=0.3, type=float)

    # For llama
    parser.add_argument('--llm_model', type=str) # Llama-3.1-8B-Instruct, Llama-3.1-8B
    parser.add_argument('--finetuned_model', type=str)

    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16) 
    parser.add_argument('--lora_dropout', type=float, default=0.1)

    args = parser.parse_args()

    print(args)

    args.test = True
    args.augment_method = None
    args.coll_model_path = None
    args.model_func = EHRLLMMedRec
    args.freeze_coll_model = True

    # Medications to print
    if args.print_medis is not None:
        if args.print_medis == "all":
            pass 
        elif args.print_medis.endswith('.txt'):
            with open(f"{args.print_medis}") as f:
                file_data = f.readlines()
            args.print_medis = [line.strip() for line in file_data]  
    
    print(f"Printed medications: {args.print_medis}")
    
    world_size = torch.cuda.device_count()
    args.world_size = world_size

    if world_size > 1:
        print(f"Use {world_size} GPUs")
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = args.port_num
        args.distributed = True
        
        mp.spawn(main, nprocs=world_size, args=(args,)) # rank, args
    else:
        args.distributed = False
        main(0, args)
