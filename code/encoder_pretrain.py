import os
# To avoid too much CPU usage
os.environ["OMP_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "4" 
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import pandas as pd
import numpy as np
import torch.nn as nn
import torch, copy, dill, time
from torch.utils.data import DataLoader

from models import EHRMedRecTransformer
from metrics import multi_label_metric, macro_metric
from utils import compute_ddi, print_performance_for_target_medis
from datasets import get_finetune_dataset, EHRDataset, EHR_collate_fn

torch.backends.mha.set_fastpath_enabled(False)

def train(args, model, train_data, valid_data, ddi_A, hyperparameter_dict, medi_voc):
    EOS_TOKEN = len(medi_voc.idx2text.keys()) + 1

    train_X, train_y = train_data['X'], train_data['y']
    valid_X, valid_y = valid_data['X'], valid_data['y']
    valid_sub_info = valid_data['sub_info']
    valid_single_flag = valid_data['single_flag']
    weight_list = train_data['weights'] # list 

    # hyperparameter
    lr, wd, batch_size, epochs, device = hyperparameter_dict['lr'], hyperparameter_dict['wd'], hyperparameter_dict['batch_size'], hyperparameter_dict['epochs'], hyperparameter_dict['device']
  
    best_model = copy.deepcopy(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = wd)

    PATIENCE = 5
    patience = 0
    valid_step = args.valid_step
    
    margin_loss_func = nn.MultiLabelMarginLoss(reduction = 'none')

    bce_loss = nn.BCEWithLogitsLoss(reduction = 'none')

    print("Split\tTrainL\tValidL\tJacc.\tF1\tPRAUC\tDDI\t# Drugs")

    epoch_loss = 0.
    avg_ori_loss, avg_margin_loss = 0., 0.

    running_loss = []
    hparam_dict = {'EOS_IDX':EOS_TOKEN, 'num_diags': len(model.diag_voc.idx2text), 'num_procs': len(model.proc_voc.idx2text), 'num_medis': len(model.medi_voc.idx2text)}

    collate_fn = EHR_collate_fn(args)
    train_dataset = EHRDataset(args, train_X, train_y, weight_list, hparam_dict)
    valid_dataset = EHRDataset(args, valid_X, valid_y, None, hparam_dict)
    print(f"train/valid data size:{len(train_dataset)}, {len(valid_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size, shuffle = True, pin_memory=True, drop_last=False, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, 64, shuffle = False, pin_memory=True, collate_fn=collate_fn)
    print(f"len train loder, valid_loader:{len(train_loader)}/{len(valid_loader)}")

    cur_num_steps = 0

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience = 2, factor = 0.5)
    scheduler.step(-1)
    print("Current lr:", optimizer.param_groups[0]['lr'])
    
    avg_det = 0
    avg_bce = 0
    best_perf = 0.
    for epoch in range(1, epochs+1):
        start_time = time.time()
        model.train()

        for idx, data in enumerate(train_loader):
            m_tk_lens = None
            X, y, margin_y, weights, hist_lens, dp_lens, m_lens = data

            static_info = {'hist_lens': hist_lens, 'dp_lens': dp_lens, 'm_lens': m_lens, 'max_tk_lens': m_tk_lens}
            y_logit = model(X, static_info, device) 

            weights = weights.to(device)
            y = y.to(device)
            ori_loss = torch.mean(weights.unsqueeze(-1)*bce_loss(y_logit, y))

            ori_val = ori_loss.item()

            pred_y_prob = torch.sigmoid(y_logit)
            margin_loss = margin_loss_func(pred_y_prob, margin_y.to(device))
            margin_loss = torch.mean(weights.to(device)*margin_loss)
            loss = (1-args.margin_lambda)*ori_loss + args.margin_lambda*margin_loss

            avg_bce += ori_val
            avg_det += 1.
            avg_margin_loss += margin_loss.item()

            if idx !=0 and idx % 200 == 0:
                print(f'Ep: {epoch} {idx:4d}/{len(train_loader):4d} bce:{avg_bce/avg_det:.4f} mar:{avg_margin_loss/avg_det:.4f}')
                avg_bce, avg_margin_loss = 0, 0
                avg_det = 0.

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            cur_num_steps += 1

            running_loss.append(loss.item())
            epoch_loss += ori_loss.item()
            avg_ori_loss += ori_loss.item()

        print(f"Elapsed time for an epoch:{time.time()-start_time}")
        '''
            Validation step
        '''      
        if epoch % valid_step == 0:
            start = time.time()
            model.eval()

            ja_list, prauc_list, f1_list = [], [], []
            with torch.no_grad():
                gt_y, y_logit, y_pred_onehot = [], [], []

                for valid_idx, data in enumerate(valid_loader):
                    m_tk_lens = None

                    X, y, _, _, hist_lens, dp_lens, m_lens = data

                    static_info = {'hist_lens': hist_lens, 'dp_lens': dp_lens, 'm_lens': m_lens, 'max_tk_lens': m_tk_lens}
                    pred_logit, pred_medication = model.validate(X, static_info, device) 

                    gt_y.append(y)
                    y_logit.append(pred_logit)

                gt_y = torch.cat(gt_y, dim = 0).to(device)
                y_logit = torch.cat(y_logit, dim = 0)
                loss = torch.mean(bce_loss(y_logit, gt_y))
                
                y_prob = torch.sigmoid(y_logit)
                y_pred_onehot = (y_prob >= 0.5).int().detach().cpu()
                
                y_pred = np.array(y_pred_onehot)
                
                start = time.time()
                for _idx in set(valid_sub_info):
                    partial_y_pred = y_pred[valid_sub_info == _idx]
                    partial_y_prob = y_prob[valid_sub_info == _idx]
                    partial_valid_y = gt_y[valid_sub_info == _idx]

                    ja, prauc, _, _, avg_f1 = multi_label_metric(
                        partial_valid_y.detach().cpu().numpy(), partial_y_pred, partial_y_prob.detach().cpu().numpy()
                    )
                    ja_list.append(ja)
                    prauc_list.append(prauc)
                    f1_list.append(avg_f1)

                # ddi rate
                all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(y_pred, ddi_A)
                if all_cnt == 0:
                    ddi_rate = 0
                else:
                    ddi_rate = dd_cnt / all_cnt
                
                epoch_loss /= (len(train_loader)*valid_step)
                avg_ori_loss /= (len(train_loader)*valid_step)
                avg_margin_loss /= (len(train_loader)*valid_step)
                print(f"Avg. ori/margin loss:{avg_ori_loss}/{avg_margin_loss}")
                avg_ori_loss, avg_margin_loss = 0., 0.
            
                # All macro (|adm|x|m|)
                all_macro_ja, all_macro_f1, all_macro_prauc = macro_metric(
                    gt_y.detach().cpu().numpy(), y_pred, y_prob.detach().cpu().numpy()
                )
                print("Ep[{}]\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(epoch, epoch_loss, loss.item(), np.mean(ja_list), np.mean(f1_list), np.mean(prauc_list), ddi_rate, med_cnt/visit_cnt, all_macro_ja, all_macro_f1, all_macro_prauc))

                model_tag = f"{args.dim_emb}"
                
                epoch_loss = 0.
                scheduler.step(np.mean(ja_list))

                if np.mean(ja_list) > best_perf:
                    best_perf = np.mean(ja_list)
                    best_model = copy.deepcopy(model)
                    patience = 0
                else:
                    patience += 1
            
                    if patience >= PATIENCE:
                        print("Early stopping") 
                        break

            print(f"Elapsed time for validation:{time.time()-start}")
            model.train()
    
    if args.save_model:
        save_tag = args.output_path.split("/")[-1].split(".")[0]
        model_save_path = f"./{save_tag}/"

        model_tag = f"JA_{best_perf}_{args.dim_emb}_{args.enc_dropout}_{lr}_{wd}"
        torch.save(best_model.state_dict(), f"{model_save_path}/{model_tag}_final.pkl")

    return best_model, best_perf

def test(args, best_model, test_data, hp_dict, ddi_A, medi_voc):
    test_X, test_y = test_data['X'], test_data['y']
    test_sub_info = test_data['sub_info']
    test_single_flag = test_data['single_flag']

    EOS_IDX = len(medi_voc.idx2text.keys()) + 1

    '''
        Test step
    '''
    device = hp_dict['device']
    best_model.eval()

    loss_func = nn.BCEWithLogitsLoss(reduction = 'mean')
    
    test_loss_list, jac_list, prauc_list, f1_list, ddi_list, num_rec_drugs_list = [], [], [], [], [], []

    hparam_dict = {'EOS_IDX':EOS_IDX, 'num_diags': len(best_model.diag_voc.idx2text), 'num_procs': len(best_model.proc_voc.idx2text), 'num_medis': len(best_model.medi_voc.idx2text)}
    collate_fn = EHR_collate_fn(args)
    test_dataset = EHRDataset(args, test_X, test_y, None, hparam_dict)
    test_loader = DataLoader(test_dataset, 64, shuffle = False, pin_memory=True, collate_fn=collate_fn)

    with torch.no_grad():
        start = time.time()
        y_logit, gt_y, y_pred_onehot = [], [], []
        for data_idx, data in enumerate(test_loader):
            m_tk_lens = None
            if test_dataset.return_margin_y:
                X, y, _, _, hist_lens, dp_lens, m_lens = data
            else:
                X, y, _, hist_lens, dp_lens, m_lens = data

            static_info = {'hist_lens': hist_lens, 'dp_lens': dp_lens, 'm_lens': m_lens, 'max_tk_lens': m_tk_lens}

            pred_logit, pred_medication = best_model.test(X, static_info, device)

            gt_y.append(y)
            y_logit.append(pred_logit)

        print(f"Elapsed time for test step:{time.time()-start}")

        test_y = torch.cat(gt_y, dim = 0).to(device)
        y_logit = torch.cat(y_logit, dim = 0)
        loss = torch.mean(loss_func(y_logit, test_y))

        y_prob = torch.sigmoid(y_logit)
        y_pred = np.array((y_prob >= 0.5).int().detach().cpu())

    test_loss_list.append(loss.item())

    start = time.time()
    sg_pred_list, sg_logit_list, sg_y_list = [], [], []
    sg_ja_list, sg_prauc_list, sg_f1_list = [], [], []
    for _idx in range(1, np.sum(test_single_flag > 0)): 
        partial_y_pred = y_pred[test_single_flag == _idx]
        sg_pred_list.append(torch.tensor(partial_y_pred))

        partial_y_prob = y_prob[test_single_flag == _idx]

        sg_logit_list.append(y_logit[test_single_flag == _idx])

        partial_test_y = test_y[test_single_flag == _idx]
        sg_y_list.append(partial_test_y)

        ja, prauc, _, _, avg_f1 = multi_label_metric(
            partial_test_y.detach().cpu().numpy(), partial_y_pred, partial_y_prob.detach().cpu().numpy()
        )
        sg_ja_list.append(ja)
        sg_prauc_list.append(prauc)
        sg_f1_list.append(avg_f1)

    # ddi rate
    all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(torch.cat(sg_pred_list, dim = 0), ddi_A)

    sg_loss = torch.mean(loss_func(torch.cat(sg_logit_list, dim = 0), torch.cat(sg_y_list, dim = 0))).item()
    sg_ja = np.mean(sg_ja_list)
    sg_prauc = np.mean(sg_prauc_list)
    sg_f1 = np.mean(sg_f1_list)
    sg_ddi = dd_cnt / all_cnt if all_cnt > 0 else 0
    sg_num_rec_drugs = med_cnt/visit_cnt
    print(f"Elapsed time for single visit:{time.time()-start}")

    start = time.time()
    mt_pred_list, mt_logit_list, mt_y_list = [], [], []
    mt_ja_list, mt_prauc_list, mt_f1_list = [], [], []
    for _idx in range(1, np.sum(test_single_flag > 0)):
        if np.sum(test_single_flag == -_idx) == 0:
            continue
        partial_y_pred = y_pred[test_single_flag == -_idx]
        mt_pred_list.append(torch.tensor(partial_y_pred))

        partial_y_prob = y_prob[test_single_flag == -_idx]

        mt_logit_list.append(y_logit[test_single_flag == -_idx])

        partial_test_y = test_y[test_single_flag == -_idx]
        mt_y_list.append(partial_test_y)

        ja, prauc, _, _, avg_f1 = multi_label_metric(
            partial_test_y.detach().cpu().numpy(), partial_y_pred, partial_y_prob.detach().cpu().numpy()
        )
        mt_ja_list.append(ja)
        mt_prauc_list.append(prauc)
        mt_f1_list.append(avg_f1)

    all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(torch.cat(mt_pred_list, dim=0), ddi_A)
    
    mt_loss = torch.mean(loss_func(torch.cat(mt_logit_list, dim = 0), torch.cat(mt_y_list, dim = 0))).item()
    mt_ja = np.mean(mt_ja_list)
    mt_prauc = np.mean(mt_prauc_list)
    mt_f1 = np.mean(mt_f1_list)
    mt_ddi = dd_cnt / all_cnt if all_cnt > 0 else 0
    mt_num_rec_drugs = med_cnt/visit_cnt
    print(f"Elapsed time for multi visit:{time.time()-start}")

    start = time.time()

    _pred_list = []
    _ja_list, _prauc_list, _f1_list = [], [], []
    for _idx in list(set(test_sub_info)):
        partial_y_pred = y_pred[test_sub_info == _idx]
        partial_y_prob = y_prob[test_sub_info == _idx]
        partial_test_y = test_y[test_sub_info == _idx]

        _pred_list.append(torch.tensor(partial_y_pred))

        ja, prauc, _, _, avg_f1 = multi_label_metric(
            partial_test_y.detach().cpu().numpy(), partial_y_pred, partial_y_prob.detach().cpu().numpy()
        )
        _ja_list.append(ja)
        _prauc_list.append(prauc)
        _f1_list.append(avg_f1)

    # ddi rate
    all_cnt, dd_cnt, med_cnt, visit_cnt = compute_ddi(torch.cat(_pred_list, dim = 0), ddi_A)

    jac_list.append(np.mean(_ja_list))
    prauc_list.append(np.mean(_prauc_list))
    f1_list.append(np.mean(_f1_list))
    ddi_list.append(dd_cnt / all_cnt if all_cnt > 0 else 0)
    num_rec_drugs_list.append(med_cnt/visit_cnt)

    all_macro_ja, all_macro_f1, all_macro_prauc = macro_metric(test_y.detach().cpu().numpy(), y_pred, y_prob.detach().cpu().numpy())
    print(f"Elapsed time for all visit:{time.time()-start}")

    print("Split\tLoss\tJacc.\tF1\tPRAUC\tDDI\t# Drugs")
    print("All Test(mean)\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(np.mean(test_loss_list), np.mean(jac_list), np.mean(f1_list), np.mean(prauc_list), np.mean(ddi_list), np.mean(num_rec_drugs_list), all_macro_ja, all_macro_f1, all_macro_prauc))
    print("All Test(std)\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(np.std(test_loss_list), np.std(jac_list), np.std(f1_list), np.std(prauc_list), np.std(ddi_list), np.std(num_rec_drugs_list)))
    print("Single Test\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(sg_loss, sg_ja, sg_f1, sg_prauc, sg_ddi, sg_num_rec_drugs))
    print("Multi Test\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}\t{:.5f}".format(mt_loss, mt_ja, mt_f1, mt_prauc, mt_ddi, mt_num_rec_drugs))

    result_dict = dict()
    result_dict['loss'] = np.mean(test_loss_list)
    result_dict['jaccard'] = np.mean(jac_list)
    result_dict['f1'] = np.mean(f1_list)
    result_dict['prauc'] = np.mean(prauc_list)
    result_dict['ddi'] = np.mean(ddi_list)
    result_dict['num_rec_drugs'] = np.mean(num_rec_drugs_list)

    result_dict['all_macro_jaccard'] = all_macro_ja
    result_dict['all_macro_f1'] = all_macro_f1
    result_dict['all_macro_prauc'] = all_macro_prauc

    result_dict['sg_loss'] = sg_loss
    result_dict['sg_jaccard'] = sg_ja
    result_dict['sg_f1'] = sg_f1
    result_dict['sg_prauc'] = sg_prauc
    result_dict['sg_ddi'] = sg_ddi
    result_dict['sg_num_rec_drugs'] = sg_num_rec_drugs

    result_dict['mt_loss'] = mt_loss
    result_dict['mt_jaccard'] = mt_ja
    result_dict['mt_f1'] = mt_f1
    result_dict['mt_prauc'] = mt_prauc
    result_dict['mt_ddi'] = mt_ddi
    result_dict['mt_num_rec_drugs'] = mt_num_rec_drugs

    if args.print_medis is not None:
        target_medi_result_dict = print_performance_for_target_medis(args.print_medis, y_pred, test_y, medi_voc)

        for target_medi in args.print_medis:
            if target_medi in target_medi_result_dict:
                result_dict[target_medi] = target_medi_result_dict[target_medi]

    return result_dict

def start(args, train_data, valid_data, test_data, ddi_A, diag_voc, proc_voc, medi_voc, medi_cnt, lr_list, wd_list, output_path, device):
    dim_emb = args.dim_emb

    with open(f"{output_path}", 'a') as f: 
        final_result_dict = dict()
        for _lr in lr_list:
            final_result_dict[_lr] = dict()
            for _wd in wd_list:
                print(f"lr:{_lr} wd:{_wd}")

                final_result_dict[_lr][_wd] = dict()
                hp_dict = {'lr':_lr, 'wd':_wd, 'epochs':args.epochs, 'device':device, 'batch_size': args.batch_size, 'medi_cnt': medi_cnt}
                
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

                num_iterations = args.num_iterations if args.test_only else 1
                print(f"num_iterations:{num_iterations}")
                for _ in range(num_iterations):
                    model_func = args.model_func
                    finetune_model = model_func(args, diag_voc, proc_voc, medi_voc, dim_emb).to(device)
                    
                    if args.test_only and args.test_model_path is None:
                        best_model = finetune_model
                    elif args.test_only and args.test_model_path is not None:
                        best_model = finetune_model
                        best_model.load_state_dict(torch.load(args.test_model_path))
                    else:
                        best_model, best_valid_ja = train(args, finetune_model, train_data, valid_data, ddi_A, hp_dict, medi_voc)
                    result_dict = test(args, best_model, test_data, hp_dict, ddi_A, medi_voc)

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

                f.write(f"Validation Best Jaccard\t{best_valid_ja}\n")
                msg = f"All\t{_lr}\t{_wd}\t"
                for _type in ['', 'sg_', 'mt_']:
                    if _type != '':
                         msg = f"{_type}\t{_lr}\t{_wd}\t"
                    for _k in ['loss', 'jaccard', 'f1', 'prauc', 'ddi', 'num_rec_drugs']:
                        k = _type + _k
                        final_result_dict[_lr][_wd][k] = dict()
                        final_result_dict[_lr][_wd][k]['mean'] = np.mean(np.array(avg_result_dict[k]))
                        final_result_dict[_lr][_wd][k]['std'] = np.std(np.array(avg_result_dict[k]))
                        msg += f"{final_result_dict[_lr][_wd][k]['mean']:.5f}({final_result_dict[_lr][_wd][k]['std']:.5f})\t"
                    if _type == '':
                        for k in ['macro_jaccard', 'macro_f1', 'macro_prauc']:
                            final_result_dict[_lr][_wd]['all_'+k] = dict()
                            final_result_dict[_lr][_wd]['all_'+k]['mean'] = np.mean(np.array(avg_result_dict['all_'+k]))
                            final_result_dict[_lr][_wd]['all_'+k]['std'] = np.std(np.array(avg_result_dict['all_'+k]))
                            msg += f"{final_result_dict[_lr][_wd]['all_'+k]['mean']:.5f}({final_result_dict[_lr][_wd]['all_'+k]['std']:.5f})\t"
                    f.write(msg+"\n")

                if args.print_medis is not None:
                    for target_medi in args.print_medis:
                        msg = f"{target_medi}\t"
                        for target_metric in ['f1', 'tp', 'tn', 'fp', 'fn', "#T"]:
                            mean = np.mean(np.array(avg_result_dict[target_medi][target_metric]))
                            std = np.std(np.array(avg_result_dict[target_medi][target_metric]))
                            msg += f"{mean:.5f}\t"
                        f.write(msg+"\n")
                    f.flush()
                print()
    return final_result_dict

ROOT_PATH = ".."

def main(args):
    dataset_version = args.dataset_version 
    INPUT_DATA_PATH = f"{ROOT_PATH}/processed_data/mimic{dataset_version}"

    table_data = pd.read_pickle(f'{INPUT_DATA_PATH}/records_table.pkl')
    table_data.head()

    if dataset_version == 3:
        table_data = table_data[['SUBJECT_ID', 'HADM_ID', 'ICD9_TEXT', 'ATC3', 'PRO_TEXT']]
    
    elif dataset_version == 4:
        table_data = table_data[['SUBJECT_ID', 'HADM_ID', 'ICD_TEXT', 'ATC3', 'PRO_TEXT']]
        
    subject_id_list = table_data['SUBJECT_ID'].unique().tolist()

    ## data split
    split_point = int(len(subject_id_list) * 2 / 3)
    train_sub_ids = subject_id_list[:split_point]
    eval_len = int(len(subject_id_list[split_point:]) / 2)

    test_sub_ids = subject_id_list[split_point:split_point + eval_len]
    val_sub_ids = subject_id_list[split_point+eval_len:]

    print(len(train_sub_ids), len(val_sub_ids), len(test_sub_ids))

    device = torch.device(f"cuda:{args.device}")

    # medi2idx
    vocabs = dill.load(open(f'{INPUT_DATA_PATH}/voc_final.pkl', "rb"))
    diag_voc, proc_voc, medi_voc = vocabs["diag_voc"], vocabs["pro_voc"], vocabs["med_voc"]
    ddi_A = dill.load(open(f"{INPUT_DATA_PATH}/ddi_A_final.pkl", "rb"))

    if args.print_medis == 'all':
        args.print_medis = [atc3_code for atc3_code in medi_voc.idx2text.values()]
        print("*** Print the performance of all medications ***")

    lr_list = args.lr
    wd_list = args.wd

    train_data, valid_data, test_data, med_cnt = get_finetune_dataset(args, table_data, train_sub_ids, val_sub_ids, test_sub_ids, diag_voc, proc_voc, medi_voc)
    print(f"train: {len(train_data['X'])}, valid: {len(valid_data['X'])}, test: {len(test_data['X'])}")

    start(args, train_data, valid_data, test_data, ddi_A, diag_voc, proc_voc, medi_voc, med_cnt, lr_list, wd_list, args.output_path, device)

import argparse, os
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_version', type = int, required = True) 

    parser.add_argument('--margin_lambda', type = float, default = 0.05)
    parser.add_argument('--dim_emb', type = int, default = 256)
    parser.add_argument('--output_path', type = str, default=None)
    parser.add_argument('--max_history_len', type = int, default=3)
    parser.add_argument('--agg_func', type = str, default = 'att')
    parser.add_argument('--print_medis', type = str)
    parser.add_argument('--device', type = int)
    
    parser.add_argument('--lr', type=str, default = '1e-4') 
    parser.add_argument('--wd', type=str, default = '1e-4') 
    parser.add_argument('--batch_size', type=int, default = 16)
    parser.add_argument('--epochs', type=int, default = 100)
    parser.add_argument('--enc_dropout', default = 0.3, type=float)
    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--num_iterations', type=int, default=1)
    
    parser.add_argument('--test_only', action='store_true')
    parser.add_argument('--test_model_path', type=str)

    parser.add_argument('--valid_step', default = 1, type = int)
    args = parser.parse_args()

    print(args)

    # Generate model save path
    if args.save_model and args.output_path is not None:
        save_tag = args.output_path.split("/")[-1].split(".")[0]
        model_save_path = f"./{save_tag}/"

        if not os.path.exists(model_save_path):
            os.makedirs(model_save_path)
    else:
        model_save_path = None

    args.model_func = EHRMedRecTransformer

    print(f"Use Model: {args.model_func}")

    # Medications to print
    if args.print_medis.endswith('.txt'):
        with open(f"{args.print_medis}") as f:
            file_data = f.readlines()
        args.print_medis = [line.strip() for line in file_data]    
    
    print(f"Printed medications: {args.print_medis}")

    if args.lr is not None:
        lr_list = []
        for _lr in args.lr.split(','):
            lr_list.append(float(_lr))
        args.lr = lr_list

    if args.wd is not None:
        wd_list = []
        for _wd in args.wd.split(','):
            wd_list.append(float(_wd))
        args.wd = wd_list

    main(args)