import torch
import numpy as np
from collections import defaultdict

def linear_decay_schedule(current_step: int, total_steps: int, warmup_steps: int):
    if current_step < warmup_steps:
        return max(0.0001, current_step / warmup_steps)
    return max(0.0001, (total_steps - current_step) / (total_steps - warmup_steps))

def print_performance_for_target_medis(target_medis, y_pred, gt_y, medi_voc):
    if type(y_pred) is not torch.Tensor:
        y_pred = torch.tensor(y_pred) 

    all_medis = set(list(range(len(medi_voc.idx2text))))

    stats_dict = defaultdict(int)
    stats_for_each_medi = defaultdict(defaultdict)

    for k in ['tp', 'tn', 'fp', 'fn', 'precision', 'recall', 'f1', '#D', '#T']:
        stats_dict[k] = defaultdict(int)
        stats_for_each_medi[k] = []

    for pred, answer in zip(y_pred, gt_y):
        if type(pred) is not torch.Tensor:
            pred = torch.tensor(pred)
        if type(answer) is not torch.Tensor:
            answer = torch.tensor(answer)
        pred = set(torch.nonzero(pred).squeeze(1).tolist())
        answer = set(torch.nonzero(answer).squeeze(1).tolist())

        for medi in answer:
            stats_dict['#T'][medi] += 1
        for medi in (pred&answer):
            stats_dict['tp'][medi] +=1
        for medi in (all_medis - pred - answer):
            stats_dict['tn'][medi] +=1
        for medi in (pred-answer):
            stats_dict['fp'][medi] +=1
        for medi in (answer-pred):
            stats_dict['fn'][medi] +=1
        
    for medi in medi_voc.idx2text.keys():
        tp = stats_dict['tp'][medi]
        fp = stats_dict['fp'][medi]
        fn = stats_dict['fn'][medi]
        if tp == 0:
            stats_dict['precision'][medi] = 0
            stats_dict['recall'][medi] = 0
            stats_dict['f1'][medi] = 0
        else:
            stats_dict['precision'][medi] = tp/(tp+fp)
            stats_dict['recall'][medi] = tp/(tp+fn)
            stats_dict['f1'][medi] = 2*stats_dict['precision'][medi]*stats_dict['recall'][medi]/(stats_dict['precision'][medi]+stats_dict['recall'][medi])

    result_dict = dict()    
    msg = ""
    for target_medi_name in target_medis:
        result_dict[target_medi_name] = dict()
        k = medi_voc.text2idx[target_medi_name]
        if stats_dict['#T'][k] == 0:
            msg += f"{target_medi_name}\t0.0000\t{stats_dict['tp'][k]:3}\t{stats_dict['tn'][k]:3}\t{stats_dict['fp'][k]:3}\t{stats_dict['fn'][k]:3}\t{stats_dict['#T'][k]:3}\n"
        else:
            msg += f"{target_medi_name}\t{stats_dict['f1'][k]:.4f}\t{stats_dict['tp'][k]:3}\t{stats_dict['tn'][k]:3}\t{stats_dict['fp'][k]:3}\t{stats_dict['fn'][k]:3}\t{stats_dict['#T'][k]:3}\n"

        for target_metric in ['f1', 'tp', 'tn', 'fp', 'fn', '#T']:
            result_dict[target_medi_name][target_metric] = stats_dict[target_metric].get(k, 0)

    print(msg)

    return result_dict

def compute_ddi(pred_list, ddi_A):
    all_cnt, dd_cnt, med_cnt, visit_cnt = 0, 0, 0, 0
    for adm in pred_list:
        med_code_set = np.where(adm == 1)[0]
        visit_cnt += 1
        med_cnt += len(med_code_set)
        for i, med_i in enumerate(med_code_set):
            for j, med_j in enumerate(med_code_set):
                if j <= i:
                    continue
                all_cnt += 1
                if ddi_A[med_i, med_j] == 1 or ddi_A[med_j, med_i] == 1:
                    dd_cnt += 1

    return all_cnt, dd_cnt, med_cnt, visit_cnt

def get_batched_data(data, batch_size):
    N = len(data)
    num_batches, sz_last_batch = N // batch_size, N % batch_size
    batch_data = []
    for i in range(N // batch_size):
        batch_data.append(data[i * batch_size:(i + 1) * batch_size])
    if sz_last_batch > 0:
        batch_data.append(data[-sz_last_batch:])
    return batch_data

def statistics_with_sym(data):
    sub2last_hadm = dict()
    hadm2sub = dict()

    print('#patients ', data['SUBJECT_ID'].unique().shape)
    print('#clinical events ', len(data))
    
    diag = data['ICD9_TEXT'].values
    med = data['ATC3'].values
    pro = data['PRO_TEXT'].values
    
    unique_diag = set([j for i in diag for j in list(i)])
    unique_med = set([j for i in med for j in list(i)])
    unique_pro = set([j for i in pro for j in list(i)])
    
    print(f"# diags, procs, medis: {len(unique_diag)}, {len(unique_pro)}, {len(unique_med)}")
    
    avg_diag, avg_med, avg_pro, max_diag, max_med, max_pro, cnt, max_visit, avg_visit = [0 for i in range(9)]

    for subject_id in data['SUBJECT_ID'].unique():
        item_data = data[data['SUBJECT_ID'] == subject_id]
        
        d, p, s, y = [], [], [], []
        visit_cnt = 0
        for index, row in item_data.iterrows():
            sub2last_hadm[subject_id] = row['HADM_ID']
            hadm2sub[row['HADM_ID']] = subject_id
            visit_cnt += 1
            cnt += 1
            d.extend(list(row['ICD9_TEXT']))
            p.extend(list(row['PRO_TEXT']))
            y.extend(list(row['ATC3']))
        d, p, y = set(d), set(p), set(y)
        avg_diag += len(d)
        avg_pro += len(p)
        avg_med += len(y)
        avg_visit += visit_cnt
        if len(d) > max_diag:
            max_diag = len(d)
        if len(p) > max_pro:
            max_pro = len(p)
        if len(y) > max_med:
            max_med = len(y) 
        if visit_cnt > max_visit:
            max_visit = visit_cnt

    print(f"#avg of diags, procs, medis, visits: {avg_diag/ cnt:.3f}, {avg_pro/ cnt:.3f}, {avg_med/ cnt:.3f}, {avg_visit/ len(data['SUBJECT_ID'].unique()):.3f}")
    print(f'#max of diags, procs, medis, visits: {max_diag}, {max_pro}, {max_med}, {max_visit}')
    return sub2last_hadm, hadm2sub