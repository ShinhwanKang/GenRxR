import torch, os
from torch.utils.data import Dataset
import numpy as np

LLAMA_SOS_TOKEN = '<|begin_of_text|>'
LLAMA_EOS_TOKEN = '<|eot_id|>'
PLACEHOLDER1_TOKEN = '[PH1]'
PLACEHOLDER2_TOKEN = '[PH2]'
PLACEHOLDER3_TOKEN = '[PH3]'

def get_target_augmented_dataset(args, target_medi_list, diag_voc, proc_voc, medi_voc, med_cnt=None):
    def clean_result_list(_text):
        result_list = []
        word = ""
        on_word = False
        for _char in _text:
            if on_word and _char == "@":
                on_word = False
                result_list.append(word)
                word = ""
            elif not on_word and _char == "@":
                on_word = True
            else:
                if on_word:
                    word += _char

        return result_list

    AUG_DATA_PATH = args.aug_data_path

    proc_start_idx = len(diag_voc.idx2text)
    medi_start_idx = len(diag_voc.idx2text) + len(proc_voc.idx2text)    

    file_list = []

    for target_medi in target_medi_list:
        cur_file_list = os.listdir(f"./{AUG_DATA_PATH}/{target_medi}/")
        if args.num_augs > 0: 
            cur_file_list = cur_file_list[:args.num_augs]
        file_list += cur_file_list
        
    print(f"Target Medication List:{target_medi_list}")
    print(f"Num Augmented Files: {len(file_list)}")     

    num_diags, num_procs, num_medis = [], [], []
    num_ori_diags, num_ori_procs, num_ori_medis = [], [], []
    num_aug_diags, num_aug_procs, num_aug_medis = [], [], []
    cf_X, cf_y = [], []
    for file_name in file_list:
        if file_name.endswith(".txt"): 
            generated_data = []
            target_medi = file_name.split("-")[0]

            with open(f"./{AUG_DATA_PATH}/{target_medi}/{file_name}", "r") as f:
                lines = f.readlines()

                ori_flag = False
                aug_flag = False
                diag_flag, proc_flag, medi_flag = False, False, False

                output_flag = False
                first_visit_flag, second_visit_flag, third_visit_flag = False, False, False
                for line in lines:
                    line = line.replace("\n","")
                    if len(line) == 0:
                        continue

                    line = line.replace("*","")
                    lower_line = line.lower()

                    if "counterfactual data for patient" in lower_line:
                        output_flag = True
                        continue

                    if output_flag and "first" in lower_line and  "visit" in lower_line:
                        first_visit_flag, second_visit_flag, third_visit_flag = True, False, False
                        output_flag = False
                        
                        ori_diags, ori_procs, ori_medis = [], [], []
                        aug_diags, aug_procs, aug_medis = [], [], []

                        ori_flag = False
                        aug_flag = False
                        diag_flag, proc_flag, medi_flag = False, False, False
                        continue

                    if first_visit_flag and "second" in lower_line and  "visit" in lower_line:
                        # Save the first visit
                        _ori_diags, _ori_procs, _ori_medis = [], [], []
                        _aug_diags, _aug_procs, _aug_medis = [], [], []
                        for diag in ori_diags:
                            if diag in diag_voc.text2idx:
                                _ori_diags.append(diag)
                        for proc in ori_procs:
                            if proc in proc_voc.text2idx:
                                _ori_procs.append(proc)
                        for medi in ori_medis:
                            if medi in medi_voc.text2idx:
                                _ori_medis.append(medi)
                        
                        for diag in aug_diags:
                            if diag in diag_voc.text2idx:
                                _aug_diags.append(diag)
                        for proc in aug_procs:
                            if proc in proc_voc.text2idx:
                                _aug_procs.append(proc)
                        for medi in aug_medis:
                            if medi in medi_voc.text2idx:
                                _aug_medis.append(medi)

                        num_ori_diags.append(len(_ori_diags))
                        num_ori_procs.append(len(_ori_procs))
                        num_ori_medis.append(len(_ori_medis))
                        num_aug_diags.append(len(_aug_diags))
                        num_aug_procs.append(len(_aug_procs))
                        num_aug_medis.append(len(_aug_medis))

                        generated_data.append([_ori_diags+_aug_diags, _ori_procs+_aug_procs, _ori_medis+_aug_medis])

                        ori_diags, ori_procs, ori_medis = [], [], []
                        aug_diags, aug_procs, aug_medis = [], [], []

                        first_visit_flag, second_visit_flag, third_visit_flag = False, True, False
                        output_flag = False

                        ori_flag = False
                        aug_flag = False
                        diag_flag, proc_flag, medi_flag = False, False, False
                        continue

                    elif second_visit_flag and "third" in lower_line and  "visit" in lower_line:
                        # Save the first visit
                        _ori_diags, _ori_procs, _ori_medis = [], [], []
                        _aug_diags, _aug_procs, _aug_medis = [], [], []
                        for diag in ori_diags:
                            if diag in diag_voc.text2idx:
                                _ori_diags.append(diag)
                        for proc in ori_procs:
                            if proc in proc_voc.text2idx:
                                _ori_procs.append(proc)
                        for medi in ori_medis:
                            if medi in medi_voc.text2idx:
                                _ori_medis.append(medi)
                        
                        for diag in aug_diags:
                            if diag in diag_voc.text2idx:
                                _aug_diags.append(diag)
                        for proc in aug_procs:
                            if proc in proc_voc.text2idx:
                                _aug_procs.append(proc)
                        for medi in aug_medis:
                            if medi in medi_voc.text2idx:
                                _aug_medis.append(medi)

                        num_ori_diags.append(len(_ori_diags))
                        num_ori_procs.append(len(_ori_procs))
                        num_ori_medis.append(len(_ori_medis))
                        num_aug_diags.append(len(_aug_diags))
                        num_aug_procs.append(len(_aug_procs))
                        num_aug_medis.append(len(_aug_medis))

                        generated_data.append([_ori_diags+_aug_diags, _ori_procs+_aug_procs, _ori_medis+_aug_medis])

                        ori_diags, ori_procs, ori_medis = [], [], []
                        aug_diags, aug_procs, aug_medis = [], [], []

                        first_visit_flag, second_visit_flag, third_visit_flag = False, False, True
                        output_flag = False

                        ori_flag = False
                        aug_flag = False
                        diag_flag, proc_flag, medi_flag = False, False, False

                        continue

                    if first_visit_flag or second_visit_flag or third_visit_flag:
                        if "original" in lower_line:
                            ori_flag = True
                            aug_flag = False
                            if "diagnoses" in lower_line:
                                diag_flag, proc_flag, medi_flag = True, False, False
                            elif "procedure" in lower_line:
                                diag_flag, proc_flag, medi_flag = False, True, False
                            elif "medication" in lower_line:
                                diag_flag, proc_flag, medi_flag = False, False, True

                        if "new" in lower_line:
                            ori_flag = False
                            aug_flag = True
                            if "diagnoses" in lower_line:
                                diag_flag, proc_flag, medi_flag = True, False, False
                            elif "procedure" in lower_line:
                                diag_flag, proc_flag, medi_flag = False, True, False
                            elif "medication" in lower_line:
                                diag_flag, proc_flag, medi_flag = False, False, True

                        if ori_flag:
                            if diag_flag:
                                _result = clean_result_list(line)
                                ori_diags += _result
                            elif proc_flag:
                                _result = clean_result_list(line)
                                ori_procs += _result
                            elif medi_flag:
                                _result = line.replace("@","").split("[")[-1].split("]")[0].replace("-","").replace("\n","").replace("[","").replace("]","").replace(" ","").split(",")
                                ori_medis += _result

                        elif aug_flag:
                            if diag_flag:
                                _result = clean_result_list(line)
                                aug_diags += _result
                            elif proc_flag:
                                _result = clean_result_list(line)
                                aug_procs += _result
                            elif medi_flag:
                                _result = line.replace("@","").split("[")[-1].split("]")[0].replace("-","").replace("\n","").replace("[","").replace("]","").replace(" ","").split(",")
                                aug_medis += _result

                if len(ori_diags) != 0 or len(ori_procs) != 0 or len(ori_medis) != 0 or len(aug_diags) != 0 or len(aug_procs) != 0 or len(aug_medis) != 0:
                    _ori_diags, _ori_procs, _ori_medis = [], [], []
                    _aug_diags, _aug_procs, _aug_medis = [], [], []
                    for diag in ori_diags:
                        if diag in diag_voc.text2idx:
                            _ori_diags.append(diag)
                    for proc in ori_procs:
                        if proc in proc_voc.text2idx:
                            _ori_procs.append(proc)
                    for medi in ori_medis:
                        if medi in medi_voc.text2idx:
                            _ori_medis.append(medi)
                    
                    for diag in aug_diags:
                        if diag in diag_voc.text2idx:
                            _aug_diags.append(diag)
                    for proc in aug_procs:
                        if proc in proc_voc.text2idx:
                            _aug_procs.append(proc)
                    for medi in aug_medis:
                        if medi in medi_voc.text2idx:
                            _aug_medis.append(medi)

                    num_ori_diags.append(len(_ori_diags))
                    num_ori_procs.append(len(_ori_procs))
                    num_ori_medis.append(len(_ori_medis))
                    num_aug_diags.append(len(_aug_diags))
                    num_aug_procs.append(len(_aug_procs))
                    num_aug_medis.append(len(_aug_medis))

                    generated_data.append([_ori_diags+_aug_diags, _ori_procs+_aug_procs, _ori_medis+_aug_medis])
                    
            cf_data = []
            for (diags, procs, medis) in generated_data:
                _diags = []
                for diag in diags:
                    _diags.append(diag_voc.text2idx[diag])
                _procs = []
                for proc in procs:
                    _procs.append(proc_start_idx + proc_voc.text2idx[proc])
                _medis = []
                for medi in medis:
                    _medis.append(medi_start_idx + medi_voc.text2idx[medi])

                cf_data.append([_diags, _procs, _medis])

                num_diags.append(len(_diags))
                num_procs.append(len(_procs))
                num_medis.append(len(_medis))

            history = []
            for (diags, procs, medis) in cf_data:
                if len(diags) == 0 or len(procs) == 0 or len(medis) == 0:
                    continue

                medis = sorted(list(medis), key=lambda x: med_cnt[medi_voc.idx2text[x-medi_start_idx]])

                if len(history) > 0:
                    cf_X.append(history + [[list(diags), list(procs), list(medis)]])   
                elif len(history) == 0:
                    cf_X.append([[list(diags), list(procs), list(medis)]])  
                cf_y.append(list(medis))
                history.append([list(diags), list(procs), list(medis)])

    print(f"Avg. of Num Ori Diag/Procs/Medis:{np.mean(num_ori_diags)}/{np.mean(num_ori_procs)}/{np.mean(num_ori_medis)}")
    print(f"Avg. of Num Added Diag/Procs/Medis:{np.mean(num_aug_diags)}/{np.mean(num_aug_procs)}/{np.mean(num_aug_medis)}")
    print(f"Avg. of Num New Diag/Procs/Medis:{np.mean(num_diags)}/{np.mean(num_procs)}/{np.mean(num_medis)}")
    
    print(f"Lengh of cf_X:{len(cf_X)}\tcf_y:{len(cf_y)}")

    return cf_X, cf_y

def get_finetune_dataset(args, table_data, train_sub_ids, valid_sub_ids, test_sub_ids, diag_voc, proc_voc, medi_voc, target_medis = None, use_counterfactual = False):
    lambda_aug = args.lambda_aug if use_counterfactual else 0.0
    
    if args.dataset_version == 3:
        diag_key = 'ICD9_TEXT'
    elif args.dataset_version == 4:
        diag_key = 'ICD_TEXT'
    else:
        raise ValueError(f"Please confirm the dataset version:{args.dataset_version}")

    proc_start_idx = len(diag_voc.idx2text)
    medi_start_idx = len(diag_voc.idx2text) + len(proc_voc.idx2text)  

    print("Sort medications by the frequency of the medication (rare first)")
    num_adms = 0
    med_cnt = dict()
    for _medi in medi_voc.text2idx.keys():
        med_cnt[_medi] = 0

    for sub_id in train_sub_ids:
        for idx, row in enumerate(table_data[table_data['SUBJECT_ID'] == sub_id].iterrows()):
            row = row[1]
            for _medi in row['ATC3']:
                med_cnt[_medi] = med_cnt[_medi] + 1
            num_adms += 1
    med_cnt['num_adms'] = num_adms    

    train_X, valid_X, test_X = [], [], []
    train_y, valid_y, test_y = [], [], []
    train_adm_ids = []
    for sub_id in train_sub_ids:
        history = []
        for idx, row in enumerate(table_data[table_data['SUBJECT_ID'] == sub_id].iterrows()):
            cur_diags, cur_procs, cur_medis = set(), set(), set()

            row = row[1]
            for _diag in row[diag_key]:
                cur_diags.add(diag_voc.text2idx[_diag])
            for _proc in row['PRO_TEXT']:
                cur_procs.add(proc_start_idx + proc_voc.text2idx[_proc])
            for _medi in row['ATC3']:
                cur_medis.add(medi_start_idx + medi_voc.text2idx[_medi])

            cur_medis = sorted(list(cur_medis), key=lambda x: med_cnt[medi_voc.idx2text[x-medi_start_idx]])
            
            if len(history) > 0: 
                train_X.append(history + [[list(cur_diags), list(cur_procs), list(cur_medis)]]) 
            elif len(history) == 0:
                train_X.append([[list(cur_diags), list(cur_procs), list(cur_medis)]])
            train_y.append(list(cur_medis))
            train_adm_ids.append(str(row['HADM_ID']))

            history.append([list(cur_diags), list(cur_procs), list(cur_medis)])

    valid_sub_infos = []
    valid_flag_for_single_visit = [] 
    for sub_idx, sub_id in enumerate(valid_sub_ids):
        _sub_idx = sub_idx + 1

        length = len(table_data[table_data['SUBJECT_ID'] == sub_id])
        history = []
        for idx, row in enumerate(table_data[table_data['SUBJECT_ID'] == sub_id].iterrows()):
            cur_diags, cur_procs, cur_medis = set(), set(), set()

            row = row[1]
            for _diag in row[diag_key]:
                cur_diags.add(diag_voc.text2idx[_diag])
            for _proc in row['PRO_TEXT']:
                cur_procs.add(proc_start_idx + proc_voc.text2idx[_proc])
            for _medi in row['ATC3']:
                cur_medis.add(medi_start_idx + medi_voc.text2idx[_medi])

            cur_medis = sorted(list(cur_medis), key=lambda x: med_cnt[medi_voc.idx2text[x-medi_start_idx]])

            if len(history) > 0:
                valid_X.append(history + [[list(cur_diags), list(cur_procs), list(cur_medis)]])
                 
            elif len(history) == 0:
                valid_X.append([[list(cur_diags), list(cur_procs), list(cur_medis)]])
                
            valid_y.append(list(cur_medis))

            history.append([list(cur_diags), list(cur_procs), list(cur_medis)])
            valid_sub_infos.append(_sub_idx)

            if idx == 0:
                valid_flag_for_single_visit.append(_sub_idx)
            else:
                valid_flag_for_single_visit.append(-_sub_idx)

    test_sub_infos = []
    test_flag_for_single_visit = []
    for sub_idx, sub_id in enumerate(test_sub_ids):
        _sub_idx = sub_idx + 1

        length = len(table_data[table_data['SUBJECT_ID'] == sub_id])
        history = []
        for idx, row in enumerate(table_data[table_data['SUBJECT_ID'] == sub_id].iterrows()):
            cur_diags, cur_procs, cur_medis = set(), set(), set()

            row = row[1]
            for _diag in row[diag_key]:
                cur_diags.add(diag_voc.text2idx[_diag])
            for _proc in row['PRO_TEXT']:
                cur_procs.add(proc_start_idx + proc_voc.text2idx[_proc])
            for _medi in row['ATC3']:
                cur_medis.add(medi_start_idx + medi_voc.text2idx[_medi])

            cur_medis = sorted(list(cur_medis), key=lambda x: med_cnt[medi_voc.idx2text[x-medi_start_idx]])

            if len(history) > 0:
                test_X.append(history + [[list(cur_diags), list(cur_procs), list(cur_medis)]])
                   
            elif len(history) == 0:
                test_X.append([[list(cur_diags), list(cur_procs), list(cur_medis)]])
                
            test_y.append(list(cur_medis))

            history.append([list(cur_diags), list(cur_procs), list(cur_medis)])

            test_sub_infos.append(_sub_idx)

            if idx == 0:
                test_flag_for_single_visit.append(_sub_idx)
            else:
                test_flag_for_single_visit.append(-_sub_idx)

    valid_flag_for_single_visit = np.array(valid_flag_for_single_visit)
    test_flag_for_single_visit = np.array(test_flag_for_single_visit)

    num_aug_data = 0

    if use_counterfactual:
        cf_X, cf_y = get_target_augmented_dataset(args, target_medis, diag_voc, proc_voc, medi_voc, med_cnt)
        train_X += cf_X
        train_y += cf_y
        num_aug_data = len(cf_X)

    train_data = {'X': train_X, 'y': train_y, 'weights': [1]*(len(train_X)-num_aug_data) + [lambda_aug]*num_aug_data, 'adm_ids': train_adm_ids}
    valid_data = {'X': valid_X, 'y': valid_y, 'sub_info': np.array(valid_sub_infos), 'single_flag': valid_flag_for_single_visit}
    test_data = {'X': test_X, 'y': test_y, 'sub_info': np.array(test_sub_infos), 'single_flag': test_flag_for_single_visit}    

    print("num single visit in valid/test:", np.sum(valid_flag_for_single_visit > 0), np.sum(test_flag_for_single_visit > 0))

    return train_data, valid_data, test_data, med_cnt

import random

class EHRDataset(Dataset):
    def __init__(self, args, X, y, w, hparam_dict = None):
        dim_out = hparam_dict['num_medis']
        start_medi_idx = hparam_dict['num_diags'] + hparam_dict['num_procs']
        
        self.margin_y = []
        if self.use_dec:
            for l in y:
                _len = len(l)
                _temp = (np.array(l)-start_medi_idx).tolist() + [-1]*(dim_out-_len)
                self.margin_y.append(_temp)
            self.margin_y = torch.tensor(self.margin_y)
        else:
            for l in y:
                _len = len(l)
                _temp = (np.array(l)-start_medi_idx).tolist() + [-1]*(dim_out-_len)
                self.margin_y.append(_temp)
            self.margin_y = torch.tensor(self.margin_y)

        self.y = []
        for l in y:
            _temp = np.zeros(dim_out)
            _temp[np.array(l)-start_medi_idx] = 1
            self.y.append(_temp.tolist())
        self.y = torch.tensor(self.y)

        self.hist_len, self.dp_len, self.m_len = [], [], []
        for _x in X:
            self.hist_len.append(len(_x)-1)
            max_dp_len, max_m_len = 0, 0
            for _visit_idx, _visit in enumerate(_x):
                max_dp_len = max(max_dp_len, len(_visit[0]) + len(_visit[1]))

                if _visit_idx != len(_x)-1:
                    max_m_len = max(max_m_len, len(_visit[2]))

            self.dp_len.append(max_dp_len)
            self.m_len.append(max_m_len)
        self.hist_len = torch.tensor(self.hist_len, dtype=torch.long)
        self.dp_len = torch.tensor(self.dp_len, dtype=torch.long)
        self.m_len = torch.tensor(self.m_len, dtype=torch.long)

        self.X = X

        if w is None: 
            self.weight = torch.tensor([1]*len(X))
        else:
            self.weight = torch.tensor(w)

        assert len(self.X) == len(self.y) == len(self.weight) == len(self.hist_len) == len(self.dp_len) == len(self.m_len), \
                print(f"Please confirm the length of X:{len(self.X)}, y:{len(self.y)}, weight:{len(self.weight)}, hist_len:{len(self.hist_len)}, dp_len:{len(self.dp_len)}, m_len:{len(self.m_len)}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.return_margin_y:
            return self.X[idx], self.y[idx], self.margin_y[idx], self.weight[idx], \
                self.hist_len[idx], self.dp_len[idx], self.m_len[idx]
        else:
            return self.X[idx], self.y[idx], self.weight[idx], \
                self.hist_len[idx], self.dp_len[idx], self.m_len[idx]

class EHR_collate_fn:
    def __init__(self):
        pass
    def __call__(self, batch):
        if self.return_margin_y:
            X, y, margin_y, weights, hist_lens, dp_lens, m_lens = zip(*batch)
            
            if not self.use_dec:
                y = torch.stack(y, dim = 0)
            
            return X, y, torch.stack(margin_y, dim=0), \
                torch.stack(weights, dim=0), torch.stack(hist_lens, dim=0), \
                torch.stack(dp_lens, dim=0), torch.stack(m_lens, dim=0)
        
        else:
            X, y, weights, hist_lens, dp_lens, m_lens = zip(*batch)
            if not self.use_dec: 
                y = torch.stack(y, dim = 0)

            return X, y, \
                torch.stack(weights, dim=0), torch.stack(hist_lens, dim=0), \
                torch.stack(dp_lens, dim=0), torch.stack(m_lens, dim=0)

class EHRLLMFinetuneDataset(Dataset):
    def __init__(self, data, diag_voc, proc_voc, medi_voc, is_train, max_history_len):
        self.max_history_len = max_history_len

        all_medication_list = medi_voc.text2idx.keys()
        all_medication_list = sorted(all_medication_list)

        self.y_idxs, self.y_texts = [], []
        self.diag_idxs, self.diag_texts = [], []
        self.proc_idxs, self.proc_texts = [], []

        self.prev_diag_idxs, self.prev_proc_idxs, self.prev_medi_idxs = [], [], []
        self.prev_diag_texts, self.prev_proc_texts, self.prev_medi_texts = [], [], []
        self.hist_lens, self.prev_dp_lens, self.prev_m_lens = [], [], []

        num_diags = len(diag_voc.idx2text.keys())
        num_procs = len(proc_voc.idx2text.keys())

        SOS_TOKEN = LLAMA_SOS_TOKEN
        EOS_TOKEN = LLAMA_EOS_TOKEN
        EOS_IDX = len(medi_voc.idx2text.keys()) + 1
        
        self.is_train = is_train
        if not is_train:
            self.sub_info = data['sub_info']
            self.single_flag = data['single_flag']
        
        else:
            self.aug_weight = data['weights']

        for _x, _y in zip(data['X'], data['y']):
            hist_len = len(_x) - 1
            if hist_len > max_history_len:
                _x = _x[-(max_history_len+1):]
                hist_len = max_history_len

            if hist_len > 0:
                max_dp_len, max_m_len = 0, 0
                history_diag_idxs, history_proc_idxs, history_medi_idxs = [], [], []
                history_diag_texts, history_proc_texts, history_medi_texts = [], [], []
                for idx, hist_info in enumerate(_x[:-1]):
                    _diag_idxs, _proc_idxs, _medi_idxs = hist_info
                    history_diag_idxs.append(_diag_idxs)
                    history_diag_texts.append([f"{diag_voc.idx2text[diag]}{PLACEHOLDER2_TOKEN}" for diag in _diag_idxs])

                    history_proc_idxs.append(_proc_idxs)
                    history_proc_texts.append([f"{proc_voc.idx2text[proc - num_diags]}{PLACEHOLDER2_TOKEN}" for proc in _proc_idxs])

                    history_medi_idxs.append([x - num_diags - num_procs for x in _medi_idxs])
                    history_medi_texts.append([f"{medi_voc.idx2text[medi_idx - num_diags - num_procs]}{PLACEHOLDER3_TOKEN}" for medi_idx in _medi_idxs])

                    max_dp_len = max(max_dp_len, len(_diag_idxs) + len(_proc_idxs))
                    max_m_len = max(max_m_len, len(_medi_idxs))

                self.prev_diag_idxs.append(history_diag_idxs)
                self.prev_proc_idxs.append(history_proc_idxs)
                self.prev_medi_idxs.append(history_medi_idxs)

                self.prev_diag_texts.append(history_diag_texts)
                self.prev_proc_texts.append(history_proc_texts)
                self.prev_medi_texts.append(history_medi_texts)

                self.hist_lens.append(hist_len)
                self.prev_dp_lens.append(max_dp_len)
                self.prev_m_lens.append(max_m_len)
            else:
                self.prev_diag_idxs.append([])
                self.prev_proc_idxs.append([])
                self.prev_medi_idxs.append([])

                self.prev_diag_texts.append([])
                self.prev_proc_texts.append([])
                self.prev_medi_texts.append([])

                self.hist_lens.append(0)
                self.prev_dp_lens.append(-1)
                self.prev_m_lens.append(-1)

            cur_info = _x[-1]

            diag_idxs, diag_texts = [], []
            for idx, diag in enumerate(cur_info[0]):
                diag_texts.append(f"{diag_voc.idx2text[diag]}{PLACEHOLDER1_TOKEN}")
                diag_idxs.append(diag)
                
            proc_idxs, proc_texts = [], []
            for idx, proc in enumerate(cur_info[1]):
                proc_texts.append(f"{proc_voc.idx2text[proc - num_diags]}{PLACEHOLDER1_TOKEN}")
                proc_idxs.append(proc)

            target_str = ''
            if is_train:
                for y_idx, cur_medi_idx in enumerate(_y):
                    medi_text = medi_voc.idx2text[cur_medi_idx - num_diags - num_procs]
                    target_str += f"{medi_text}," 
     
            self.y_idxs.append([cur_medi_idx - num_diags - num_procs for cur_medi_idx in _y] + [EOS_IDX])
            self.y_texts.append(target_str + EOS_TOKEN)
                
            self.diag_idxs.append(diag_idxs)
            self.proc_idxs.append(proc_idxs)
            self.diag_texts.append(diag_texts)
            self.proc_texts.append(proc_texts)

    def __len__(self):
        return len(self.y_idxs)

    def __getitem__(self, idx):
        if self.is_train:
            return self.y_idxs[idx], self.y_texts[idx], self.diag_idxs[idx], self.diag_texts[idx], self.proc_idxs[idx], self.proc_texts[idx],\
                self.prev_diag_idxs[idx], self.prev_diag_texts[idx], self.prev_proc_idxs[idx], self.prev_proc_texts[idx], self.prev_medi_idxs[idx], self.prev_medi_texts[idx], self.hist_lens[idx], self.prev_dp_lens[idx], self.prev_m_lens[idx], self.aug_weight[idx]
        else:
            return self.y_idxs[idx], self.y_texts[idx], self.diag_idxs[idx], self.diag_texts[idx], self.proc_idxs[idx], self.proc_texts[idx],\
                self.prev_diag_idxs[idx], self.prev_diag_texts[idx], self.prev_proc_idxs[idx], self.prev_proc_texts[idx], self.prev_medi_idxs[idx], self.prev_medi_texts[idx], self.hist_lens[idx], self.prev_dp_lens[idx], self.prev_m_lens[idx],\
                self.sub_info[idx], self.single_flag[idx]

class EHRLLMFinetune_collate_fn:
    def __init__(self, tokenizer, diag_voc, proc_voc, medi_voc, is_train):
        self.tokenizer = tokenizer
        self.is_train = is_train

        self.diag_voc = diag_voc
        self.proc_voc = proc_voc
        self.medi_voc = medi_voc

        self.num_diags = len(diag_voc.idx2text.keys())
        self.num_procs = len(proc_voc.idx2text.keys())

        self.cand_text_list, self.cand_idx_list = [], []
        for medi_text in medi_voc.text2idx.keys():
            _medi_text = medi_text
            self.cand_text_list.append(f"{_medi_text}{PLACEHOLDER1_TOKEN}")
            self.cand_idx_list.append(medi_voc.text2idx[medi_text])

        self.intro_prompts = [
            "Below is the patient's medical information:\n\n",
            "Here are the details of the patient's medical condition:\n\n"]

        self.diag_prompts = [
            "The patient is currently diagnosed with [DIAGHERE].",
            "Currently, the patient has been diagnosed as follows: [DIAGHERE].",
            "The present diagnoses for this patient include: [DIAGHERE]."]

        self.proc_prompts = [
            "During this visit, the patient has undergone the following procedures: [PROCHERE].",
            "Medical procedures in the current visit are as follows: [PROCHERE].",
            "The patient received these procedures during the current visit: [PROCHERE]."]


        self.prev_prompts = [
            "In a previous visit, the patient was diagnosed with [PREV_DIAGHERE], underwent [PREV_PROCHERE], and was prescribed [PREV_MEDIHERE].",
            "During an earlier visit, this patient had the following diagnoses: [PREV_DIAGHERE], procedures: [PREV_PROCHERE], and was prescribed [PREV_MEDIHERE].",
            "From the patient's history, we know they had [PREV_DIAGHERE], underwent [PREV_PROCHERE], and were prescribed [PREV_MEDIHERE]."]

        self.cand_prompts = ["The medication candidates are [CANDHERE].", 
                            "The following medications are the candidates: [CANDHERE].", 
                            "The candidates are [CANDHERE]."]
        
        hidden_cot = "Please carefully reason about the patient's condition step by step in your mind, without revealing your reasoning or thought process."

        self.medi_prompts_wo_hist = [
            f"Based on the patient's current condition, and from the given medication candidates, please recommend medications that have not already been predicted for the patient. {hidden_cot} Output your final recommendations as a comma-separated list only. The recommended medications are:",
            f"Please suggest appropriate medications from the provided medication candidates, excluding those already predicted. {hidden_cot} Provide your answer in a comma-separated format. The predicted medications are:",
            f"Please list the suggested medications that have not been predicted yet, choosing from the available medication candidates. {hidden_cot} Output only the medication codes as a comma-separated list. The appropriate medications are:"
        ]

        self.medi_prompts_w_hist = [
            f"Please recommend medications from the given candidates, prioritizing the current condition but incorporating past prescriptions if relevant. {hidden_cot} Output them as a comma-separated list only. The recommended medications are:",
            f"Suggest the final medications from the available candidates. If applicable, refer to past prescriptions, but focus on the present condition. {hidden_cot} Provide the final list in comma-separated format. The predicted medications are:",
            f"If relevant, incorporate the patient's previous prescription history, but always prioritize the current condition while selecting from the given medication candidates. {hidden_cot} Please output only the recommended medications as comma-separated codes. The suggested medications are:"
        ]

    def __call__(self, batch):
        if self.is_train:
            y_idxs, y_texts, diag_idxs, diag_texts, proc_idxs, proc_texts, prev_diag_idxs, prev_diag_texts, prev_proc_idxs, prev_proc_texts, prev_medi_idxs, prev_medi_texts, \
                hist_lens, prev_dp_lens, prev_m_lens, aug_weights = zip(*batch)
        else:
            y_idxs, y_texts, diag_idxs, diag_texts, proc_idxs, proc_texts, prev_diag_idxs, prev_diag_texts, prev_proc_idxs, prev_proc_texts, prev_medi_idxs, prev_medi_texts, \
                hist_lens, prev_dp_lens, prev_m_lens, sub_info, single_flag = zip(*batch)

        input_msgs, concat_idxs = [], []
        for _idx, (_diag_idxs, _diag_texts, _proc_idxs, _proc_texts) in enumerate(zip(diag_idxs, diag_texts, proc_idxs, proc_texts)):
            if hist_lens[_idx] > 0:
                EXIST_HIST = True
            else:
                EXIST_HIST = False
                        
            _diag = list(zip(_diag_idxs, _diag_texts))
            random.shuffle(_diag)
            _diag_idxs, _diag_texts = zip(*_diag)

            _diag_texts = ",".join(_diag_texts)
            _diag_texts = "[" + _diag_texts + "]"
            diag_msg = random.choice(self.diag_prompts).replace("[DIAGHERE]", _diag_texts)

            _proc = list(zip(_proc_idxs, _proc_texts))
            random.shuffle(_proc)
            _proc_idxs, _proc_texts = zip(*_proc)

            _proc_texts = ",".join(_proc_texts)
            _proc_texts = "[" + _proc_texts + "]"
            proc_msg = random.choice(self.proc_prompts).replace("[PROCHERE]", _proc_texts)

            if EXIST_HIST:
                recent_diag_idxs, recent_diag_texts = prev_diag_idxs[_idx][-1], prev_diag_texts[_idx][-1]
                recent_proc_idxs, recent_proc_texts = prev_proc_idxs[_idx][-1], prev_proc_texts[_idx][-1]
                recent_medi_idxs, recent_medi_texts = prev_medi_idxs[_idx][-1], prev_medi_texts[_idx][-1]

                prev_prompt = random.choice(self.prev_prompts)

                _prev_diag = list(zip(recent_diag_idxs, recent_diag_texts))
                random.shuffle(_prev_diag)
                recent_diag_idxs, recent_diag_texts = zip(*_prev_diag)
                _recent_diag_texts = "[" + ",".join(recent_diag_texts) + "]"

                _prev_proc = list(zip(recent_proc_idxs, recent_proc_texts))
                random.shuffle(_prev_proc)
                recent_proc_idxs, recent_proc_texts = zip(*_prev_proc)
                _recent_proc_texts = "[" + ",".join(recent_proc_texts) + "]"
    
                _recent_medi_texts = ",".join(recent_medi_texts)
                
                prev_dp_idxs = list(recent_diag_idxs) + list(recent_proc_idxs)
                prev_m_idxs = list(recent_medi_idxs)

                prev_diag_idxs[_idx][-1] = recent_diag_idxs
                prev_proc_idxs[_idx][-1] = recent_proc_idxs
                prev_medi_idxs[_idx][-1] = recent_medi_idxs
                prev_diag_texts[_idx][-1] = recent_diag_texts
                prev_proc_texts[_idx][-1] = recent_proc_texts
                prev_medi_texts[_idx][-1] = recent_medi_texts

                prev_prompt = prev_prompt.replace("[PREV_DIAGHERE]", _recent_diag_texts).replace("[PREV_PROCHERE]", _recent_proc_texts).replace("[PREV_MEDIHERE]", _recent_medi_texts)

            _cand = list(zip(self.cand_idx_list, self.cand_text_list))
            random.shuffle(_cand)
            _cand_idxs, _cand_texts = zip(*_cand)
            _cand_texts = "[" + ",".join(_cand_texts) + "]"
            cand_msg = random.choice(self.cand_prompts).replace("[CANDHERE]", _cand_texts)

            intro_msg = random.choice(self.intro_prompts)
            cur_prompt = diag_msg + proc_msg

            if EXIST_HIST:
                medi_msg = random.choice(self.medi_prompts_w_hist)
                if random.random() < 0.5:
                    input_msgs.append(intro_msg + cur_prompt + prev_prompt + cand_msg + medi_msg)
                else:
                    input_msgs.append(intro_msg + prev_prompt + cur_prompt + cand_msg + medi_msg)
                concat_idxs.append((list(_diag_idxs) + list(_proc_idxs), torch.tensor(list(_cand_idxs)), torch.tensor(prev_dp_idxs), torch.tensor(prev_m_idxs)))
            else:
                medi_msg = random.choice(self.medi_prompts_wo_hist)
                input_msgs.append(intro_msg + cur_prompt + cand_msg + medi_msg)
                concat_idxs.append((list(_diag_idxs) + list(_proc_idxs), torch.tensor(list(_cand_idxs)), [], []))

        if self.is_train:
            inputs_pair = []

            for m, t in zip(input_msgs, y_texts):
                inputs_pair.append([m, t])

            batch = self.tokenizer(inputs_pair, return_tensors="pt", padding="longest", truncation=False, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'prev_diag_idxs': prev_diag_idxs, 'prev_proc_idxs': prev_proc_idxs, 'prev_medi_idxs': prev_medi_idxs,\
                    'hist_lens': torch.tensor(hist_lens), 'prev_dp_lens': torch.tensor(prev_dp_lens), 'prev_m_lens': torch.tensor(prev_m_lens),\
                    'batch': batch, 'target': y_idxs, 'concat_idxs': concat_idxs, 'aug_weight': torch.tensor(aug_weights)}
        
        else:
            batch = self.tokenizer(input_msgs, return_tensors="pt", padding="longest", truncation=False, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'prev_diag_idxs': prev_diag_idxs, 'prev_proc_idxs': prev_proc_idxs, 'prev_medi_idxs': prev_medi_idxs,\
                    'hist_lens': torch.tensor(hist_lens), 'prev_dp_lens': torch.tensor(prev_dp_lens), 'prev_m_lens': torch.tensor(prev_m_lens),\
                    'batch': batch, 'target': y_idxs, 'concat_idxs': concat_idxs, 'sub_info': torch.tensor(sub_info), 'single_flag': torch.tensor(single_flag)}

class EHRLLMInstTuneDataset(Dataset):
    def __init__(self, target_medi_path, aug_data_path, is_train):
        if target_medi_path.endswith(".txt"):
            with open(target_medi_path, "r") as f:
                target_medis = f.readlines()
            target_medi_list = [x.strip() for x in target_medis]

        file_list = []
        for target_medi in target_medi_list:
            cur_file_list = os.listdir(f"{aug_data_path}/{target_medi}/")
            
            if is_train:
                cur_file_list = cur_file_list[:29] # For training, use the first 29 files
            else:
                cur_file_list = cur_file_list[29:30] # For validation, use the last file
            file_list += cur_file_list

        self.input_list, self.output_list = [], []
                      
        old_task_prompt = "We want to generate counterfactual data to see how a patient's clinical information would change if prescribed the target medication"
        new_task_prompt = "Summarize the below patient's key medical data."

        patient_info_start_flag = "Patient Clinical Information:"
        patient_info_finish_flag = "Clinical Information for 3 different patients."

        task_instructs = (
        "Instructions:",
        "- Summarize the key points of the patient's clinical data in your own words. When referencing diagnoses, procedures, or medications, avoid simply listing their names—aim to integrate them naturally into the summary.",
        "- If there are multiple visits (with potentially different clinical contexts), provide a concise summary for each distinct context.",
        "- Keep your writing concise, avoid repeating the same sentence structure, and ensure your summary is clear and coherent."
        )

        for file_name in file_list:
            if file_name.endswith(".txt"):
                target_medi = file_name.split("-")[0]
                with open(f"{aug_data_path}/{target_medi}/{file_name}", "r") as f:
                    data = f.read()

                    data = data.split("@@@@@Answer@@@@@")

                    patient_id_list = file_name.split(".")[0].split("-")[-1].split("_")
                    patient_ano_list = []
                    for _ in range(len(patient_id_list)):
                        patient_ano_list.append(f"#{str(random.randint(1000, 100000))}")

                    common_prompt = ""

                    patient_info_flag = False
                    input_data = data[0].replace("@@@@@Input@@@@@", "").strip() # remove "Input: "
                    p_idx = -1
                    p_info_msgs = ["","",""]
                    for line in input_data.split("\n"):
                        if line == "Purpose:":
                            continue
                        elif old_task_prompt in line:
                            common_prompt += new_task_prompt + "\n"
                        elif patient_info_start_flag in line:
                            patient_info_flag = True
                            common_prompt += line + "\n"
                        elif patient_info_finish_flag in line:
                            break
                        elif "We have 3 different patients" in line:
                            pass
                        elif "Each patient has diagnoses, procedures, and medications (ATC3 codes)." in line:
                            pass
                        elif f"None of these patients have been prescribed {target_medi}" in line:
                            common_prompt += f"- The patient has not been prescribed {target_medi}.\n"
                        elif "Medical variables potentially associated with the target medication" in line:
                            common_prompt += line.strip() + "\n"
                        elif "Below is the clinical information for each patient:" in line:
                            common_prompt += "Below is the clinical information for the patient:\n"
                        elif patient_info_flag and "Patient #" in line and ":" in line:
                            p_idx += 1
                        elif patient_info_flag and "visit" in line and ("First" in line or "Second" in line or "Third" in line):
                            p_info_msgs[p_idx] += line + "\n"

                        elif patient_info_flag and "Diagnoses:" in line and "@" in line and "[" in line and "]" in line:
                            diag_list = line.replace("Diagnoses: ", "").replace("[","").replace("]","").split("@,")
                            diag_list = [x.replace("@", "").strip() for x in diag_list]
                            random.shuffle(diag_list)
                            p_info_msgs[p_idx] += "Diagnoses: [" + ", ".join(diag_list) + "]\n"

                        elif patient_info_flag and "Procedures:" in line and "@" in line and "[" in line and "]" in line:
                            proc_list = line.replace("Procedures: ", "").replace("[","").replace("]","").split("@,")
                            proc_list = [x.replace("@", "").strip() for x in proc_list]
                            random.shuffle(proc_list)
                            p_info_msgs[p_idx] += "Procedures: [" + ", ".join(proc_list) + "]\n"

                        elif patient_info_flag and "Medications:" in line and "[" in line and "]" in line:
                            medi_list = line.replace("Medications: ", "").replace("[","").replace("]","").split("@,")
                            medi_list = [x.strip() for x in medi_list]
                            random.shuffle(medi_list)
                            p_info_msgs[p_idx] += "Medications: [" + ", ".join(medi_list) + "]\n"
                        else:
                            if not patient_info_flag: # background information
                                common_prompt += line + "\n"
                        
                    for p_idx in range(len(p_info_msgs)):
                        p_info_msgs[p_idx] = common_prompt + p_info_msgs[p_idx] + "\n"
                        p_info_msgs[p_idx] = p_info_msgs[p_idx] + task_instructs[0] + "\n"
                        p_info_msgs[p_idx] = p_info_msgs[p_idx] + task_instructs[1] + "\n"
                        p_info_msgs[p_idx] = p_info_msgs[p_idx] + f"- Focus on the major conditions or treatments relevant to prescribing {target_medi}, ensuring enough medical detail to justify whether prescribing is appropriate or not.\n"
                        p_info_msgs[p_idx] = p_info_msgs[p_idx] + task_instructs[2] + "\n"
                        p_info_msgs[p_idx] = p_info_msgs[p_idx] + task_instructs[3] + "\n"
                        p_info_msgs[p_idx] = p_info_msgs[p_idx].replace("@","").strip()

                    # Output data processing
                    summarize_msgs = ["","",""]
                    output_data = data[1].replace("@", "").replace("*", "").strip()
                    p_idx = -1

                    for line in output_data.split("\n"):
                        if "selection" in line.lower() and "suitable" in line.lower():
                            break
                        elif "Patient #" in line and ":" in line and len(line) < 25:
                            p_idx += 1
                        elif p_idx >= 0:
                            summarize_msgs[p_idx] += line + "\n"

                    for p_idx in range(len(summarize_msgs)):
                        summarize_msgs[p_idx] = summarize_msgs[p_idx].replace("@","").strip()

                        self.input_list.append(p_info_msgs[p_idx])
                        self.output_list.append(summarize_msgs[p_idx])

        print("Length of target medi list: ", len(target_medi_list))
        print("Length of file list: ", len(file_list))
        print("Length of input list: ", len(self.input_list))
        print("Length of output list: ", len(self.output_list))

    def __len__(self):
        return len(self.input_list)

    def __getitem__(self, idx):
        return self.input_list[idx], self.output_list[idx]

class EHRLLMInstTune_collate_fn:
    def __init__(self, tokenizer, is_train):
        self.is_train = is_train
        self.tokenizer = tokenizer

    def __call__(self, batch):
        input_list, output_list = zip(*batch)

        if self.is_train:
            inputs_pair = []

            for m, t in zip(input_list, output_list):
                inputs_pair.append([m, t + LLAMA_EOS_TOKEN])

            batch = self.tokenizer(inputs_pair, return_tensors="pt", padding="longest", truncation=True, max_length = 2300, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'batch': batch}
        
        else:
            batch = self.tokenizer(input_list, return_tensors="pt", padding="longest", truncation=True, max_length = 2300, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'batch': batch, 'input_msgs': input_list, 'output_msgs': output_list}
           
class EHRLLMFinetuneDatasetOpenAIGPT(Dataset):
    def __init__(self, data, diag_voc, proc_voc, medi_voc, is_train, max_history_len):
        self.max_history_len = max_history_len

        all_medication_list = medi_voc.text2idx.keys()
        all_medication_list = sorted(all_medication_list)

        self.y_idxs, self.y_texts = [], []
        self.diag_idxs, self.diag_texts = [], []
        self.proc_idxs, self.proc_texts = [], []

        self.prev_diag_idxs, self.prev_proc_idxs, self.prev_medi_idxs = [], [], []
        self.prev_diag_texts, self.prev_proc_texts, self.prev_medi_texts = [], [], []
        self.hist_lens, self.prev_dp_lens, self.prev_m_lens = [], [], []

        num_diags = len(diag_voc.idx2text.keys())
        num_procs = len(proc_voc.idx2text.keys())

        EOS_TOKEN = LLAMA_EOS_TOKEN
        EOS_IDX = len(medi_voc.idx2text.keys()) + 1
        
        self.is_train = is_train
        if not is_train:
            self.sub_info = data['sub_info']
            self.single_flag = data['single_flag']
        
        else:
            self.aug_weight = data['weights']

        for _x, _y in zip(data['X'], data['y']):
            hist_len = len(_x) - 1
            if hist_len > max_history_len:
                _x = _x[-(max_history_len+1):]
                hist_len = max_history_len

            if hist_len > 0:
                # History
                max_dp_len, max_m_len = 0, 0
                history_diag_idxs, history_proc_idxs, history_medi_idxs = [], [], []
                history_diag_texts, history_proc_texts, history_medi_texts = [], [], []
                for idx, hist_info in enumerate(_x[:-1]):
                    _diag_idxs, _proc_idxs, _medi_idxs = hist_info
                    history_diag_idxs.append(_diag_idxs)
                    history_diag_texts.append([f"{diag_voc.idx2text[diag]}" for diag in _diag_idxs])

                    history_proc_idxs.append(_proc_idxs)
                    history_proc_texts.append([f"{proc_voc.idx2text[proc - num_diags]}" for proc in _proc_idxs])

                    history_medi_idxs.append([x - num_diags - num_procs for x in _medi_idxs])
                    history_medi_texts.append([f"{medi_voc.idx2text[medi_idx - num_diags - num_procs]}" for medi_idx in _medi_idxs])

                    max_dp_len = max(max_dp_len, len(_diag_idxs) + len(_proc_idxs))
                    max_m_len = max(max_m_len, len(_medi_idxs))

                self.prev_diag_idxs.append(history_diag_idxs)
                self.prev_proc_idxs.append(history_proc_idxs)
                self.prev_medi_idxs.append(history_medi_idxs)

                self.prev_diag_texts.append(history_diag_texts)
                self.prev_proc_texts.append(history_proc_texts)
                self.prev_medi_texts.append(history_medi_texts)

                self.hist_lens.append(hist_len)
                self.prev_dp_lens.append(max_dp_len)
                self.prev_m_lens.append(max_m_len)
            else:
                self.prev_diag_idxs.append([])
                self.prev_proc_idxs.append([])
                self.prev_medi_idxs.append([])

                self.prev_diag_texts.append([])
                self.prev_proc_texts.append([])
                self.prev_medi_texts.append([])

                self.hist_lens.append(0)
                self.prev_dp_lens.append(-1)
                self.prev_m_lens.append(-1)

            # Current patient's information
            cur_info = _x[-1]

            # Diagnoses
            diag_idxs, diag_texts = [], []
            for idx, diag in enumerate(cur_info[0]):
                diag_texts.append(f"{diag_voc.idx2text[diag]}") 
                diag_idxs.append(diag)
                
            proc_idxs, proc_texts = [], []
            for idx, proc in enumerate(cur_info[1]):
                proc_texts.append(f"{proc_voc.idx2text[proc - num_diags]}")
                proc_idxs.append(proc)

            target_str = ''
            if is_train:
                for y_idx, cur_medi_idx in enumerate(_y):
                    medi_text = medi_voc.idx2text[cur_medi_idx - num_diags - num_procs]
                    target_str += f"{medi_text}," 
     
            self.y_idxs.append([cur_medi_idx - num_diags - num_procs for cur_medi_idx in _y] + [EOS_IDX]) # list of indexs
            self.y_texts.append(target_str + EOS_TOKEN)
                
            self.diag_idxs.append(diag_idxs)
            self.proc_idxs.append(proc_idxs)
            self.diag_texts.append(diag_texts)
            self.proc_texts.append(proc_texts)

    def __len__(self):
        return len(self.y_idxs)

    def __getitem__(self, idx):
        if self.is_train:
            return self.y_idxs[idx], self.y_texts[idx], self.diag_idxs[idx], self.diag_texts[idx], self.proc_idxs[idx], self.proc_texts[idx],\
                self.prev_diag_idxs[idx], self.prev_diag_texts[idx], self.prev_proc_idxs[idx], self.prev_proc_texts[idx], self.prev_medi_idxs[idx], self.prev_medi_texts[idx], self.hist_lens[idx], self.prev_dp_lens[idx], self.prev_m_lens[idx], self.aug_weight[idx]
        else:
            return self.y_idxs[idx], self.y_texts[idx], self.diag_idxs[idx], self.diag_texts[idx], self.proc_idxs[idx], self.proc_texts[idx],\
                self.prev_diag_idxs[idx], self.prev_diag_texts[idx], self.prev_proc_idxs[idx], self.prev_proc_texts[idx], self.prev_medi_idxs[idx], self.prev_medi_texts[idx], self.hist_lens[idx], self.prev_dp_lens[idx], self.prev_m_lens[idx],\
                self.sub_info[idx], self.single_flag[idx]

class EHRLLMFinetuneOpenAIGPT_collate_fn:
    def __init__(self, tokenizer, diag_voc, proc_voc, medi_voc, is_train):
        self.tokenizer = tokenizer
        self.is_train = is_train

        self.diag_voc = diag_voc
        self.proc_voc = proc_voc
        self.medi_voc = medi_voc

        self.num_diags = len(diag_voc.idx2text.keys())
        self.num_procs = len(proc_voc.idx2text.keys())

        self.cand_text_list, self.cand_idx_list = [], []
        for medi_text in medi_voc.text2idx.keys():
            _medi_text = medi_text
            self.cand_text_list.append(f"{_medi_text}")
            self.cand_idx_list.append(medi_voc.text2idx[medi_text])

        self.intro_prompts = [
            "Below is the patient's medical information:\n\n",
            "Here are the details of the patient's medical condition:\n\n"]

        self.diag_prompts = [
            "The patient is currently diagnosed with [DIAGHERE].",
            "Currently, the patient has been diagnosed as follows: [DIAGHERE].",
            "The present diagnoses for this patient include: [DIAGHERE]."]

        self.proc_prompts = [
            "During this visit, the patient has undergone the following procedures: [PROCHERE].",
            "Medical procedures in the current visit are as follows: [PROCHERE].",
            "The patient received these procedures during the current visit: [PROCHERE]."]

        self.prev_prompts = [
            "In a previous visit, the patient was diagnosed with [PREV_DIAGHERE], underwent [PREV_PROCHERE], and was prescribed [PREV_MEDIHERE].",
            "During an earlier visit, this patient had the following diagnoses: [PREV_DIAGHERE], procedures: [PREV_PROCHERE], and was prescribed [PREV_MEDIHERE].",
            "From the patient's history, we know they had [PREV_DIAGHERE], underwent [PREV_PROCHERE], and were prescribed [PREV_MEDIHERE]."]

        self.cand_prompts = ["The medication candidates are [CANDHERE].", 
                            "The following medications are the candidates: [CANDHERE].", 
                            "The candidates are [CANDHERE]."]
        
        hidden_cot = "Please carefully reason about the patient's condition step by step in your mind, without revealing your reasoning or thought process."

        self.medi_prompts_wo_hist = [
            f"Based on the patient's current condition, and from the given medication candidates, please recommend medications that have not already been predicted for the patient. {hidden_cot} Output your final recommendations as a comma-separated list only. The recommended medications are:",
            f"Please suggest appropriate medications from the provided medication candidates, excluding those already predicted. {hidden_cot} Provide your answer in a comma-separated format. The predicted medications are:",
            f"Please list the suggested medications that have not been predicted yet, choosing from the available medication candidates. {hidden_cot} Output only the medication codes as a comma-separated list. The appropriate medications are:"
        ]

        self.medi_prompts_w_hist = [
            f"Please recommend medications from the given candidates, prioritizing the current condition but incorporating past prescriptions if relevant. {hidden_cot} Output them as a comma-separated list only. The recommended medications are:",
            f"Suggest the final medications from the available candidates. If applicable, refer to past prescriptions, but focus on the present condition. {hidden_cot} Provide the final list in comma-separated format. The predicted medications are:",
            f"If relevant, incorporate the patient's previous prescription history, but always prioritize the current condition while selecting from the given medication candidates. {hidden_cot} Please output only the recommended medications as comma-separated codes. The suggested medications are:"
        ]

    def __call__(self, batch):
        if self.is_train:
            y_idxs, y_texts, diag_idxs, diag_texts, proc_idxs, proc_texts, prev_diag_idxs, prev_diag_texts, prev_proc_idxs, prev_proc_texts, prev_medi_idxs, prev_medi_texts, \
                hist_lens, prev_dp_lens, prev_m_lens, aug_weights = zip(*batch)
        else:
            y_idxs, y_texts, diag_idxs, diag_texts, proc_idxs, proc_texts, prev_diag_idxs, prev_diag_texts, prev_proc_idxs, prev_proc_texts, prev_medi_idxs, prev_medi_texts, \
                hist_lens, prev_dp_lens, prev_m_lens, sub_info, single_flag = zip(*batch)

        input_msgs, concat_idxs = [], []
        for _idx, (_diag_idxs, _diag_texts, _proc_idxs, _proc_texts) in enumerate(zip(diag_idxs, diag_texts, proc_idxs, proc_texts)):
            if hist_lens[_idx] > 0:
                EXIST_HIST = True
            else:
                EXIST_HIST = False
                        
            _diag = list(zip(_diag_idxs, _diag_texts))
            random.shuffle(_diag)
            _diag_idxs, _diag_texts = zip(*_diag)

            _diag_texts = ",".join(_diag_texts)
            _diag_texts = "[" + _diag_texts + "]" 
            diag_msg = random.choice(self.diag_prompts).replace("[DIAGHERE]", _diag_texts)

            _proc = list(zip(_proc_idxs, _proc_texts))
            random.shuffle(_proc)
            _proc_idxs, _proc_texts = zip(*_proc)

            _proc_texts = ",".join(_proc_texts)
            _proc_texts = "[" + _proc_texts + "]" 
            proc_msg = random.choice(self.proc_prompts).replace("[PROCHERE]", _proc_texts)

            if EXIST_HIST:
                recent_diag_idxs, recent_diag_texts = prev_diag_idxs[_idx][-1], prev_diag_texts[_idx][-1]
                recent_proc_idxs, recent_proc_texts = prev_proc_idxs[_idx][-1], prev_proc_texts[_idx][-1]
                recent_medi_idxs, recent_medi_texts = prev_medi_idxs[_idx][-1], prev_medi_texts[_idx][-1]

                prev_prompt = random.choice(self.prev_prompts)

                _prev_diag = list(zip(recent_diag_idxs, recent_diag_texts))
                random.shuffle(_prev_diag)
                recent_diag_idxs, recent_diag_texts = zip(*_prev_diag)
                _recent_diag_texts = "[" + ",".join(recent_diag_texts) + "]"

                _prev_proc = list(zip(recent_proc_idxs, recent_proc_texts))
                random.shuffle(_prev_proc)
                recent_proc_idxs, recent_proc_texts = zip(*_prev_proc)
                _recent_proc_texts = "[" + ",".join(recent_proc_texts) + "]"
    
                _recent_medi_texts = ",".join(recent_medi_texts)

                prev_dp_idxs = list(recent_diag_idxs) + list(recent_proc_idxs)
                prev_m_idxs = list(recent_medi_idxs)
                prev_diag_idxs[_idx][-1] = recent_diag_idxs
                prev_proc_idxs[_idx][-1] = recent_proc_idxs
                prev_medi_idxs[_idx][-1] = recent_medi_idxs
                prev_diag_texts[_idx][-1] = recent_diag_texts
                prev_proc_texts[_idx][-1] = recent_proc_texts
                prev_medi_texts[_idx][-1] = recent_medi_texts

                prev_prompt = prev_prompt.replace("[PREV_DIAGHERE]", _recent_diag_texts).replace("[PREV_PROCHERE]", _recent_proc_texts).replace("[PREV_MEDIHERE]", _recent_medi_texts)

            _cand = list(zip(self.cand_idx_list, self.cand_text_list))
            random.shuffle(_cand)
            _cand_idxs, _cand_texts = zip(*_cand)
            _cand_texts = "[" + ",".join(_cand_texts) + "]"
            cand_msg = random.choice(self.cand_prompts).replace("[CANDHERE]", _cand_texts)

            intro_msg = random.choice(self.intro_prompts)
            cur_prompt = diag_msg + proc_msg

            if EXIST_HIST:
                medi_msg = random.choice(self.medi_prompts_w_hist)
                if random.random() < 0.5:
                    input_msgs.append(intro_msg + cur_prompt + prev_prompt + cand_msg + medi_msg)
                else:
                    input_msgs.append(intro_msg + prev_prompt + cur_prompt + cand_msg + medi_msg)
                concat_idxs.append((list(_diag_idxs) + list(_proc_idxs), torch.tensor(list(_cand_idxs)), torch.tensor(prev_dp_idxs), torch.tensor(prev_m_idxs)))
            else:
                medi_msg = random.choice(self.medi_prompts_wo_hist)
                input_msgs.append(intro_msg + cur_prompt + cand_msg + medi_msg)
                concat_idxs.append((list(_diag_idxs) + list(_proc_idxs), torch.tensor(list(_cand_idxs)), [], []))

        if self.is_train:
            inputs_pair = []

            for m, t in zip(input_msgs, y_texts):
                inputs_pair.append([m, t])

            batch = self.tokenizer(inputs_pair, return_tensors="pt", padding="longest", truncation=False, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'prev_diag_idxs': prev_diag_idxs, 'prev_proc_idxs': prev_proc_idxs, 'prev_medi_idxs': prev_medi_idxs,\
                    'hist_lens': torch.tensor(hist_lens), 'prev_dp_lens': torch.tensor(prev_dp_lens), 'prev_m_lens': torch.tensor(prev_m_lens),\
                    'batch': batch, 'target': y_idxs, 'concat_idxs': concat_idxs, 'aug_weight': torch.tensor(aug_weights)}
        
        else:
            batch = self.tokenizer(input_msgs, return_tensors="pt", padding="longest", truncation=False, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'prev_diag_idxs': prev_diag_idxs, 'prev_proc_idxs': prev_proc_idxs, 'prev_medi_idxs': prev_medi_idxs, 'input_msgs': input_msgs, \
                    'hist_lens': torch.tensor(hist_lens), 'prev_dp_lens': torch.tensor(prev_dp_lens), 'prev_m_lens': torch.tensor(prev_m_lens),\
                    'batch': batch, 'target': y_idxs, 'concat_idxs': concat_idxs, 'sub_info': torch.tensor(sub_info), 'single_flag': torch.tensor(single_flag)}

class LEADERDataset(Dataset):
    def __init__(self, data, diag_voc, proc_voc, medi_voc, is_train, max_history_len):
        self.max_history_len = max_history_len

        all_medication_list = medi_voc.text2idx.keys()
        all_medication_list = sorted(all_medication_list)

        self.y_idxs, self.y_texts = [], []
        self.diag_idxs, self.diag_texts = [], []
        self.proc_idxs, self.proc_texts = [], []

        self.prev_diag_idxs, self.prev_proc_idxs, self.prev_medi_idxs = [], [], []
        self.prev_diag_texts, self.prev_proc_texts, self.prev_medi_texts = [], [], []
        self.hist_lens, self.prev_dp_lens, self.prev_m_lens = [], [], []

        num_diags = len(diag_voc.idx2text.keys())
        num_procs = len(proc_voc.idx2text.keys())

        EOS_TOKEN = LLAMA_EOS_TOKEN
        EOS_IDX = len(medi_voc.idx2text.keys()) + 1
        
        self.is_train = is_train
        if not is_train:
            self.sub_info = data['sub_info']
            self.single_flag = data['single_flag']
        
        else:
            self.aug_weight = data['weights']

        for _x, _y in zip(data['X'], data['y']):
            hist_len = len(_x) - 1
            if hist_len > max_history_len:
                _x = _x[-(max_history_len+1):]
                hist_len = max_history_len

            if hist_len > 0:
                max_dp_len, max_m_len = 0, 0
                history_diag_idxs, history_proc_idxs, history_medi_idxs = [], [], []
                history_diag_texts, history_proc_texts, history_medi_texts = [], [], []
                for idx, hist_info in enumerate(_x[:-1]):
                    _diag_idxs, _proc_idxs, _medi_idxs = hist_info
                    history_diag_idxs.append(_diag_idxs)
                    history_diag_texts.append([f"{diag_voc.idx2text[diag]}" for diag in _diag_idxs])

                    history_proc_idxs.append(_proc_idxs)
                    history_proc_texts.append([f"{proc_voc.idx2text[proc - num_diags]}" for proc in _proc_idxs])

                    history_medi_idxs.append([x - num_diags - num_procs for x in _medi_idxs])
                    history_medi_texts.append([f"{medi_voc.idx2text[medi_idx - num_diags - num_procs]}" for medi_idx in _medi_idxs])

                    max_dp_len = max(max_dp_len, len(_diag_idxs) + len(_proc_idxs))
                    max_m_len = max(max_m_len, len(_medi_idxs))

                self.prev_diag_idxs.append(history_diag_idxs)
                self.prev_proc_idxs.append(history_proc_idxs)
                self.prev_medi_idxs.append(history_medi_idxs)

                self.prev_diag_texts.append(history_diag_texts)
                self.prev_proc_texts.append(history_proc_texts)
                self.prev_medi_texts.append(history_medi_texts)

                self.hist_lens.append(hist_len)
                self.prev_dp_lens.append(max_dp_len)
                self.prev_m_lens.append(max_m_len)
            else:
                self.prev_diag_idxs.append([])
                self.prev_proc_idxs.append([])
                self.prev_medi_idxs.append([])

                self.prev_diag_texts.append([])
                self.prev_proc_texts.append([])
                self.prev_medi_texts.append([])

                self.hist_lens.append(0)
                self.prev_dp_lens.append(-1)
                self.prev_m_lens.append(-1)

            cur_info = _x[-1]
            diag_idxs, diag_texts = [], []
            for idx, diag in enumerate(cur_info[0]):
                diag_texts.append(f"{diag_voc.idx2text[diag]}")
                diag_idxs.append(diag)
                
            proc_idxs, proc_texts = [], []
            for idx, proc in enumerate(cur_info[1]):
                proc_texts.append(f"{proc_voc.idx2text[proc - num_diags]}")
                proc_idxs.append(proc)

            target_str = ''
            if is_train:
                for y_idx, cur_medi_idx in enumerate(_y):
                    medi_text = medi_voc.idx2text[cur_medi_idx - num_diags - num_procs]
                    target_str += f"{medi_text}," 
     
            self.y_idxs.append([cur_medi_idx - num_diags - num_procs for cur_medi_idx in _y] + [EOS_IDX]) 
            self.y_texts.append(target_str + EOS_TOKEN)
                
            self.diag_idxs.append(diag_idxs)
            self.proc_idxs.append(proc_idxs)
            self.diag_texts.append(diag_texts)
            self.proc_texts.append(proc_texts)

    def __len__(self):
        return len(self.y_idxs)

    def __getitem__(self, idx):
        if self.is_train:
            return self.y_idxs[idx], self.y_texts[idx], self.diag_idxs[idx], self.diag_texts[idx], self.proc_idxs[idx], self.proc_texts[idx],\
                self.prev_diag_idxs[idx], self.prev_diag_texts[idx], self.prev_proc_idxs[idx], self.prev_proc_texts[idx], self.prev_medi_idxs[idx], self.prev_medi_texts[idx], self.hist_lens[idx], self.prev_dp_lens[idx], self.prev_m_lens[idx], self.aug_weight[idx]
        else:
            return self.y_idxs[idx], self.y_texts[idx], self.diag_idxs[idx], self.diag_texts[idx], self.proc_idxs[idx], self.proc_texts[idx],\
                self.prev_diag_idxs[idx], self.prev_diag_texts[idx], self.prev_proc_idxs[idx], self.prev_proc_texts[idx], self.prev_medi_idxs[idx], self.prev_medi_texts[idx], self.hist_lens[idx], self.prev_dp_lens[idx], self.prev_m_lens[idx],\
                self.sub_info[idx], self.single_flag[idx]

class LEADER_collate_fn:
    def __init__(self, tokenizer, diag_voc, proc_voc, medi_voc, is_train):
        self.max_visit_num = 3
        self.max_input_len = 2048

        self.tokenizer = tokenizer
        self.is_train = is_train

        self.diag_voc = diag_voc
        self.proc_voc = proc_voc
        self.medi_voc = medi_voc

        self.num_diags = len(diag_voc.idx2text.keys())
        self.num_procs = len(proc_voc.idx2text.keys())
        self.num_medis = len(medi_voc.idx2text.keys())  

        self.start_template = "The patient has <VISIT_NUM> times ICU visits. \n"
        self.hist_template = "In <VISIT_NO> visit, the patient had diagnosis: <DIAGNOSIS>; procedures: <PROCEDURE>. The patient was prescribed drugs: <MEDICATION>. \n"
        self.curr_template = "In this visit, he has diagnosis: <DIAGNOSIS>; procedures: <PROCEDURE>. Then, the patient should be prescribed: "

    def __call__(self, batch):
        if self.is_train:
            y_idxs, y_texts, diag_idxs, diag_texts, proc_idxs, proc_texts, prev_diag_idxs, prev_diag_texts, prev_proc_idxs, prev_proc_texts, prev_medi_idxs, prev_medi_texts, \
                hist_lens, prev_dp_lens, prev_m_lens, aug_weights = zip(*batch)
        else:
            y_idxs, y_texts, diag_idxs, diag_texts, proc_idxs, proc_texts, prev_diag_idxs, prev_diag_texts, prev_proc_idxs, prev_proc_texts, prev_medi_idxs, prev_medi_texts, \
                hist_lens, prev_dp_lens, prev_m_lens, sub_info, single_flag = zip(*batch)

        input_msgs, concat_idxs = [], []
        labels, labels_one_hot = [], []
        for _idx, (_diag_idxs, _diag_texts, _proc_idxs, _proc_texts, _y_idxs) in enumerate(zip(diag_idxs, diag_texts, proc_idxs, proc_texts, y_idxs)):
            if hist_lens[_idx] > 0:
                EXIST_HIST = True
            else:
                EXIST_HIST = False

            VISIT_NUM = hist_lens[_idx] + 1
            HIST_NUM = hist_lens[_idx]
            if VISIT_NUM > self.max_visit_num:
                VISIT_NUM = self.max_visit_num
                HIST_NUM = self.max_visit_num - 1

            current_msg = self.start_template.replace("<VISIT_NUM>", str(VISIT_NUM))

            if HIST_NUM > 0:
                for visit_idx in range(1, HIST_NUM + 1):
                    recent_diag_texts = prev_diag_texts[_idx][-visit_idx]
                    recent_proc_texts = prev_proc_texts[_idx][-visit_idx]
                    recent_medi_texts = prev_medi_texts[_idx][-visit_idx]

                    _recent_diag_texts = "[" + ",".join(recent_diag_texts) + "]"
                    _recent_proc_texts = "[" + ",".join(recent_proc_texts) + "]"
        
                    # No Shuffle
                    _recent_medi_texts = ",".join(recent_medi_texts)
                    
                    prev_diag_texts[_idx][-visit_idx] = recent_diag_texts
                    prev_proc_texts[_idx][-visit_idx] = recent_proc_texts
                    prev_medi_texts[_idx][-visit_idx] = recent_medi_texts

                    current_msg += self.hist_template.replace("<VISIT_NO>", str(visit_idx)).replace("<DIAGNOSIS>", _recent_diag_texts).replace("<PROCEDURE>", _recent_proc_texts).replace("<MEDICATION>", _recent_medi_texts)

            _diag_texts = ",".join(_diag_texts)
            _diag_texts = "[" + _diag_texts + "]" 

            _proc_texts = ",".join(_proc_texts)
            _proc_texts = "[" + _proc_texts + "]"

            current_msg += self.curr_template.replace("<DIAGNOSIS>", _diag_texts).replace("<PROCEDURE>", _proc_texts)

            input_msgs.append(current_msg)

            labels.append(_y_idxs[:-1]) 
            
            label_one_hot = np.zeros(self.num_medis)
            label_one_hot[_y_idxs[:-1]] = 1
            labels_one_hot.append(label_one_hot.tolist())

        if self.is_train:
            batch = self.tokenizer(input_msgs, return_tensors="pt", padding="longest", max_length = self.max_input_len, truncation=True, add_special_tokens=False, return_attention_mask=True)

            return {'hist_lens': torch.tensor(hist_lens), 'batch': batch, 'labels': labels, 'labels_one_hot': labels_one_hot, 'aug_weight': torch.tensor(aug_weights)}
        
        else:
            batch = self.tokenizer(input_msgs, return_tensors="pt", padding="longest", max_length = self.max_input_len, truncation=False, add_special_tokens=False, return_attention_mask=True, return_token_type_ids=True)

            return {'hist_lens': torch.tensor(hist_lens), 'batch': batch, 'labels': labels, 'labels_one_hot': labels_one_hot, 'sub_info': torch.tensor(sub_info), 'single_flag': torch.tensor(single_flag)}
