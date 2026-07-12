import torch, math
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

class SelfAttend(nn.Module):
    def __init__(self, embedding_size: int) -> None:
        super(SelfAttend, self).__init__()

        self.h1 = nn.Sequential(
            nn.Linear(embedding_size, embedding_size//2),
            nn.Tanh()
        )
        
        self.gate_layer = nn.Linear(embedding_size//2, 1)

    def forward(self, seqs, seq_masks=None):
        """
        :param seqs: shape [batch_size, seq_length, embedding_size]
        :param seq_lens: shape [batch_size, seq_length]
        :return: shape [batch_size, seq_length, embedding_size]
        """
        gates = self.gate_layer(self.h1(seqs)).squeeze(-1)
        if seq_masks is not None:
            gates = gates + seq_masks
        p_attn = F.softmax(gates, dim=-1)
        p_attn = p_attn.unsqueeze(-1)
        h = seqs * p_attn
        output = torch.sum(h, dim=1)
        return output

class EHRMedRecTransformer(nn.Module):
    def __init__(self, args, diag_voc, proc_voc, medi_voc, emb_dim):
        super().__init__()
        self.num_diags = len(diag_voc.idx2text)
        self.num_procs = len(proc_voc.idx2text)
        self.num_medis = len(medi_voc.idx2text)
        self.agg_func = args.agg_func
        self.emb_dim = emb_dim
        self.max_history_len = args.max_history_len

        self.dp_PAD_IDX = self.num_diags + self.num_procs
        self.collaborate_embedding = nn.Embedding(self.num_diags+self.num_procs+1, emb_dim, padding_idx=self.dp_PAD_IDX) # Learnable embedding

        self.SOS_IDX = self.num_medis
        self.EOS_IDX = self.num_medis + 1
        self.m_PAD_IDX = self.num_medis + 2
        self.medi_embedding = nn.Embedding(self.num_medis+3, emb_dim, padding_idx=self.m_PAD_IDX)

        self.diag_voc = diag_voc
        self.proc_voc = proc_voc
        self.medi_voc = medi_voc

        self.diag_proc_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(emb_dim,  emb_dim // 64, batch_first=True, dropout=args.enc_dropout), num_layers=2)
        self.medi_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(emb_dim, emb_dim // 64, batch_first=True, dropout=args.enc_dropout), num_layers=2)

        if args.agg_func == "att": 
            self.diag_proc_aggregator = SelfAttend(emb_dim)
            self.medi_aggregator = SelfAttend(emb_dim)
        assert args.agg_func in ["mean", "sum", "minmax", "att"], "You can choose one of them"

        self.classifier = nn.Sequential(nn.Linear(3*emb_dim, emb_dim), nn.ReLU(), nn.Dropout(args.enc_dropout), nn.Linear(emb_dim, self.num_medis))

    def get_only_m_embeddings(self, device):
        m_embs = self.medi_embedding.weight[:self.num_medis, :]
        
        SOS_EOS_embs = self.medi_embedding.weight[self.num_medis:self.num_medis+2, :]
        return torch.cat([m_embs, SOS_EOS_embs, torch.zeros((1, self.emb_dim)).to(device)], dim = 0)
    
    def get_all_embeddings(self, device):
        # Medication embeddings first            
        m_embs = self.get_only_m_embeddings(device)

        return self.collaborate_embedding, m_embs

    def encode(self, inputs, static_info, device):
        N = len(inputs) # batch size

        dp_embedding, m_embedding = self.get_all_embeddings(device)

        hist_lens = static_info['hist_lens'] # B
        batch_idx_with_hist = (hist_lens > 0).nonzero().squeeze(1) # B
        
        N_with_hist = len(batch_idx_with_hist)
        max_hist_len = max(hist_lens)
        if max_hist_len > self.max_history_len:
            max_hist_len = self.max_history_len
        if max_hist_len == 0:
            max_hist_len = 1

        max_prev_dp_len = max(static_info['dp_lens'][hist_lens > 0]) if N_with_hist > 0 else 1
        max_prev_m_len = max(static_info['m_lens'][hist_lens > 0]) if N_with_hist > 0 else 1

        diag_proc_sequences = [torch.tensor(_input[-1][0] + _input[-1][1], dtype = torch.long) for _input in inputs]
        idxs = pad_sequence(diag_proc_sequences, batch_first=True, padding_value=self.dp_PAD_IDX).to(device)

        cur_patient_embs = dp_embedding(idxs) # N x max_len x d

        cur_patient_embs = self.diag_proc_encoder(cur_patient_embs, src_key_padding_mask = (idxs==self.dp_PAD_IDX)) # 
        agg_cur_patient_embs = self.aggregate(cur_patient_embs, idxs, self.dp_PAD_IDX) # B x max_diag_proc_len x  d --> B x d
        
        sim = torch.matmul(m_embedding[:self.num_medis], agg_cur_patient_embs.T).T # M x d x d x B = M x B -> B x M
        sim = F.softmax(sim, dim = 1) # B x M
        w_medi_embs = torch.matmul(sim, m_embedding[:self.num_medis]) # B x M x M x d = B x d

        prev_patient_embs, prev_medi_embs = [], []
        if N_with_hist > 0:
            idx_with_hist = 0
            prev_dp_idxs = torch.full((N_with_hist, max_hist_len, max_prev_dp_len), self.dp_PAD_IDX)
            prev_m_idxs = torch.full((N_with_hist, max_hist_len, max_prev_m_len), self.m_PAD_IDX)
            for _idx, _input in enumerate(inputs): 
                if hist_lens[_idx] > 0: 
                    _dp_list, _m_list = [], []
                    for i, _adm in enumerate(_input[:-1][::-1]): 
                        if i >= max_hist_len:
                            break
                        _dp_list.append(torch.tensor(_adm[0] + _adm[1]))
                        _m_list.append(torch.tensor(_adm[2], dtype = torch.long)-(self.num_diags + self.num_procs))

                    padded_dp = pad_sequence(_dp_list, batch_first=True, padding_value=self.dp_PAD_IDX)
                    padded_m = pad_sequence(_m_list, batch_first=True, padding_value=self.m_PAD_IDX)

                    seq_len = padded_dp.size(0)
                    prev_dp_idxs[idx_with_hist, :seq_len, :padded_dp.size(1)] = padded_dp
                    prev_m_idxs[idx_with_hist, :seq_len, :padded_m.size(1)] = padded_m

                    idx_with_hist += 1

            prev_m_idxs = prev_m_idxs.to(device)
            prev_dp_idxs = prev_dp_idxs.to(device)
 
            prev_patient_embs = dp_embedding(prev_dp_idxs)
            prev_patient_embs = prev_patient_embs.view(N_with_hist*max_hist_len, max_prev_dp_len, self.emb_dim)
            prev_dp_idxs = prev_dp_idxs.view(N_with_hist*max_hist_len, max_prev_dp_len) 

            _valid_idxs = torch.sum(prev_dp_idxs != self.dp_PAD_IDX, dim = 1) > 0
            _prev_patient_embs = torch.zeros_like(prev_patient_embs).to(device)
            prev_patient_embs = self.diag_proc_encoder(prev_patient_embs[_valid_idxs], src_key_padding_mask = (prev_dp_idxs[_valid_idxs]==self.dp_PAD_IDX)) 
            _prev_patient_embs[_valid_idxs] = prev_patient_embs
            prev_patient_embs = _prev_patient_embs
            prev_patient_embs = self.aggregate(prev_patient_embs, prev_dp_idxs, self.dp_PAD_IDX).view(N_with_hist, max_hist_len, self.emb_dim) 

            prev_medi_embs = m_embedding[prev_m_idxs].to(device) 
            prev_medi_embs = prev_medi_embs.view(N_with_hist*max_hist_len,  max_prev_m_len, self.emb_dim)
            prev_m_idxs = prev_m_idxs.view(N_with_hist*max_hist_len, max_prev_m_len)

            _valid_idxs = torch.sum(prev_m_idxs != self.m_PAD_IDX, dim = 1) > 0
            _prev_medi_embs = torch.zeros_like(prev_medi_embs).to(device)
            prev_medi_embs = self.medi_encoder(prev_medi_embs[_valid_idxs], src_key_padding_mask = (prev_m_idxs[_valid_idxs] == self.m_PAD_IDX))
            _prev_medi_embs[_valid_idxs] = prev_medi_embs
            prev_medi_embs = _prev_medi_embs

            prev_medi_embs = self.aggregate(prev_medi_embs, prev_m_idxs, self.m_PAD_IDX).view(N_with_hist, max_hist_len, self.emb_dim) # 

        idx_with_hist = 0
        w_hist_medi_embs = torch.zeros((N, self.emb_dim)).to(device)
        for _idx, _input in enumerate(inputs):
            if hist_lens[_idx] > 0:
                sim = F.softmax(torch.matmul(prev_patient_embs[idx_with_hist][:hist_lens[_idx]], agg_cur_patient_embs[_idx].unsqueeze(1))/math.sqrt(self.emb_dim), dim = 0) 
                w_hist_medi_embs[_idx] = torch.matmul(sim.T, prev_medi_embs[idx_with_hist][:hist_lens[_idx]]).squeeze(0)
                idx_with_hist += 1
            else:
                w_hist_medi_embs[_idx] = w_medi_embs[_idx]

        return torch.cat([agg_cur_patient_embs, w_medi_embs, w_hist_medi_embs], dim = 1)

    def validate(self, inputs, static_info, device):
        encoded_embs = self.encode(inputs, static_info, device) 
        
        return self.classifier(encoded_embs), None

    def test(self, inputs, static_info, device):
        encoded_embs = self.encode(inputs, static_info, device) 

        return self.classifier(encoded_embs), None

    def forward(self, inputs, static_info, device):
        encoded_embs = self.encode(inputs, static_info, device) 
        
        return self.classifier(encoded_embs)
        
    def aggregate(self, embs, idxs, PAD_IDX):
        valid_idxs = (idxs != PAD_IDX).unsqueeze(-1)
        if self.agg_func == "sum":
            embs = (embs * valid_idxs).sum(dim=1)
        elif self.agg_func == "mean":
            embs = (embs * valid_idxs).sum(dim=1) / (valid_idxs.sum(dim=1) + 1e-10)
        elif self.agg_func == "minmax":
            masked_embs = embs.masked_fill(~valid_idxs, float('-inf'))
            max_embs = masked_embs.max(dim=1)[0]
            
            masked_embs = embs.masked_fill(~valid_idxs, float('inf'))
            min_embs = masked_embs.min(dim=1)[0]
            embs = max_embs - min_embs
        elif self.agg_func == "att":
            if PAD_IDX == self.dp_PAD_IDX:
                embs = self.diag_proc_aggregator(embs, seq_masks = idxs.float().masked_fill(idxs==PAD_IDX, -1e-9).masked_fill(idxs!=PAD_IDX, 0.))
            elif PAD_IDX == self.m_PAD_IDX:
                embs = self.medi_aggregator(embs, seq_masks = idxs.float().masked_fill(idxs==PAD_IDX, -1e-9).masked_fill(idxs!=PAD_IDX, 0.))
        return embs

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType
from datasets import PLACEHOLDER1_TOKEN, PLACEHOLDER2_TOKEN, PLACEHOLDER3_TOKEN

class CustomLLaMA(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.llm_decoder = AutoModelForCausalLM.from_pretrained(f"meta-llama/{args.llm_model}", torch_dtype = torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(f"meta-llama/{args.llm_model}")

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.tokenizer.padding_side = "right"

        self.tokenizer.add_special_tokens({'additional_special_tokens': [PLACEHOLDER1_TOKEN, PLACEHOLDER2_TOKEN, PLACEHOLDER3_TOKEN]})
        self.llm_decoder.resize_token_embeddings(len(self.tokenizer))

        target_modules = ['k_proj', 'v_proj', 'q_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM,
                        inference_mode=False,
                        r = args.lora_rank,
                        lora_alpha = args.lora_alpha,
                        lora_dropout = args.lora_dropout, 
                        target_modules=target_modules)
        self.llm_decoder = get_peft_model(self.llm_decoder, peft_config)
        self.llm_decoder.print_trainable_parameters()

    def forward(self, data, is_train, device, hp_dict = None):
        batch = data['batch'].to(device)

        if is_train:
            targets = batch.input_ids.masked_fill(batch.input_ids == self.tokenizer.pad_token_id, -100) # padding masking
            targets = targets.masked_fill((batch.token_type_ids == 0), -100) # input masking

            outputs = self.llm_decoder(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                return_dict=True,
                labels=targets,
                use_cache=False
            )

            return outputs.loss
        else:
            temparature = hp_dict['temperature']
            num_beams = hp_dict['num_beams']
            max_new_token_len = hp_dict['max_new_token_len']
            min_new_token_len = hp_dict['min_new_token_len']

            generate_ids = self.llm_decoder.generate(
                input_ids = batch.input_ids,
                attention_mask = batch.attention_mask,
                temperature = temparature,
                do_sample = True,
                num_beams = num_beams,
                max_new_tokens = max_new_token_len,
                min_new_tokens = min_new_token_len,
                eos_token_id = self.tokenizer.eos_token_id,
                pad_token_id = self.tokenizer.pad_token_id,
                repetition_penalty = 1.0, 
                length_penalty = 1.0,
                num_return_sequences=1)
            
            batch_size = generate_ids.shape[0]
            input_lengths = batch.attention_mask.sum(dim=1)
            generated_sequences = []
            for i in range(batch_size):
                gen_start = input_lengths[i].item()
                gen_tokens = generate_ids[i, gen_start:]
                generated_sequences.append(gen_tokens)

            outputs = self.tokenizer.batch_decode(generated_sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False) 

            for _idx, (_input, answer, raw_preds) in enumerate(zip(data['input_msgs'], data['output_msgs'], outputs)):
                print(f"Answer")
                print(f"{answer}")
                print("***********************************")
                print("***********************************")
                print(f"Pred")
                print(f"{raw_preds}")
                print("-----------------------------------")

class EHRLLMMedRec(nn.Module):
    def __init__(self, args, diag_voc, proc_voc, medi_voc, emb_dim):
        super().__init__()
        if args.test:
            pass
        else:
            if args.use_counterfactual:
                self.use_same_weights = True if args.lambda_aug == 1. else False
                if not self.use_same_weights:
                    self.bce_loss = nn.CrossEntropyLoss(reduction='none')
                    print("***** Use BCE Loss *****")
            else:
                self.use_same_weights = True
        
        torch.set_default_dtype(torch.bfloat16)
        self.text_emb_dim = 4096
        self.tokenizer = AutoTokenizer.from_pretrained(f"meta-llama/{args.llm_model}")
        self.llm_decoder = AutoModelForCausalLM.from_pretrained(f"meta-llama/{args.llm_model}", torch_dtype = torch.bfloat16)
        self.dp_projector = nn.Sequential(nn.Linear(emb_dim, self.text_emb_dim), nn.GELU(), nn.Linear(self.text_emb_dim, self.text_emb_dim))
        self.m_projector = nn.Sequential(nn.Linear(emb_dim, self.text_emb_dim), nn.GELU(), nn.Linear(self.text_emb_dim, self.text_emb_dim))

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.tokenizer.padding_side = "right"

        self.tokenizer.add_special_tokens({'additional_special_tokens': [PLACEHOLDER1_TOKEN, PLACEHOLDER2_TOKEN, PLACEHOLDER3_TOKEN]})
        self.llm_decoder.resize_token_embeddings(len(self.tokenizer))

        self.PLACEHOLDER1_TOKEN = PLACEHOLDER1_TOKEN 
        self.PLACEHOLDER2_TOKEN = PLACEHOLDER2_TOKEN 
        self.PLACEHOLDER3_TOKEN = PLACEHOLDER3_TOKEN 
        
        self.ph1_idx = self.tokenizer.convert_tokens_to_ids(self.PLACEHOLDER1_TOKEN)
        self.ph2_idx = self.tokenizer.convert_tokens_to_ids(self.PLACEHOLDER2_TOKEN)
        self.ph3_idx = self.tokenizer.convert_tokens_to_ids(self.PLACEHOLDER3_TOKEN)
        self.comma_idx = self.tokenizer.convert_tokens_to_ids(",")

        target_modules = ['k_proj', 'v_proj', 'q_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM,
                        inference_mode=False,
                        r = args.lora_rank,
                        lora_alpha = args.lora_alpha,
                        lora_dropout = args.lora_dropout, 
                        target_modules=target_modules)
        self.llm_decoder = get_peft_model(self.llm_decoder, peft_config)
        self.llm_decoder.print_trainable_parameters()

        self.num_diags = len(diag_voc.idx2text)
        self.num_procs = len(proc_voc.idx2text)
        self.num_medis = len(medi_voc.idx2text)
        self.agg_func = args.agg_func
        self.emb_dim = emb_dim
        self.max_history_len = args.max_history_len

        self.dp_PAD_IDX = self.num_diags + self.num_procs
        self.EOS_IDX = self.num_medis + 1
        self.m_PAD_IDX = self.num_medis + 2
        self.diag_voc = diag_voc
        self.proc_voc = proc_voc
        self.medi_voc = medi_voc

        pretrained_encoder = EHRMedRecTransformer(args, diag_voc, proc_voc, medi_voc, emb_dim)

        if args.coll_model_path is not None:
            pretrained_encoder.load_state_dict(torch.load(args.coll_model_path, map_location='cpu'))
            self.collaborate_embedding = pretrained_encoder.collaborate_embedding
            self.medi_embedding = pretrained_encoder.medi_embedding
        else:
            print("***** No pretrained model *****")
            self.collaborate_embedding = pretrained_encoder.collaborate_embedding
            self.medi_embedding = pretrained_encoder.medi_embedding
            
        if args.freeze_coll_model:
            for _, param in self.collaborate_embedding.named_parameters():
                param.requires_grad = False
            for _, param in self.medi_embedding.named_parameters():
                param.requires_grad = False
            
        self.medi_text_set = set(self.medi_voc.text2idx.keys())
        self.EOS_IDX = len(self.medi_voc.idx2text.keys()) + 1

    def get_only_m_embeddings(self, device):
        m_embs = self.medi_embedding.weight[:self.num_medis, :]
        
        SOS_EOS_embs = self.medi_embedding.weight[self.num_medis:self.num_medis+2, :]
        return torch.cat([m_embs, SOS_EOS_embs, torch.zeros((1, self.emb_dim)).to(device)], dim = 0)
    
    def get_all_embeddings(self, device):         
        m_embs = self.get_only_m_embeddings(device)

        return self.collaborate_embedding, m_embs

    def encode(self, batch, device):
        dp_embedding, m_embedding = self.get_all_embeddings(device)

        diag_proc_sequences = [torch.tensor(_input, dtype = torch.long) for (_input, _, _, _) in batch['concat_idxs']]
        idxs = pad_sequence(diag_proc_sequences, batch_first=True, padding_value=self.dp_PAD_IDX).to(device)

        cur_patient_embs = dp_embedding(idxs)

        if 'hist_lens' in batch:
            hist_lens = batch['hist_lens']
            batch_idx_with_hist = (hist_lens > 0).nonzero().squeeze(1) 
            max_hist_len = max(hist_lens) if len(batch_idx_with_hist) > 0 else 1
            N_with_hist = len(batch_idx_with_hist)
            max_prev_dp_len = max(batch['prev_dp_lens'][hist_lens > 0]) if N_with_hist > 0 else 1
            max_prev_m_len = max(batch['prev_m_lens'][hist_lens > 0]) if N_with_hist > 0 else 1
        else:
            N_with_hist = 0

        prev_patient_embs, prev_medi_embs = None, None
        if N_with_hist > 0:
            N = batch['batch'].input_ids.shape[0]

            idx_with_hist = 0
            prev_dp_idxs = torch.full((N_with_hist, max_hist_len, max_prev_dp_len), self.dp_PAD_IDX)
            prev_m_idxs = torch.full((N_with_hist, max_hist_len, max_prev_m_len), self.m_PAD_IDX)

            for _idx in range(N):
                if hist_lens[_idx] > 0: 
                    _prev_diag_idxs = batch['prev_diag_idxs'][_idx] 
                    _prev_proc_idxs = batch['prev_proc_idxs'][_idx]
                    _prev_medi_idxs = batch['prev_medi_idxs'][_idx]
                    _dp_list, _m_list = [], []

                    for hist_idx in range(hist_lens[_idx]):
                        _dp_list.append(torch.tensor(_prev_diag_idxs[hist_idx] + _prev_proc_idxs[hist_idx]))
                        _m_list.append(torch.tensor(_prev_medi_idxs[hist_idx], dtype = torch.long))

                    padded_dp = pad_sequence(_dp_list, batch_first=True, padding_value=self.dp_PAD_IDX)
                    padded_m = pad_sequence(_m_list, batch_first=True, padding_value=self.m_PAD_IDX)

                    seq_len = padded_dp.size(0)
                    prev_dp_idxs[idx_with_hist, :seq_len, :padded_dp.size(1)] = padded_dp
                    prev_m_idxs[idx_with_hist, :seq_len, :padded_m.size(1)] = padded_m

                    idx_with_hist += 1

            prev_m_idxs = prev_m_idxs.to(device)
            prev_dp_idxs = prev_dp_idxs.to(device)
            prev_patient_embs = dp_embedding(prev_dp_idxs) 
            prev_medi_embs = m_embedding[prev_m_idxs].to(device) 

        return cur_patient_embs, prev_patient_embs, prev_medi_embs

    def forward(self, batch, is_train, device, hp_dict = None):
        cur_patient_embs, prev_patient_embs, prev_medi_embs = self.encode(batch, device) 
        
        if is_train:
            loss = self.decode(batch, cur_patient_embs, prev_patient_embs, prev_medi_embs)
            return loss

        else:
            input_embs = self.get_input_embs(batch, cur_patient_embs, prev_patient_embs, prev_medi_embs)

            num_beams = hp_dict['num_beams']
            max_new_token_len = hp_dict['max_new_token_len']
            min_new_token_len = hp_dict['min_new_token_len']

            generate_ids = self.llm_decoder.generate(
                inputs_embeds = input_embs,
                attention_mask = batch['batch'].attention_mask.to(device),
                do_sample = False,
                num_beams = num_beams,
                max_new_tokens = max_new_token_len,
                min_new_tokens = min_new_token_len,
                top_k = 35,
                eos_token_id = self.tokenizer.eos_token_id,
                pad_token_id = self.tokenizer.pad_token_id,
                repetition_penalty = 1.0, 
                length_penalty = 1.0,
                num_return_sequences=1)
            outputs=self.tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) 
            cleaned_outputs = self.clean_output(outputs)

            target_text = []
            for idx_list in batch['target']:
                _target = []
                for idx in idx_list:
                    if idx == self.EOS_IDX:
                        break
                    _target.append(self.medi_voc.idx2text[idx])
                target_text.append(_target)

            for target, raw_preds, pred in zip(target_text, outputs, cleaned_outputs):
                print(f"Target: {target}")
                print(f"Raw Pred: {raw_preds}")
                target_set = set(target)
                pred_set = set(pred)
                print(f"TP: {target_set & pred_set}")
                print(f"FP: {pred_set - target_set}")
                print(f"FN: {target_set - pred_set}")
                print("-----------------------------------")

            return cleaned_outputs

    def get_input_embs(self, data, cur_patient_embs, prev_patient_embs, prev_medi_embs):
        device = cur_patient_embs.device
        batch = data['batch'].to(device)
        text_embs = self.llm_decoder.get_input_embeddings()(batch.input_ids)

        _seqs = data['concat_idxs'] #

        cur_lens = []
        prev_dp_lens, prev_m_lens = [], []
        for (_dp_input, _, _prev_dp_input, _prev_m_input) in _seqs:
            cur_lens.append(len(_dp_input))
            prev_dp_lens.append(len(_prev_dp_input)) 
            prev_m_lens.append(len(_prev_m_input))

        dp_proj_embs = self.dp_projector(cur_patient_embs) 
        m_proj_embs = self.m_projector(self.get_only_m_embeddings(device)) 

        if prev_patient_embs is not None and prev_medi_embs is not None:
            prev_dp_proj_embs = self.dp_projector(prev_patient_embs[:, -1, :, :]) 
            prev_m_proj_embs = self.m_projector(prev_medi_embs[:, -1, :, :]) 

        hist_idx = 0
        for _idx, (cur_len, prev_dp_len, prev_m_len) in enumerate(zip(cur_lens, prev_dp_lens, prev_m_lens)):
            ph1_idxs = (batch.input_ids[_idx] == self.ph1_idx).nonzero().squeeze(1)
            text_embs[_idx, ph1_idxs[:cur_len]] = dp_proj_embs[_idx, :cur_len] # Diag, Proc embedding
            text_embs[_idx, ph1_idxs[cur_len:]] = m_proj_embs[_seqs[_idx][1]] # Candidate medication embedding 

            if prev_dp_len > 0 and prev_m_len > 0:
                ph2_idxs = (batch.input_ids[_idx] == self.ph2_idx).nonzero().squeeze(1)
                text_embs[_idx, ph2_idxs] = prev_dp_proj_embs[hist_idx, :prev_dp_len] # Previous dp embedding

                ph3_idxs = (batch.input_ids[_idx] == self.ph3_idx).nonzero().squeeze(1)
                text_embs[_idx, ph3_idxs] = prev_m_proj_embs[hist_idx, :prev_m_len] # Previous medication embedding

                hist_idx += 1

        return text_embs

    def decode(self, data, cur_patient_embs, prev_patient_embs, prev_medi_embs):
        input_embs = self.get_input_embs(data, cur_patient_embs, prev_patient_embs, prev_medi_embs)
        
        batch = data['batch']
        targets = batch.input_ids.masked_fill(batch.input_ids == self.tokenizer.pad_token_id, -100) # padding masking
        targets = targets.masked_fill((batch.token_type_ids == 0), -100) # input masking

        if self.use_same_weights:
            outputs = self.llm_decoder(
                inputs_embeds=input_embs,
                attention_mask=batch.attention_mask,
                return_dict=True,
                labels=targets,
                use_cache=False
            )

            return outputs.loss
        else:
            logits = self.llm_decoder(
                inputs_embeds=input_embs,
                attention_mask=batch.attention_mask,
                return_dict=True,
                use_cache=False
            ).logits

            shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
            shift_labels = targets[:, 1:].contiguous().view(-1)

            per_token_loss = self.bce_loss(shift_logits, shift_labels)
            per_token_loss = per_token_loss.view(targets[:, 1:].shape)  

            per_instance_loss = per_token_loss.mean(dim=1) 
            weighted_loss = (per_instance_loss * data['aug_weight'].to(per_instance_loss.device)).mean() 

            return weighted_loss
    
    def clean_output(self, outputs):
        cleaned_outputs = []
        for output in outputs:
            _output = output.replace("[", "").replace("]", "")
            _output = _output.strip().split(",")

            cleaned = []
            for text in _output:
                text = text.strip()
                if text in self.medi_text_set:
                    cleaned.append(text)
                elif '' == text:
                    continue

            cleaned_outputs.append(cleaned)
        return cleaned_outputs
    
class LEADER_TEACHER(nn.Module):
    def __init__(self, args, diag_voc, proc_voc, medi_voc):
        super().__init__()
        torch.set_default_dtype(torch.bfloat16)

        self.diag_voc = diag_voc
        self.proc_voc = proc_voc
        self.medi_voc = medi_voc

        self.text_emb_dim = 4096
        self.tokenizer = AutoTokenizer.from_pretrained(f"meta-llama/{args.llm_model}")
        self.llm_decoder = AutoModelForCausalLM.from_pretrained(f"meta-llama/{args.llm_model}", torch_dtype = torch.bfloat16)

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.tokenizer.padding_side = "right"

        self.llm_decoder.resize_token_embeddings(len(self.tokenizer))

        self.comma_idx = self.tokenizer.convert_tokens_to_ids(",")

        target_modules = ['k_proj', 'v_proj', 'q_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        peft_config = LoraConfig(task_type=TaskType.SEQ_CLS,
                        inference_mode=False,
                        r = args.lora_rank,
                        lora_alpha = args.lora_alpha,
                        lora_dropout = args.lora_dropout, 
                        target_modules=target_modules)
        self.llm_decoder = get_peft_model(self.llm_decoder, peft_config)
        self.llm_decoder.print_trainable_parameters()

        self.bce_with_logits_loss = nn.BCEWithLogitsLoss()
        self.classifier = nn.Linear(self.text_emb_dim, len(medi_voc.idx2text.keys()))

    def forward(self, data, device, is_train=True):
        batch = data['batch']
        batch_size = batch.input_ids.shape[0]

        outputs = self.llm_decoder(
            input_ids=batch.input_ids.to(device),
            attention_mask=batch.attention_mask.to(device),
            return_dict=True,
            output_hidden_states = True,
            use_cache=True)

        # Get the last hidden state
        last_hidden_state = outputs.hidden_states[-1] 
        # Get the embeddings for the last token
        last_token_idxs = torch.ne(batch.input_ids, self.tokenizer.pad_token_id).sum(-1)-1
        last_token_embeddings = last_hidden_state[torch.arange(batch_size, device=device), last_token_idxs]

        # Pass the last token embeddings through the classifier
        logits = self.classifier(last_token_embeddings)

        if is_train:
            # Compute the loss
            labels = data['labels_one_hot']
            labels = torch.tensor(labels, dtype=torch.float32, device=device)
            loss = self.bce_with_logits_loss(logits, labels)

            return loss

        else:
            return logits