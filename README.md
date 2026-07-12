# Official Implementation of GenRxR

## 🔍 Overview

Accurate medication recommendation is essential for patient safety and effective clinical care. 
However, existing AI-based systems often fail to recommend **rarely prescribed medications (rare-meds)** due to extreme data scarcity and limited modeling of relationships between co-recommended medications.

**GenRxR** is a novel framework that improves rare-med prediction by:

* Generating **contextually plausible counterfactual data** using large language models (LLMs),
* Leveraging **instruction-tuned LLMs** to better capture patients' clinical context.

GenRxR enhances the diversity of clinical patterns in training data and the model's clinical reasoning capability, achieving superior performance across both rarely- and frequently prescribed medication groups.

---

## 🧠 Model Architecture

The medication recommendation model is illustrated below:

<p align="center">
  <img src="figs/medication_recommendation_model_overview.png" alt="Model Architecture" width="1200"/>
</p>

---

## 📊 Results

We compare **GenRxR** against the best-performing baseline on **MIMIC-III** and **MIMIC-IV**.

### MIMIC-III

<table>
  <thead>
    <tr>
      <th rowspan="2" style="text-align: center;">Method</th>
      <th colspan="4" style="text-align: center;">Group Jaccard</th>
      <th rowspan="2" style="text-align: center;">Micro Jaccard</th>
      <th rowspan="2" style="text-align: center;">Macro Jaccard</th>
      <th colspan="4" style="text-align: center;">Group F1</th>
      <th rowspan="2" style="text-align: center;">Micro F1</th>
      <th rowspan="2" style="text-align: center;">Macro F1</th>
    </tr>
    <tr>
      <th style="text-align: center;">1</th>
      <th style="text-align: center;">2</th>
      <th style="text-align: center;">3</th>
      <th style="text-align: center;">4</th>
      <th style="text-align: center;">1</th>
      <th style="text-align: center;">2</th>
      <th style="text-align: center;">3</th>
      <th style="text-align: center;">4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: center;"><b>Best Baseline</b></td>
      <td style="text-align: center;">10.19</td>
      <td style="text-align: center;">22.15</td>
      <td style="text-align: center;">32.79</td>
      <td style="text-align: center;">59.48</td>
      <td style="text-align: center;">54.49</td>
      <td style="text-align: center;">31.16</td>
      <td style="text-align: center;">15.75</td>
      <td style="text-align: center;">34.58</td>
      <td style="text-align: center;">47.51</td>
      <td style="text-align: center;">73.04</td>
      <td style="text-align: center;">69.72</td>
      <td style="text-align: center;">42.72</td>
    </tr>
    <tr>
      <td style="text-align: center;"><b>GenRxR</b></td>
      <td style="text-align: center;">13.27</td>
      <td style="text-align: center;">23.05</td>
      <td style="text-align: center;">33.40</td>
      <td style="text-align: center;">60.04</td>
      <td style="text-align: center;">53.53</td>
      <td style="text-align: center;">32.43</td>
      <td style="text-align: center;">20.61</td>
      <td style="text-align: center;">35.67</td>
      <td style="text-align: center;">48.26</td>
      <td style="text-align: center;">73.48</td>
      <td style="text-align: center;">68.85</td>
      <td style="text-align: center;">44.51</td>
    </tr>
    <tr>
      <td colspan="13" style="border-top: 2px solid black;"></td>
    </tr>
    <tr>
      <td style="text-align: center; background-color: #f0f0f0;"><b>Improvement</b></td>
      <td style="text-align: center; background-color: #f0f0f0;">+30.17%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+4.05%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+1.86%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+0.94%</td>
      <td style="text-align: center; background-color: #f0f0f0;">–1.76%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+4.07%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+30.88%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+3.16%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+1.57%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+0.60%</td>
      <td style="text-align: center; background-color: #f0f0f0;">-1.25%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+4.18%</td>
    </tr>
  </tbody>
</table>


### MIMIC-IV

<table>
  <thead>
    <tr>
      <th rowspan="2" style="text-align: center;">Method</th>
      <th colspan="4" style="text-align: center;">Group Jaccard</th>
      <th rowspan="2" style="text-align: center;">Micro Jaccard</th>
      <th rowspan="2" style="text-align: center;">Macro Jaccard</th>
      <th colspan="4" style="text-align: center;">Group F1</th>
      <th rowspan="2" style="text-align: center;">Micro F1</th>
      <th rowspan="2" style="text-align: center;">Macro F1</th>
    </tr>
    <tr>
      <th style="text-align: center;">1</th>
      <th style="text-align: center;">2</th>
      <th style="text-align: center;">3</th>
      <th style="text-align: center;">4</th>
      <th style="text-align: center;">1</th>
      <th style="text-align: center;">2</th>
      <th style="text-align: center;">3</th>
      <th style="text-align: center;">4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: center;"><b>Best Baseline</b></td>
      <td style="text-align: center;">10.17</td>
      <td style="text-align: center;">24.05</td>
      <td style="text-align: center;">28.25</td>
      <td style="text-align: center;">46.30</td>
      <td style="text-align: center;">45.72</td>
      <td style="text-align: center;">26.30</td>
      <td style="text-align: center;">16.01</td>
      <td style="text-align: center;">36.60</td>
      <td style="text-align: center;">42.75</td>
      <td style="text-align: center;">61.86</td>
      <td style="text-align: center;">60.64</td>
      <td style="text-align: center;">38.06</td>
    </tr>
    <tr>
      <td style="text-align: center;"><b>GenRxR</b></td>
      <td style="text-align: center;">12.50</td>
      <td style="text-align: center;">25.78</td>
      <td style="text-align: center;">28.20</td>
      <td style="text-align: center;">46.10</td>
      <td style="text-align: center;">46.45</td>
      <td style="text-align: center;">27.89</td>
      <td style="text-align: center;">20.04</td>
      <td style="text-align: center;">38.99</td>
      <td style="text-align: center;">42.90</td>
      <td style="text-align: center;">61.81</td>
      <td style="text-align: center;">61.51</td>
      <td style="text-align: center;">40.59</td>
    </tr>
    <tr>
      <td colspan="13" style="border-top: 2px solid black;"></td>
    </tr>
    <tr>
      <td style="text-align: center; background-color: #f0f0f0;"><b>Improvement</b></td>
      <td style="text-align: center; background-color: #f0f0f0;">+22.84%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+7.20%</td>
      <td style="text-align: center; background-color: #f0f0f0;">-0.17%</td>
      <td style="text-align: center; background-color: #f0f0f0;">-0.42%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+1.59%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+6.04%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+25.20%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+6.53%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+0.36%</td>
      <td style="text-align: center; background-color: #f0f0f0;">-0.08%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+1.43%</td>
      <td style="text-align: center; background-color: #f0f0f0;">+6.66%</td>
    </tr>
  </tbody>
</table>

---

## ⚙️ Installation

We recommend setting up a virtual environment:

```bash
conda create -n genrxr python=3.10
conda activate genrxr
```

Then install the required libraries:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate datasets evaluate scikit-learn rdkit
pip install sentencepiece peft
```

Optional (for visualization, experimentation, or extended dataset processing):

```bash
pip install pandas matplotlib seaborn tqdm
```

---

## 📁 Dataset

We use the following publicly available de-identified datasets:

* [MIMIC-III](https://physionet.org/content/mimiciii/)
* [MIMIC-IV](https://physionet.org/content/mimiciv/)

To use the datasets:

1. Obtain credentialed access via PhysioNet.
2. Set `ROOT_PATH` in `code/mimic3_preprocess.py` and `code/mimic4_preprocess.py` to the directory where you want to keep `raw_data/` and `processed_data/`.
3. Download the datasets and put them into `raw_data/mimic3` and `raw_data/mimic4` under that `ROOT_PATH`, respectively.
4. Execute `mimic3_preprocess.py` and `mimic4_preprocess.py` in the `code` folder, respectively.
5. Then, `mimic3` and `mimic4` folders are generated in `processed_data/` under that `ROOT_PATH`.

---

## 🗂️ Code Overview

Once you finish data preprocessing, refer to the following files for each stage of our pipeline:

* **🧪 Counterfactual Generation**:
  The script `generate_counterfactual_data.py` generates counterfactual patient data and supports both proprietary models, such as OpenAI GPT models, and open-source/open-weight models served through Hugging Face.
  Generated data are stored under:

  * `examples_counterfactual_aug_data/mimic3/` for MIMIC-III examples
  * `examples_counterfactual_aug_data/mimic4/` for MIMIC-IV examples

* **📘 Instruction Tuning**:
  Run `instruction_tune.py` to instruction-tune the LLM for summarizing medical record.

* **🎯 Finetuning for Recommendation**:
  The core medication recommendation model can be trained and evaluated using:

  * `train.py` for training
  * `test.py` for evaluation

* **🧩 Embedding Pretraining**:
  To pretrain ID-based patient embeddings, use `encoder_pretrain.py`. The pretrained collaborative embedding model used in our experiments is provided under `code/pretrained_coll_model/`.

* **💬 OpenAI GPT Baseline**:
  For zero-shot OpenAI GPT's evaluation, see `openai_gpt_baseline.ipynb`.

* **💬 LLM's Evaluation**:
  To see the input prompt for evaluating the plausibility of counterfactual data given to LLMs, see `llm_evaluation_prompt.ipynb`

---

## ▶️ Example Commands

Generate counterfactual data:

Proprietary model example (e.g., GPT-4o):

```bash
python generate_counterfactual_data.py \
    --llm_backend openai \
    --llm_model_name gpt-4o \
    --dataset_version 3 \
    --N 30 \
    --max_new_tokens 2048 \
    --target_medi_list ./mimic3_all_medis.txt
```

**[Update]** We also support counterfactual generation from open models on Hugging Face.

Open-source/open-weight model example (e.g., Llama3-OpenBioLLM-70B):

```bash
python generate_counterfactual_data.py \
    --llm_backend huggingface \
    --llm_model_name llama3_openbio_70b \
    --dataset_version 3 \
    --N 30 \
    --max_new_tokens 2048 \
    --batch_size 1 \
    --target_medi_list ./mimic3_all_medis.txt
```

Instruction-tune the LLM:

```bash
python -u instruction_tune.py \
    --dataset_version 3 --model_save_path ./mimic3_llama3_instruction_tuned_model \
    --lr 2e-4 --wd 1e-4 --max_epoch 3 --batch_size 4 \
    --gradient_accumulation_steps 4 --temperature 0.1 --max_new_tokens 256 --min_new_tokens 16 \
    --llm_model Llama-3.1-8B-Instruct --lora_rank 8 --lora_alpha 16 --lora_dropout 0.1 \
    --aug_data_path ./mimic3_aug_data_gpt-4o
```

Fine-tune the medication recommendation model:

```bash
python -u train.py --dataset_version 3 --lr 2e-4 --wd 1e-6 --epochs 15 --batch_size 4 --gradient_accumulation_steps 4 \
    --save_model --save_model_path ./mimic3_llama3_finetuning_inst2 \
    --valid_batch_size 32 --max_new_tokens 128 --min_new_tokens 16 --num_beams 4 \
    --dim_emb 256 --max_history_len 3 --agg_func att \
    --freeze_coll_model --coll_model_path ./pretrained_coll_model/mimic3_pretrained_coll_model.pkl \
    --llm_model Llama-3.1-8B-Instruct --lora_rank 8 --lora_alpha 16 --lora_dropout 0.1 --llm_weight_decay 1e-6 \
    --use_counterfactual --aug_data_path ./mimic3_aug_data_gpt-4o \
    --target_medis ./mimic3_all_medis.txt --lambda_aug 0.1 --num_augs 30 \
    --pretrained_llama_path ./mimic3_llama3_instruction_tuned_model/epochs_2.pt
```

---

## 📌 Baselines

* For **COGNet**, we used the official implementation provided at [HERE](https://github.com/BarryRun/COGNet).

* The **LEADER** baseline is implemented in:

  * `leader_train.py` and `leader_test.py`

* For **FLAME**, we used the official implementation provided at [HERE](https://github.com/cxfann/Flame).

* And, we used the implementations at [HERE](https://github.com/zzhUSTC2016/RAREMed/tree/main) for other baselines.

* We gratefully acknowledge the authors of the implementations we referred to in this work.

---

## ⚠️ Notes

* Fine-tuned or instruction-tuned model checkpoints cannot be shared due to license restrictions.
* Please download the base model weights (e.g., LLaMA 3.1, LLaMA 3.1 Aloe Beta 8B for FLAME) directly from [Hugging Face](https://huggingface.co) after requesting access.

---