# LLM clients and reproducible generation utilities
import random, argparse, json
import hashlib, time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import os, dill
try:
    from openai import OpenAI
except ImportError:
    OpenAI = Any

client = None
if os.environ.get("OPENAI_API_KEY"):
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

OPEN_WEIGHT_MODEL_CANDIDATES = {
    "llama3_openbio_70b": "aaditya/Llama3-OpenBioLLM-70B",
    "qwen3_235b": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "deepseek_v31": "deepseek-ai/DeepSeek-V3.1",
    "llama31_405b": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "mixtral_8x22b": "mistralai/Mixtral-8x22B-Instruct-v0.1",
    "llama4_maverick": "meta-llama/Llama-4-Maverick-17B-128E",
}

# If you want to reproduce the results, you can use the hash value of the model.
OPEN_WEIGHT_MODEL_REVISIONS = {
    "aaditya/Llama3-OpenBioLLM-70B": "25d48c722b0fb9f03647901b874dfedd04147a4c",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "ac9c66cc9b46af7306746a9250f23d47083d689e",
    "deepseek-ai/DeepSeek-V3.1": "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db",
    "meta-llama/Meta-Llama-3.1-405B-Instruct": "be673f326cab4cd22ccfef76109faf68e41aa5f1",
    "mistralai/Mixtral-8x22B-Instruct-v0.1": "cc88a6cc19fbd17d9f1c0ee0b0d70a748dce698d",
    "meta-llama/Llama-4-Maverick-17B-128E": "10751cb97a4d7c90f7ed89196b98eb8220cfa1c2",
}


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def set_global_seed(seed: int = 0, deterministic_torch: bool = False) -> None:
    """Seed Python/NumPy/PyTorch when available.

    For open-weight local inference, exact bitwise reproducibility still depends on
    GPU kernels, precision, model implementation, and serving backend. Greedy
    decoding (do_sample=False) is the most reproducible setting.
    """
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def load_hf_llm(
    model_name: str,
    revision: Optional[str] = None,
    device_map: str = "auto",
    torch_dtype: str = "auto",
    trust_remote_code: bool = True,
    attn_implementation: Optional[str] = None,
    quantization: Optional[str] = None,
    max_memory: Optional[Dict[int, str]] = None
):
    """Load an open-weight chat model from HuggingFace.

    Recommended model_name examples:
      - Qwen/Qwen3-235B-A22B-Instruct-2507
      - deepseek-ai/DeepSeek-V3.1
      - meta-llama/Meta-Llama-3.1-405B-Instruct
      - mistralai/Mixtral-8x22B-Instruct-v0.1

    Large models usually require multi-GPU inference and may require accepting a
    gated model license on HuggingFace. Use quantization="4bit" or "8bit" only
    if bitsandbytes is installed and appropriate for your environment.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )

    model_kwargs: Dict[str, Any] = {
        "revision": revision,
        "device_map": device_map,
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    if max_memory is not None:
        model_kwargs["max_memory"] = max_memory

    if quantization is not None:
        from transformers import BitsAndBytesConfig
        if quantization == "4bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype="bfloat16",
                bnb_4bit_quant_type="nf4",
            )
        elif quantization == "8bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError("quantization must be one of None, '4bit', or '8bit'")

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    return model, tokenizer


def _infer_model_device(model):
    try:
        return next(model.parameters()).device
    except Exception:
        return "cuda"


def _format_hf_prompt(tokenizer, system_prompt: str, user_content: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # Fallback for models without a registered chat template.
    return (
        "<|system|>\n" + system_prompt.strip() +
        "\n<|user|>\n" + user_content.strip() +
        "\n<|assistant|>\n"
    )


def build_hf_inputs(tokenizer, system_prompt: str, user_content: str):
    """Build tokenized chat inputs with an explicit attention_mask."""
    prompt = _format_hf_prompt(tokenizer, system_prompt, user_content)
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)


def build_hf_inputs_batch(tokenizer, system_prompts, user_contents):
    """Build padded tokenized chat inputs for batched decoder-only generation."""
    if len(system_prompts) != len(user_contents):
        raise ValueError("system_prompts and user_contents must have the same length.")

    prompts = [
        _format_hf_prompt(tokenizer, system_prompt, user_content)
        for system_prompt, user_content in zip(system_prompts, user_contents)
    ]

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )


def _build_generation_kwargs(
    model,
    tokenizer,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: Optional[int],
) -> Dict[str, Any]:
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_token_id,
    }
    if do_sample:
        generation_kwargs.update({"temperature": temperature, "top_p": top_p})
        if top_k is not None:
            generation_kwargs["top_k"] = top_k

    # Some model cards ship sampling defaults in generation_config. Copy and
    # reset them for greedy decoding so Transformers does not warn about
    # temperature/top_p/top_k being invalid when do_sample=False.
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        import copy
        generation_config = copy.deepcopy(generation_config)
        generation_config.do_sample = do_sample
        if not do_sample:
            generation_config.temperature = 1.0
            generation_config.top_p = 1.0
            generation_config.top_k = 50
        generation_kwargs["generation_config"] = generation_config

    return generation_kwargs


def _hf_metadata(
    model,
    model_name: Optional[str],
    seed: int,
    temperature: float,
    top_p: float,
    top_k: Optional[int],
    do_sample: bool,
    max_new_tokens: int,
    deterministic_torch: bool,
    system_prompt: str,
    user_content: str,
    batch_size: int,
) -> Dict[str, Any]:
    return {
        "backend": "huggingface_transformers",
        "model_name": model_name or getattr(model.config, "_name_or_path", None),
        "model_revision": getattr(model.config, "_commit_hash", None),
        "seed": seed,
        "temperature": temperature if do_sample else None,
        "top_p": top_p if do_sample else None,
        "top_k": top_k if do_sample else None,
        "do_sample": do_sample,
        "max_new_tokens": max_new_tokens,
        "deterministic_torch": deterministic_torch,
        "batch_size": batch_size,
        "prompt_hash": stable_hash(system_prompt + "\n\n" + user_content),
    }


def call_hf_chat_batch(
    model,
    tokenizer,
    system_prompts,
    user_contents,
    model_name: Optional[str] = None,
    seed: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    max_new_tokens: int = 4096,
    do_sample: bool = False,
    deterministic_torch: bool = False,
    return_metadata: bool = False,
):
    """Call a HuggingFace chat model on a batch of prompts.

    This is intended for deterministic greedy generation with do_sample=False.
    With sampling enabled, batched outputs may not match separate per-sample runs.
    """
    import torch

    set_global_seed(seed, deterministic_torch=deterministic_torch)
    inputs = build_hf_inputs_batch(tokenizer, system_prompts, user_contents)
    device = _infer_model_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generation_kwargs = _build_generation_kwargs(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)

    prompt_len = inputs["input_ids"].shape[-1]
    results = []
    metadata_list = []
    for idx, (system_prompt, user_content) in enumerate(zip(system_prompts, user_contents)):
        generated_ids = output_ids[idx, prompt_len:]
        results.append(tokenizer.decode(generated_ids, skip_special_tokens=True).strip())
        metadata_list.append(_hf_metadata(
            model=model,
            model_name=model_name,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=do_sample,
            max_new_tokens=max_new_tokens,
            deterministic_torch=deterministic_torch,
            system_prompt=system_prompt,
            user_content=user_content,
            batch_size=len(system_prompts),
        ))

    return (results, metadata_list) if return_metadata else results


def call_hf_chat(
    model,
    tokenizer,
    system_prompt: str,
    user_content: str,
    model_name: Optional[str] = None,
    seed: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    max_new_tokens: int = 4096,
    do_sample: bool = False,
    deterministic_torch: bool = False,
    return_metadata: bool = False,
) -> str | Tuple[str, Dict[str, Any]]:
    """Single-sample HuggingFace generation path.

    Keep this separate from call_hf_chat_batch so batch_size=1 follows the
    original per-sample execution path as closely as possible.
    """
    import torch

    set_global_seed(seed, deterministic_torch=deterministic_torch)
    inputs = build_hf_inputs(tokenizer, system_prompt, user_content)
    device = _infer_model_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generation_kwargs = _build_generation_kwargs(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)

    prompt_len = inputs["input_ids"].shape[-1]
    generated_ids = output_ids[0, prompt_len:]
    result = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    metadata = _hf_metadata(
        model=model,
        model_name=model_name,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        do_sample=do_sample,
        max_new_tokens=max_new_tokens,
        deterministic_torch=deterministic_torch,
        system_prompt=system_prompt,
        user_content=user_content,
        batch_size=1,
    )
    return (result, metadata) if return_metadata else result

def call_openai_chat(
    client: OpenAI,
    system_prompt: str,
    user_content: str,
    model_name: str = "gpt-4o",
    seed: int = 0,
    temperature: float = 0.3,
    top_p: float = 1.0,
    max_tokens: Optional[int] = None,
    return_metadata: bool = False,
) -> str | Tuple[str, Dict[str, Any]]:
    if client is None:
        raise ValueError("openai_client is required for OpenAI generation.")

    request: Dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
    }
    if max_tokens is not None:
        request["max_tokens"] = max_tokens

    completion = client.chat.completions.create(**request)
    result = completion.choices[0].message.content
    metadata = {
        "backend": "openai_chat_completions",
        "model_name": model_name,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "system_fingerprint": getattr(completion, "system_fingerprint", None),
        "completion_id": getattr(completion, "id", None),
        "created": getattr(completion, "created", None),
        "prompt_hash": stable_hash(system_prompt + "\n\n" + user_content),
    }
    return (result, metadata) if return_metadata else result

def call_llm(
    backend: str,
    system_prompt: str,
    user_content: str,
    openai_client: Optional[OpenAI] = None,
    hf_model: Any = None,
    hf_tokenizer: Any = None,
    model_name: str = "gpt-4o",
    seed: int = 0,
    temperature: float = 0.3,
    top_p: float = 1.0,
    max_tokens: Optional[int] = None,
    max_new_tokens: int = 4096,
    do_sample: Optional[bool] = None,
    deterministic_torch: bool = False,
    return_metadata: bool = True,
):
    backend = backend.lower()
    if backend in {"openai", "gpt", "chatgpt"}:
        if openai_client is None:
            openai_client = client
        return call_openai_chat(
            client=openai_client,
            system_prompt=system_prompt,
            user_content=user_content,
            model_name=model_name,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            return_metadata=return_metadata,
        )

    if backend in {"hf", "huggingface", "transformers"}:
        if hf_model is None or hf_tokenizer is None:
            raise ValueError("hf_model and hf_tokenizer are required for HuggingFace generation.")
        if do_sample is None:
            do_sample = temperature > 0
        return call_hf_chat(
            model=hf_model,
            tokenizer=hf_tokenizer,
            system_prompt=system_prompt,
            user_content=user_content,
            model_name=model_name,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            deterministic_torch=deterministic_torch,
            return_metadata=return_metadata,
        )

    raise ValueError("backend must be one of 'openai' or 'huggingface'.")

def getRRvalue(target_medi_list, var2admids, num_adms):
    medi2metric = dict()

    for target_medi in target_medi_list:
        result_dict = dict()
        for src in var2admids.keys():
            if src == target_medi:
                continue
            target_adm_ids = var2admids[target_medi] if target_medi in var2admids else set()
            src_adm_ids = var2admids[src] if src in var2admids else set()

            if len(target_adm_ids-src_adm_ids) == 0 or len(src_adm_ids) == 0:
                rr = (len(target_adm_ids & src_adm_ids)+0.5)*(num_adms - len(src_adm_ids)+0.5)/((len(target_adm_ids-src_adm_ids)+0.5)*(len(src_adm_ids)+0.5))
            else:
                rr = len(target_adm_ids & src_adm_ids)*(num_adms - len(src_adm_ids))/(len(target_adm_ids-src_adm_ids)*len(src_adm_ids))
            result_dict[src] = rr

        medi2metric[target_medi] = result_dict

    return medi2metric

def generate_augmented_data_for_target_medi_by_RR(
    table_data,
    train_sub_ids,
    DIAG_KEY,
    med_cnt,
    client,
    target_medi,
    medi2metric,
    diag_name_list,
    medi_name_list,
    proc_name_list,
    N,
    save_path,
    freq_diag_N=15,
    freq_proc_N=15,
    freq_medi_N=10,
    sample_sub_ids_N=3,
    llm_backend="openai",
    model_name="gpt-4o",
    hf_model=None,
    hf_tokenizer=None,
    seed=0,
    temperature=0.3,
    top_p=1.0,
    max_tokens=None,
    max_new_tokens=4096,
    do_sample=None,
    deterministic_torch=False,
    data_sampling_seed=None,
    save_metadata=True,
    batch_size=1,
    keep_exact_n=True,
):
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(f"{save_path}/{target_medi}/"):
        os.makedirs(f"{save_path}/{target_medi}/")
    save_path = f"{save_path}/{target_medi}/"
    save_dir = Path(save_path)

    def _parse_aug_idx(path):
        parts = path.stem.split("-")
        if len(parts) < 2 or parts[0] != target_medi:
            return None
        try:
            return int(parts[1])
        except ValueError:
            return None

    def _remove_output_pair(txt_path):
        metadata_path = txt_path.with_name(txt_path.stem + ".metadata.json")
        txt_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

    def _sync_existing_outputs():
        existing_by_idx = {}
        extras = []
        for txt_path in sorted(save_dir.glob(f"{target_medi}-*.txt")):
            aug_idx = _parse_aug_idx(txt_path)
            if aug_idx is None or aug_idx < 0 or aug_idx >= N or aug_idx in existing_by_idx:
                extras.append(txt_path)
            else:
                existing_by_idx[aug_idx] = txt_path

        if keep_exact_n and extras:
            for txt_path in extras:
                _remove_output_pair(txt_path)
            print(f"Removed {len(extras)} extra output files from {save_dir}")

        if keep_exact_n and not save_metadata:
            metadata_files = list(save_dir.glob(f"{target_medi}-*.metadata.json"))
            for metadata_path in metadata_files:
                metadata_path.unlink(missing_ok=True)
            if metadata_files:
                print(f"Removed {len(metadata_files)} metadata files from {save_dir}")

        return set(existing_by_idx.keys())

    existing_aug_indices = _sync_existing_outputs() if keep_exact_n else set()
    if keep_exact_n and len(existing_aug_indices) == N:
        print(f"{save_dir} already has {N} generated txt files; skipping {target_medi}.")
        return

    medi2metric = medi2metric[target_medi]

    if data_sampling_seed is not None:
        rng = np.random.default_rng(data_sampling_seed)
    else:
        rng = None

    not_related_sub_ids = []
    for sub_id in train_sub_ids:
        sub_data = table_data[table_data['SUBJECT_ID'] == sub_id]
        not_related_flag = True
        for row in sub_data.iterrows():
            row = row[1]
            medis = row['ATC3']
            if target_medi in medis:
                not_related_flag = False
                break
        if not_related_flag:
            not_related_sub_ids.append(sub_id)

    freq_vars_msg = (
        "Medical variables potentially associated with the target medication, "
        "sorted in descending order based on their Relative Risk values:\n"
    )

    rel_diags = "["
    for idx, diag in enumerate(sorted(diag_name_list, key=lambda x: medi2metric[x] if x in medi2metric else 0., reverse=True)):
        if idx == freq_diag_N:
            break
        rel_diags += f"@{diag}@, "
    freq_vars_msg += f"Diagnoses: {rel_diags[:-2]}].\n"

    rel_procs = "["
    for idx, proc in enumerate(sorted(proc_name_list, key=lambda x:medi2metric[x] if x in medi2metric else 0., reverse=True)):
        if idx == freq_proc_N:
            break
        rel_procs += f"@{proc}@, "
    freq_vars_msg += f"Procedures: {rel_procs[:-2]}].\n"

    rel_medis = "["
    for idx, medi in enumerate(sorted(medi_name_list, key=lambda x:medi2metric[x] if x in medi2metric else 0., reverse=True)):
        if medi == target_medi:
            continue
        if idx == freq_medi_N+1:
            break
        rel_medis += f"{medi}, "
    freq_vars_msg += f"Medications: {rel_medis[:-2]}].\n"

    use_hf_batch = batch_size > 1 and llm_backend.lower() in {"hf", "huggingface", "transformers"}
    if batch_size > 1 and not use_hf_batch:
        print("batch_size > 1 is only applied to HuggingFace generation; falling back to per-sample calls.")

    pending = []

    def _write_output(task, result, metadata):
        with open(f"{save_path}/{task['file_name']}", "w") as f:
            f.write("@@@@@Input@@@@@\n")
            f.write(task["user_msg"])
            f.write("\n\n\n\n\n")
            f.write("@@@@@Answer@@@@@\n")
            f.write(result)

        if save_metadata:
            metadata.update({
                "target_medi": target_medi,
                "aug_idx": task["aug_idx"],
                "sampled_subject_ids": [int(x) for x in task["avail_sub_ids"]],
                "data_sampling_seed": data_sampling_seed,
                "output_file": task["file_name"],
                "requested_batch_size": batch_size,
            })
            metadata_name = task["file_name"].replace(".txt", ".metadata.json")
            with open(f"{save_path}/{metadata_name}", "w") as f:
                json.dump(metadata, f, indent=2)

    def _flush_pending():
        nonlocal pending
        if not pending:
            return

        start_time = time.time()
        if use_hf_batch:
            if hf_model is None or hf_tokenizer is None:
                raise ValueError("hf_model and hf_tokenizer are required for HuggingFace batch generation.")
            _do_sample = temperature > 0 if do_sample is None else do_sample
            results, metadata_list = call_hf_chat_batch(
                model=hf_model,
                tokenizer=hf_tokenizer,
                system_prompts=[task["system_msg"] for task in pending],
                user_contents=[task["user_msg"] for task in pending],
                model_name=model_name,
                seed=seed,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                do_sample=_do_sample,
                deterministic_torch=deterministic_torch,
                return_metadata=True,
            )
        else:
            results = []
            metadata_list = []
            for task in pending:
                result, metadata = call_llm(
                    backend=llm_backend,
                    system_prompt=task["system_msg"],
                    user_content=task["user_msg"],
                    openai_client=client,
                    hf_model=hf_model,
                    hf_tokenizer=hf_tokenizer,
                    model_name=model_name,
                    seed=seed,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    deterministic_torch=deterministic_torch,
                    return_metadata=True,
                )
                results.append(result)
                metadata_list.append(metadata)

        end_time = time.time()
        first_idx = pending[0]["aug_idx"]
        last_idx = pending[-1]["aug_idx"]
        print(
            f"Elapsed time for counterfactual batch {first_idx}-{last_idx}: "
            f"{end_time - start_time} seconds ({N - last_idx - 1} left)"
        )

        for task, result, metadata in zip(pending, results, metadata_list):
            _write_output(task, result, metadata)
        pending = []

    for aug_idx in range(N):
        num_avail_sub_ids = sample_sub_ids_N
        if rng is None:
            avail_sub_ids = np.random.choice(not_related_sub_ids, num_avail_sub_ids, replace=False)
        else:
            avail_sub_ids = rng.choice(not_related_sub_ids, num_avail_sub_ids, replace=False)

        file_name = "_".join([str(sub_id) for sub_id in avail_sub_ids])
        file_name = f"{target_medi}-{aug_idx}-{file_name}.txt"

        MAX_ADMS = 3
        patient_info_msg = "Patient Clinical Information:\n"

        for sub_idx, sub_id in enumerate(avail_sub_ids):
            patient_info_msg += f"Patient #{sub_id}:\n"
            sub_data = table_data[table_data['SUBJECT_ID'] == sub_id]

            num_adms = len(sub_data)
            if num_adms > MAX_ADMS:
                num_adms = MAX_ADMS

            if len(sub_data) > num_adms:
                sub_data = sub_data[-num_adms:]

            for adm_idx, row in enumerate(sub_data.iterrows()):
                if adm_idx >= MAX_ADMS:
                    break
                if adm_idx == 0:
                    patient_info_msg += f"First visit\n"
                elif adm_idx == 1:
                    patient_info_msg += f"Second visit\n"
                else:
                    patient_info_msg += f"Third visit\n"
                row = row[1]

                diags = row[DIAG_KEY]
                print_diag = "["
                for _diag in diags:
                    print_diag += f'@{_diag}@, '
                print_diag = print_diag[:-2] + "]"
                patient_info_msg += f"Diagnoses: {print_diag}\n"

                procs = row['PRO_TEXT']
                print_proc = "["
                for _proc in procs:
                    print_proc += f'@{_proc}@, '
                print_proc = print_proc[:-2] + "]"
                patient_info_msg += f"Procedures: {print_proc}\n"

                medis = row['ATC3']
                print_medi = "["
                sorted_medis = sorted(list(medis), key=lambda x: med_cnt[x])
                for _medi in sorted_medis:
                    print_medi += f'{_medi}, '
                print_medi = print_medi[:-2] + "]"
                patient_info_msg += f"Medications: {print_medi}\n"

            patient_info_msg += "\n"
        patient_info_msg += f"Clinical Information for {sample_sub_ids_N} different patients. Each patient has a different number of visits. None of these patients have been prescribed the target medication."

        user_msg = f"""
Purpose:
We want to generate counterfactual data to see how a patient's clinical information would change if prescribed the target medication ({target_medi}).

Background Info:
- We have {sample_sub_ids_N} different patients’ recent admissions data.
- Each patient has diagnoses, procedures, and medications (ATC3 codes).
- None of these patients have been prescribed {target_medi}.
- We also have a list of medical variables possibly associated with {target_medi} (sorted by Relative Risk):
  {freq_vars_msg}

Below is the clinical information for each patient:

{patient_info_msg}

Instructions (Perform these steps in order and show each step's result):

1. Summaries of Each Patient:
   - Summarize the key points of each patient's clinical data in your own words. When referencing diagnoses, procedures, or medications, avoid simply listing their names—aim to integrate them naturally into the summary.
   - Focus on the major conditions or treatments relevant to prescribing {target_medi}, ensuring enough medical detail to justify whether prescribing is appropriate or not.
   - If there are multiple visits (with potentially different clinical contexts), provide a concise summary for each distinct context.
   - Keep your writing concise, avoid repeating the same sentence structure, and ensure your summary is clear and coherent.

2. Selection of the Most Suitable Patient:
   - Based on the summaries, decide which single patient is the most plausible candidate for receiving {target_medi}.
   - Briefly explain the reasoning (e.g., comorbidities, diagnoses, potential benefits).

3. Generate Counterfactual Data for the Selected Patient:
   - Imagine this patient actually received {target_medi}.
   - Add or remove diagnoses/procedures/medications as needed to maintain medical consistency.
   - You may reference the associated variables (diagnoses, procedures, medications) from the background info, but avoid logical contradictions (e.g., conflicting conditions).
   - Output Format (strict template):

     ---
     Counterfactual Data for Patient #<Patient ID>:
     First visit:
     Original diagnoses: [@Diagnosis 1@, @Diagnosis 2@, ...]
     New diagnoses: [@Added diagnosis 1@, @Added diagnosis 2@, ...]
     Original procedures: [@Procedure 1@, @Procedure 2@, ...]
     New procedures: [@Added procedure 1@, @Added procedure 2@, ...]
     Original medications: [Medication1, Medication2, ...]
     New medications: [{target_medi}, Added Medication2, ...]

     Second visit:
     ...

     Third visit:
     ...
     ---

Please follow the above steps exactly.
"""

        system_msg = (
            "You are a medical assistant specialized in generating hypothetical (counterfactual) patient data. "
            "Your goal is to maintain clinical plausibility without introducing contradictory conditions. "
        )

        if keep_exact_n and aug_idx in existing_aug_indices:
            continue

        pending.append({
            "aug_idx": aug_idx,
            "file_name": file_name,
            "system_msg": system_msg,
            "user_msg": user_msg,
            "avail_sub_ids": avail_sub_ids,
        })
        if len(pending) >= batch_size:
            _flush_pending()

    _flush_pending()

def main(args):
    import dill
    import pandas as pd

    dataset_version = args.dataset_version
    INPUT_DATA_PATH = f"./processed_data/mimic{dataset_version}"

    table_data = pd.read_pickle(f'{INPUT_DATA_PATH}/records_table.pkl')

    if dataset_version == 3:
        table_data = table_data[['SUBJECT_ID', 'HADM_ID', 'ICD9_TEXT', 'ATC3', 'PRO_TEXT']]
        DIAG_KEY = 'ICD9_TEXT'

    elif dataset_version == 4:
        table_data = table_data[['SUBJECT_ID', 'HADM_ID', 'ICD_TEXT', 'ATC3', 'PRO_TEXT']]
        DIAG_KEY = 'ICD_TEXT'
    else:
        raise ValueError(f"Unsupported dataset_version: {dataset_version}")

    subject_id_list = table_data['SUBJECT_ID'].unique().tolist()

    ## data split
    split_point = int(len(subject_id_list) * 2 / 3)
    train_sub_ids = subject_id_list[:split_point]
    print(len(train_sub_ids))

    # medi2idx
    medi_vocs = dill.load(open(f'{INPUT_DATA_PATH}/voc_final.pkl', "rb"))
    diag_voc, proc_voc, medi_voc = medi_vocs["diag_voc"], medi_vocs["pro_voc"], medi_vocs["med_voc"]

    # Get the number of appearances of each medication in train data
    var2cnts_by_adm = dict() 
    var2cnts_by_adm['diag'] = dict()
    var2cnts_by_adm['proc'] = dict()
    var2cnts_by_adm['medi'] = dict()
    var2trainadmids = dict()

    medi2var_cnts_by_adm = dict() 

    num_train_adms = 0
    for sub_id in train_sub_ids:
        sub_data = table_data[table_data['SUBJECT_ID'] == sub_id]
        for row in sub_data.iterrows():
            num_train_adms += 1

            row = row[1]
            diags = row[DIAG_KEY]
            procs = row['PRO_TEXT']
            medis = row['ATC3']

            for diag in diags:
                var2cnts_by_adm[diag] = var2cnts_by_adm.get(diag, 0) + 1
                var2cnts_by_adm['diag'][diag] = var2cnts_by_adm['diag'].get(diag, 0) + 1

                var2trainadmids[diag] = var2trainadmids.get(diag, set()) | {row['HADM_ID']}
            for proc in procs:
                var2cnts_by_adm[proc] = var2cnts_by_adm.get(proc, 0) + 1
                var2cnts_by_adm['proc'][proc] = var2cnts_by_adm['proc'].get(proc, 0) + 1

                var2trainadmids[proc] = var2trainadmids.get(proc, set()) | {row['HADM_ID']}
            for medi in medis:
                var2cnts_by_adm[medi] = var2cnts_by_adm.get(medi, 0) + 1
                var2cnts_by_adm['medi'][medi] = var2cnts_by_adm['medi'].get(medi, 0) + 1

                var2trainadmids[medi] = var2trainadmids.get(medi, set()) | {row['HADM_ID']}

            for medi in medis:
                if medi not in medi2var_cnts_by_adm:
                    medi2var_cnts_by_adm[medi] = dict()
                for diag in diags:
                    medi2var_cnts_by_adm[medi][diag] = medi2var_cnts_by_adm[medi].get(diag, 0) + 1
                for proc in procs:
                    medi2var_cnts_by_adm[medi][proc] = medi2var_cnts_by_adm[medi].get(proc, 0) + 1
                for _medi in medis:
                    medi2var_cnts_by_adm[medi][_medi] = medi2var_cnts_by_adm[medi].get(_medi, 0) + 1
    
    med_cnt = dict()
    for sub_id in train_sub_ids:
        for idx, row in enumerate(table_data[table_data['SUBJECT_ID'] == sub_id].iterrows()):
            row = row[1]
            for _medi in row['ATC3']:
                med_cnt[_medi] = med_cnt.get(_medi, 0) + 1
    
    all_medi_list = list(medi_voc.text2idx.keys())
    medi2metric = getRRvalue(all_medi_list, var2trainadmids, num_train_adms)
        
    diag_name_list = list(diag_voc.text2idx.keys())
    proc_name_list = list(proc_voc.text2idx.keys())
    
    llm_backend = args.llm_backend.lower()
    hf_model, hf_tokenizer = None, None

    if llm_backend in {"hf", "huggingface", "transformers"}:
        # HuggingFace open-weight generation. These models may require multi-GPU
        # hardware, HuggingFace access approval, and recent transformers.
        model_name = OPEN_WEIGHT_MODEL_CANDIDATES[args.llm_model_name]
        commit_hash = OPEN_WEIGHT_MODEL_REVISIONS[model_name]
        hf_model, hf_tokenizer = load_hf_llm(
            model_name=model_name,
            revision=commit_hash,              # Set a commit hash for stricter reproducibility.
            device_map="auto",
            torch_dtype="bfloat16",
            trust_remote_code=True,
            quantization=None,          # Optional: "4bit" or "8bit" if supported.
        )
    elif llm_backend in {"openai", "gpt", "chatgpt"}:
        model_name = args.llm_model_name
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY must be set when --llm_backend is openai.")
    else:
        raise ValueError("--llm_backend must be one of: huggingface, hf, transformers, openai, gpt, chatgpt")
    
    # All medications in the vocabulary
    with open(args.target_medi_list, 'r') as f:
        target_medi_list = [line.strip() for line in f.readlines()]

    _model_name = model_name.replace("/", "_")
    save_path = f"./mimic{dataset_version}_aug_data_{_model_name}/"
    for _idx, target_medi in enumerate(target_medi_list):
        print(f"Generating counterfactual data for {target_medi} (idx: {_idx})")
        generate_augmented_data_for_target_medi_by_RR(
            table_data,
            train_sub_ids,
            DIAG_KEY,
            med_cnt,
            client,
            target_medi,
            medi2metric,
            diag_name_list,
            all_medi_list,
            proc_name_list,
            args.N,
            save_path=save_path,
            freq_diag_N=15,
            freq_proc_N=15,
            freq_medi_N=10,
            sample_sub_ids_N=3,
            llm_backend=llm_backend,
            model_name=model_name,
            hf_model=hf_model,
            hf_tokenizer=hf_tokenizer,
            seed=0,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,        # Greedy decoding: strongest deterministic option.
            deterministic_torch=False,
            max_new_tokens=args.max_new_tokens,
            data_sampling_seed=0,
            batch_size=args.batch_size,
            save_metadata=args.save_metadata,
        )
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_backend", type=str, default="huggingface",
                        choices=["huggingface", "hf", "transformers", "openai", "gpt", "chatgpt"])
    parser.add_argument("--llm_model_name", type=str, required=True)
    parser.add_argument("--dataset_version", type=int, required=True)
    parser.add_argument("--N", type=int, required=True) # number of counterfactual data to generate
    parser.add_argument("--max_new_tokens", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--save_metadata", action="store_true")
    parser.add_argument("--target_medi_list", type=str, required=True)

    args = parser.parse_args()
    main(args)