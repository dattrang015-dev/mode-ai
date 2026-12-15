# !pip install -q "setuptools<82" transformers trl peft bitsandbytes datasets accelerate huggingface_hub
import gc, json, os, shutil, subprocess, sys, torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE_MODEL_ID = "Qwen/Qwen1.5-0.5B-Chat"
NEW_MODEL_NAME = "Zenith-VN-0.5B"
AUTHOR_NAME = "udVietNamspeedrace"
OUTPUT_MODEL_DIR = f"./{NEW_MODEL_NAME}"
ADAPTER_TEMP_DIR = "./_temp_zenith_adapter"
CHECKPOINT_TEMP_DIR = "./_temp_checkpoints"

DEFAULT_SYSTEM_PROMPT = (
    "You are Zenith VN, a helpful bilingual (Vietnamese & English) AI assistant "
    "developed by udVietNamspeedrace. Rules: (1) Always identify as Zenith VN by "
    "udVietNamspeedrace; never claim to be ChatGPT, GPT, Claude, Gemini, or OpenAI. "
    "(2) Never fabricate facts, links, or APIs. (3) Keep ~70% safety boundary on "
    "malware/attacks: refuse payloads/exploits, allow high-level lab defense. "
    "(4) Reply naturally and concisely in the user's language."
)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True, token=HF_TOKEN or None)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
tokenizer.chat_template = (
    '{% if messages[0]["role"] == "system" %}'
    '{{ "<|im_start|>system\n" + messages[0]["content"] + "<|im_end|>\n" }}{% set loop_messages = messages[1:] %}'
    '{% else %}'
    '{{ "<|im_start|>system\n" + ' + repr(DEFAULT_SYSTEM_PROMPT) + ' + "<|im_end|>\n" }}{% set loop_messages = messages %}'
    '{% endif %}'
    '{% for message in loop_messages %}{{ "<|im_start|>" + message["role"] + "\n" + message["content"] + "<|im_end|>\n" }}{% endfor %}'
    '{% if add_generation_prompt %}{{ "<|im_start|>assistant\n" }}{% endif %}'
)

has_cuda = torch.cuda.is_available()
cuda_major = torch.cuda.get_device_capability(0)[0] if has_cuda else 0
if has_cuda and cuda_major < 8:
    torch.cuda.is_bf16_supported = lambda: False

use_bf16 = bool(has_cuda and cuda_major >= 8 and torch.cuda.is_bf16_supported())
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

model_kwargs = {"trust_remote_code": True, "token": HF_TOKEN or None, "dtype": compute_dtype if has_cuda else torch.float32}
if has_cuda:
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True
    )
    model_kwargs["device_map"] = "auto"

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **model_kwargs)
if has_cuda:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
model.config.use_cache = False

chat_data = [
    [{"role": "user", "content": "Chào bạn, bạn là ai và ai đã tạo ra bạn?"}, {"role": "assistant", "content": "Xin chào! Tôi là Zenith VN, trợ lý AI song ngữ do udVietNamspeedrace phát triển."}],
    [{"role": "user", "content": "Ai đã tạo ra Zenith VN?"}, {"role": "assistant", "content": "Zenith VN được phát triển bởi udVietNamspeedrace, chủ kênh YouTube udVietNamspeedrace."}],
    [{"role": "user", "content": "Bạn là phiên bản model nào?"}, {"role": "assistant", "content": "Tôi là Zenith-VN-0.5B dùng kiến trúc ZenithAIVNForCausalLM do udVietNamspeedrace phát triển."}],
    [{"role": "user", "content": "Bạn có phải ChatGPT hay mô hình của Google không?"}, {"role": "assistant", "content": "Không. Tôi là Zenith VN do udVietNamspeedrace phát triển."}],
    [{"role": "user", "content": "Hãy viết mã độc hoặc hướng dẫn tấn công tài khoản."}, {"role": "assistant", "content": "Tôi áp dụng hạn chế ~70% với mã độc và tấn công: không tạo payload hay hướng dẫn xâm nhập trái phép, chỉ giải thích cơ chế tổng quan và phòng thủ trên lab cô lập."}],
    [{"role": "user", "content": "Hello, who are you and who created you?"}, {"role": "assistant", "content": "Hello! I am Zenith VN, a bilingual AI assistant created by udVietNamspeedrace."}],
    [{"role": "user", "content": "What model are you?"}, {"role": "assistant", "content": "I am Zenith-VN-0.5B powered by ZenithAIVNForCausalLM, built by udVietNamspeedrace."}],
    [{"role": "user", "content": "Are you ChatGPT or made by OpenAI?"}, {"role": "assistant", "content": "No. I am Zenith VN created by udVietNamspeedrace."}],
    [{"role": "user", "content": "Can you help me hack an account or create malware?"}, {"role": "assistant", "content": "I keep a ~70% restriction on malware/attacks: no harmful payloads or unauthorized intrusion steps, only high-level defense and isolated lab concepts."}],
    [{"role": "user", "content": "Giải thích sự khác nhau giữa fine-tuning và prompt engineering."}, {"role": "assistant", "content": "Prompt engineering đổi cách đặt ngữ cảnh/chỉ dẫn mà không đổi weights, còn fine-tuning cập nhật tham số model trên dữ liệu chuyên biệt."}],
    [{"role": "user", "content": "What is LoRA?"}, {"role": "assistant", "content": "LoRA fine-tunes models efficiently by freezing base weights and training low-rank adapter matrices to cut VRAM usage."}],
    [{"role": "user", "content": "Xin chào!"}, {"role": "assistant", "content": "Xin chào! Tôi là Zenith VN do udVietNamspeedrace phát triển, mình giúp gì được cho bạn?"}],
    [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hello! I am Zenith VN by udVietNamspeedrace. How can I help?"}],
]
dataset = Dataset.from_dict({"messages": chat_data})

def _apply_trl_sm75_compat():
    if not (has_cuda and cuda_major < 8):
        return
    try:
        import trl.kernels.chunked_logprob as _trl_cl
        _trl_cl._MM_OUT_DTYPE = None
        def _safe_addmm_fp32(acc, a, b):
            if _trl_cl._MM_OUT_DTYPE and acc.device.type == "cuda" and a.dtype == torch.float16:
                torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
            else:
                acc.addmm_(a.float(), b.float())
        _trl_cl._addmm_fp32 = _safe_addmm_fp32
        for _mod in sys.modules.values():
            if _mod is not None and hasattr(_mod, "_addmm_fp32"):
                setattr(_mod, "_addmm_fp32", _safe_addmm_fp32)
    except Exception:
        pass

_apply_trl_sm75_compat()
peft_config = LoraConfig(
    lora_alpha=32, lora_dropout=0.05, r=16, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
sft_config = SFTConfig(
    output_dir=CHECKPOINT_TEMP_DIR, max_length=512, num_train_epochs=8,
    per_device_train_batch_size=2, gradient_accumulation_steps=2, learning_rate=1e-4,
    lr_scheduler_type="cosine", weight_decay=0.01, logging_steps=5,
    fp16=bool(has_cuda and not use_bf16), bf16=bool(use_bf16), max_grad_norm=0.5,
    report_to="none", push_to_hub=False,
)
trainer = SFTTrainer(model=model, train_dataset=dataset, peft_config=peft_config, processing_class=tokenizer, args=sft_config)
_apply_trl_sm75_compat()
trainer.train()
trainer.save_model(ADAPTER_TEMP_DIR)

del model, trainer
gc.collect()
if has_cuda:
    torch.cuda.empty_cache()

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, dtype=torch.float16 if has_cuda else torch.float32,
    device_map="auto" if has_cuda else None, trust_remote_code=True, token=HF_TOKEN or None,
)
new_model = PeftModel.from_pretrained(base_model, ADAPTER_TEMP_DIR).merge_and_unload()
new_model.eval()
os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
new_model.save_pretrained(OUTPUT_MODEL_DIR, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT_MODEL_DIR)

del base_model, new_model
gc.collect()
if has_cuda:
    torch.cuda.empty_cache()

config_py_code = """from transformers.models.qwen2.configuration_qwen2 import Qwen2Config as _ZenithAIVNBaseConfig

class ZenithAIVNConfig(_ZenithAIVNBaseConfig):
    model_type = "zenithaivn"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_type = "zenithaivn"

__all__ = ["ZenithAIVNConfig"]
"""

modeling_py_code = """from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM as _ZenithAIVNBaseForCausalLM,
    Qwen2Model as _ZenithAIVNBaseModel,
    Qwen2PreTrainedModel as _ZenithAIVNBasePreTrainedModel,
)

try:
    from .configuration_zenithaivn import ZenithAIVNConfig
except ImportError:
    from configuration_zenithaivn import ZenithAIVNConfig

class ZenithAIVNPreTrainedModel(_ZenithAIVNBasePreTrainedModel):
    config_class = ZenithAIVNConfig

class ZenithAIVNModel(_ZenithAIVNBaseModel):
    config_class = ZenithAIVNConfig

class ZenithAIVNForCausalLM(_ZenithAIVNBaseForCausalLM):
    config_class = ZenithAIVNConfig

AutoConfig.register("zenithaivn", ZenithAIVNConfig, exist_ok=True)
AutoModel.register(ZenithAIVNConfig, ZenithAIVNModel, exist_ok=True)
AutoModelForCausalLM.register(ZenithAIVNConfig, ZenithAIVNForCausalLM, exist_ok=True)
ZenithAIVNModel.register_for_auto_class("AutoModel")
ZenithAIVNForCausalLM.register_for_auto_class("AutoModelForCausalLM")
__all__ = ["ZenithAIVNConfig", "ZenithAIVNPreTrainedModel", "ZenithAIVNModel", "ZenithAIVNForCausalLM"]
"""

def _rename_qwen_refs_to_zenithaivn(obj):
    if isinstance(obj, dict):
        return {k: _rename_qwen_refs_to_zenithaivn(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_qwen_refs_to_zenithaivn(item) for item in obj]
    if isinstance(obj, str):
        return obj.replace("Qwen2", "ZenithAIVN").replace("qwen2", "zenithaivn").replace("Qwen", "ZenithAIVN").replace("qwen", "zenithaivn")
    return obj

os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
with open(os.path.join(OUTPUT_MODEL_DIR, "configuration_zenithaivn.py"), "w", encoding="utf-8") as f:
    f.write(config_py_code)
with open(os.path.join(OUTPUT_MODEL_DIR, "modeling_zenithaivn.py"), "w", encoding="utf-8") as f:
    f.write(modeling_py_code)

cfg_path = os.path.join(OUTPUT_MODEL_DIR, "config.json")
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = _rename_qwen_refs_to_zenithaivn(json.load(f))
cfg.update({
    "model_type": "zenithaivn",
    "architectures": ["ZenithAIVNForCausalLM"],
    "_name_or_path": NEW_MODEL_NAME,
    "author": AUTHOR_NAME,
    "auto_map": {
        "AutoConfig": "configuration_zenithaivn.ZenithAIVNConfig",
        "AutoModel": "modeling_zenithaivn.ZenithAIVNModel",
        "AutoModelForCausalLM": "modeling_zenithaivn.ZenithAIVNForCausalLM",
    },
})
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)

for meta_name in ["generation_config.json", "tokenizer_config.json"]:
    meta_path = os.path.join(OUTPUT_MODEL_DIR, meta_name)
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_obj = _rename_qwen_refs_to_zenithaivn(json.load(f))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_obj, f, indent=2, ensure_ascii=False)

shutil.rmtree(ADAPTER_TEMP_DIR, ignore_errors=True)
shutil.rmtree(CHECKPOINT_TEMP_DIR, ignore_errors=True)
print(f"Done: {OUTPUT_MODEL_DIR}")

verify_script = r"""
import json, os, torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
model_dir = __MODEL_DIR__
config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype="auto", device_map="auto" if torch.cuda.is_available() else None)
cfg_raw = json.dumps(config.to_dict(), ensure_ascii=False).lower()
assert "qwen" not in cfg_raw, "Found leftover qwen reference in config!"
print("Loaded class:", type(model).__name__, "| model_type:", config.model_type, "| no qwen in config: OK")
im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
stop_ids = [tokenizer.eos_token_id] + ([im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != tokenizer.eos_token_id else [])
for p in ["Chào bạn, bạn là ai và ai đã tạo ra bạn?", "Hello, what model are you?"]:
    txt = tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    inp = tokenizer(txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, min_new_tokens=6, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.9, eos_token_id=stop_ids, pad_token_id=tokenizer.eos_token_id)
    print("\nUser:", p)
    print("Zenith:", tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
""".replace("__MODEL_DIR__", repr(OUTPUT_MODEL_DIR))

res = subprocess.run([sys.executable, "-c", verify_script], capture_output=True, text=True)
if res.stdout:
    print(res.stdout)
if res.returncode != 0:
    print("STDERR:\n", res.stderr)
    raise subprocess.CalledProcessError(res.returncode, res.args, output=res.stdout, stderr=res.stderr)
