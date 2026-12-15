# Zenith VN 0.5B

Zenith VN là script fine-tune mô hình ngôn ngữ hai ngôn ngữ Việt - Anh dựa trên [Qwen/Qwen1.5-0.5B-Chat](https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat). Script huấn luyện adapter LoRA, hợp nhất adapter vào mô hình gốc và xuất bản bản mô hình tùy chỉnh dưới tên `Zenith-VN-0.5B`.

Mô hình được phát triển bởi **udVietNamspeedrace**.

## Tính năng

- Fine-tune bằng LoRA/PEFT và TRL `SFTTrainer`.
- Hỗ trợ GPU NVIDIA 4-bit với bfloat16 trên GPU Hỗ trợ hoặc float16 trên GPU khác.
- Tự động chọn thiết bị phù hợp với CUDA hoặc CPU.
- Phản hồi bằng tiếng Việt và tiếng Anh.
- Giới hạn dữ liệu huấn luyện về an toàn cho chủ đề malware, khai thác và tấn công trái phép.
- Hợp nhất adapter và lưu mô hình hoàn chỉnh kèm tokenizer.
- Tạo các lớp cấu hình/ mô hình tùy chỉnh cho Transformers.
- Chạy kiểm tra tải mô hình và sinh văn bản sau khi huấn luyện.

## Yêu cầu

- Python 3.10 trở lên.
- CUDA và NVIDIA GPU để huấn luyện 4-bit (khuyến nghị); CPU cũng có thể chạy nhưng sẽ chậm.
- Khoảng trống ổ đĩa đủ lớn cho mô hình gốc, adapter, checkpoint và mô hình đã hợp nhất.

Các thư viện chính:

```text
transformers
trl
peft
bitsandbytes
datasets
accelerate
huggingface_hub
torch
setuptools
```

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U "setuptools<82" transformers trl peft bitsandbytes datasets accelerate huggingface_hub
```

Trên Windows, kích hoạt môi trường ảo bằng:

```powershell
.venv\Scripts\Activate.ps1
```

Một số mô hình trên Hugging Face có thể yêu cầu đăng nhập. Đặt token tùy chọn bằng biến môi trường:

```bash
export HF_TOKEN="hf_..."
```

Trên Windows PowerShell:

```powershell
$env:HF_TOKEN="hf_..."
```

## Chạy huấn luyện

Chạy script từ thư mục gốc của repository:

```bash
python zenith0.5/zenithtrain0.5b.py
```

Sau khi hoàn tất, mô hình sẽ được lưu tại:

```text
./Zenith-VN-0.5B
```

Adapter tạm thời và checkpoint tạm thời sẽ nằm trong các thư mục `_temp_zenith_adapter` và `_temp_checkpoints` trong quá trình chạy, sau đó được script dọn dẹp.

## Cấu hình huấn luyện

Các tham số mặc định trong script:

| Tham số | Giá trị |
|---|---|
| Mô hình gốc | `Qwen/Qwen1.5-0.5B-Chat` |
| LoRA rank | `16` |
| LoRA alpha | `32` |
| LoRA dropout | `0.05` |
| Epoch | `8` |
| Batch size mỗi GPU | `2` |
| Gradient accumulation | `2` |
| Learning rate | `1e-4` |
| Max sequence length | `512` |
| Scheduler | cosine |

Bạn có thể chỉnh các biến và cấu hình trong `zenith0.5/zenithtrain0.5b.py` để thay đổi mô hình gốc, tên bản mô hình, dữ liệu huấn luyện hoặc tham số LoRA/SFT.

## Dùng mô hình đã tạo

Ví dụ nạp mô hình bằng Transformers:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = "./Zenith-VN-0.5B"

tokenizer = AutoTokenizer.from_pretrained(
    model_dir,
    trust_remote_code=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    trust_remote_code=True,
    dtype="auto",
    device_map="auto" if torch.cuda.is_available() else None,
)

prompt = "Hello, who are you?"
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

answer = tokenizer.decode(
    output[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)
print(answer)
```

## Cấu trúc dự án

```text
.
├── README.md
└── zenith0.5/
    └── zenithtrain0.5b.py
```

## Lưu ý

- Script tải mô hình gốc từ Hugging Face; kết nối mạng và quyền truy cập cần thiết ở lần chạy đầu tiên.
- Khi chạy trên GPU compute capability thấp hơn 8.0, script tự vô hiệu hóa bfloat16 để ưu tiên tương thích.
- Dữ liệu huấn luyện hiện tại được nhúng trực tiếp trong script. Hãy tự kiểm tra và bảo vệ dữ liệu nếu thay thế bằng dữ liệu riêng.
