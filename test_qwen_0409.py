import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch_npu.contrib import transfer_to_npu  # 自动将部分代码映射到NPU

# 1. 配置路径
model_path = "/mnt/data1/models/new_qwen3_0p6B/iter_0060000"

def test_inference():
    print("正在初始化 NPU 环境...")
    # 检查 NPU 是否可用
    device = torch.device("npu:0" if torch.npu.is_available() else "cpu")
    print(f"当前使用设备: {device}")

    # 2. 加载分词器和模型
    print("正在加载模型（这可能需要一点时间）...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # 注意：0.6B模型较小，直接加载到 NPU 显存
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,  # 昇腾NPU推荐使用 float16 或 bfloat16
        trust_remote_code=True
    ).to(device)

    model.eval()
    print("模型加载完成！")

    # 3. 准备测试问题
    prompt = "你好，请问你是谁？你能帮我做什么？"
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]

    # 适配 Qwen 的模板转换
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    # 4. 生成回答
    print(f"\n用户问题: {prompt}")
    print("模型回答: ", end="")

    with torch.no_grad():
        generated_ids = model.generate(
            model_inputs.input_ids,
            max_new_tokens=512,
            top_p=0.9,
            temperature=0.7,
            repetition_penalty=1.1,
            do_sample=True
        )

        # 剔除 prompt 部分，只解码生成的回复
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        print(response)


if __name__ == "__main__":
    try:
        test_inference()
    except Exception as e:
        print(f"\n[错误] 测试失败: {e}")