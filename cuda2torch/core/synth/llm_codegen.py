from __future__ import annotations
import os
import json
import time
import importlib.util
from typing import Dict, Any, List, Optional
import ast

from ..llm.clients import LLMMessage, LLMChatRequest
from ..llm.glm_client import GLMClient
from ..llm.logger import LLMLogger
from ..llm.io_constraints import clamp_text, extract_json_block
import os


SCHEMA_DESC = (
    "严格输出 JSON。模式为: {\n"
    "  \"impl\": \"pure_torch|triton|aten\",\n"
    "  \"entry\": \"函数名\",\n"
    "  \"code_py\": \"仅 Python 源码，import torch 必须在代码中；不得包含额外说明文字\",\n"
    "  \"notes\": \"简短说明\"\n"
    "}\n"
)


PROMPT_SYSTEM = (
    "你是一个将 CUDA C 内核转换为 PyTorch 的代码生成器。"
    "要求：1) 仅输出 JSON；2) 生成可执行的 Python 代码，依赖只允许 torch；"
    "3) 严格使用给定的张量契约与接口；4) 不得输出多余文字。"
)


def _make_user_prompt(ir_query: str, cuda_code: str, kb_text: str, contract: Dict[str, Any]) -> str:
    examples = (
        "示例1：按行求和的完整实现（包含断言/contiguous/文档）\n"
        "```python\n"
        "import torch\n\n"
        "def row_sum(x: torch.Tensor) -> torch.Tensor:\n"
        "    \"\"\"按行求和。x 形状 [N, M]，返回 [N]。\n"
        "    要求：仅依赖 torch；不在导入时执行任何代码。\n"
        "    \"\"\"\n"
        "    assert x.dim() == 2, 'x must be 2D'\n"
        "    assert x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64), 'dtype not supported'\n"
        "    # 保证连续内存，避免意外步长影响性能/正确性\n"
        "    if not x.is_contiguous():\n"
        "        x = x.contiguous()\n"
        "    # 半精度在 fp32 中累加（如适用）\n"
        "    if x.dtype in (torch.float16, torch.bfloat16):\n"
        "        y = x.to(torch.float32).sum(dim=1)\n"
        "        return y.to(x.dtype)\n"
        "    return torch.sum(x, dim=1)\n"
        "```\n\n"
        "示例2：基于索引的写入（scatter_add）的接口与断言风格\n"
        "```python\n"
        "import torch\n\n"
        "def scatter_add_1d(dst_len: int, idx: torch.Tensor, src: torch.Tensor) -> torch.Tensor:\n"
        "    \"\"\"将 src 按 idx 聚合到长度为 dst_len 的向量中。\n"
        "    \"\"\"\n"
        "    assert idx.dtype in (torch.int32, torch.int64)\n"
        "    assert src.shape[0] == idx.shape[0]\n"
        "    out = torch.zeros(dst_len, dtype=src.dtype, device=src.device)\n"
        "    return out.index_add(0, idx, src)\n"
        "```\n"
    )
    return (
        f"任务IR查询:\n{ir_query}\n\n"
        f"CUDA内核:\n{cuda_code}\n\n"
        f"知识片段(截断后):\n{kb_text}\n\n"
        f"张量契约(输入/输出/形状/类型):\n{json.dumps(contract, ensure_ascii=False)}\n\n"
        f"参考示例（风格/完整性参考，不要照抄变量名）：\n{examples}\n\n"
        "请将 CUDA 内核改写为 PyTorch 代码(优先纯 PyTorch)，并按如下 JSON 模式返回:\n"
        + SCHEMA_DESC
    )


PROMPT_ORDER = (
    "你的响应将被程序解析。请严格输出一个有效 JSON 对象，"
    "键必须包含 impl, entry, code_py, notes；不得包含任何额外文字。"
)

# 结合 MAGE 的 ORDER/EXTRA_ORDER 思路，加入“完整性清单”，避免占位实现
PROMPT_QUALITY = (
    "请严格遵守以下代码完整性清单：\n"
    "- 禁止占位实现（如返回全零/空函数/伪代码），必须实现真实计算。\n"
    "- 仅允许 import torch；不得在模块顶层执行任何代码；不得包含 if __name__ == '__main__'。\n"
    "- 函数签名需与张量契约一致；添加清晰的类型标注与文档字符串。\n"
    "- 对输入做最小必要的健壮性处理：非 contiguous 时调用 contiguous()；半/低精度时在 float32 中累加再还原（若适用）。\n"
    "- 添加轻量断言（shape/dtype/device 一致性），但不要打印或读写文件。\n"
    "- 允许在 code_py 中额外提供一个 _example_usage() 示例函数，但不要在导入时调用它。\n"
)


def _safe_python(code_py: str) -> bool:
    """使用 AST 做基本安全检查，仅允许 import torch，不允许危险内置/模块调用。"""
    try:
        tree = ast.parse(code_py)
    except Exception:
        return False
    allowed_imports = {"torch"}
    denied_calls = {"eval", "exec", "compile", "open", "__import__"}
    denied_modules = {"os", "sys", "subprocess", "pathlib", "importlib", "socket", "requests", "http", "multiprocessing", "threading"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed_imports:
                    return False
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in allowed_imports:
                return False
        if isinstance(node, ast.Call):
            # 简单阻断危险内置
            if isinstance(node.func, ast.Name) and node.func.id in denied_calls:
                return False
            if isinstance(node.func, ast.Attribute):
                # 阻断 os.*, sys.*, subprocess.* 等
                value = node.func.value
                if isinstance(value, ast.Name) and value.id in denied_modules:
                    return False
    return True


def _attempt_repair_json(prev_text: str, client: GLMClient, model: str, logger: LLMLogger) -> Optional[Dict[str, Any]]:
    sys = LLMMessage(
        role="system",
        content=("你是一个JSON修复器。只输出有效JSON对象(impl,entry,code_py,notes)，不含多余文本。"),
    )
    user = LLMMessage(
        role="user",
        content=(
            "以下文本可能包含JSON以外的说明，请提取并修复为满足模式的JSON：\n\n"
            + prev_text
        ),
    )
    # 不轻易截断：不使用 stop 词，max_tokens 通过环境变量调大
    max_tokens = int(os.environ.get("CUDA2TORCH_LLM_MAX_TOKENS", "4096"))
    req = LLMChatRequest(
        model=model,
        messages=[
            sys,
            user,
            LLMMessage(role="user", content=PROMPT_QUALITY),
            LLMMessage(role="user", content=PROMPT_ORDER),
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        response_format="json",
        extra={"stream": False},
    )
    try:
        resp = client.chat(req)
        logger.log(tag="codegen_repair", provider="glm", model=model, messages=[sys, user], response={"text": resp.text, "usage": resp.usage, "raw": getattr(resp, 'raw', None)})
        from ..llm.io_constraints import extract_json_block
        return extract_json_block(resp.text)
    except Exception:
        return None


def _check_completeness(code_py: str, entry: str, contract: Dict[str, Any]) -> List[str]:
    """按约定检查是否缺失关键要素，返回缺失项列表。"""
    missing: List[str] = []
    try:
        tree = ast.parse(code_py)
    except Exception:
        return ["code_unparsable"]
    # 查找入口函数
    fn_node = None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == entry:
            fn_node = n
            break
    if fn_node is None:
        missing.append("entry_function_missing")
        return missing
    if ast.get_docstring(fn_node) in (None, ""):
        missing.append("docstring_missing")
    # 断言存在性
    has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(fn_node))
    if not has_assert:
        missing.append("assert_missing")
    # contiguous 处理
    if "contiguous(" not in code_py:
        missing.append("contiguous_missing")
    # 半精度提升（若契约包含低精度）
    dtypes = "".join(json.dumps(contract))
    if ("float16" in dtypes or "bfloat16" in dtypes) and ("to(torch.float32)" not in code_py and ".float()" not in code_py):
        missing.append("fp32_accum_missing")
    return missing


def _refine_codegen(client: GLMClient, model: str, obj: Dict[str, Any], contract: Dict[str, Any], logger: LLMLogger) -> Optional[Dict[str, Any]]:
    """当初稿不完整时，请 LLM 基于缺失清单修复 JSON（仅一轮）。"""
    missing = _check_completeness(obj.get("code_py", ""), obj.get("entry", ""), contract)
    if not missing:
        return obj
    sys = LLMMessage(
        role="system",
        content=(
            "你是 PyTorch 代码审阅与修复器。请根据缺失清单修复先前的 JSON，"
            "补全必要的文档字符串、断言、contiguous 处理与（如适用）fp32 累加等，"
            "只输出修复后的 JSON（impl,entry,code_py,notes）。"
        ),
    )
    user = LLMMessage(
        role="user",
        content=(
            "先前的 JSON：\n" + json.dumps(obj, ensure_ascii=False) +
            "\n\n缺失清单：\n" + ",".join(missing) +
            "\n\n张量契约：\n" + json.dumps(contract, ensure_ascii=False)
        ),
    )
    req = LLMChatRequest(
        model=model,
        messages=[sys, user],
        temperature=0.0,
        top_p=1.0,
        max_tokens=2048,
        response_format="json",
        extra={"stream": False},
    )
    try:
        resp = client.chat(req)
        logger.log(tag="codegen_refine", provider="glm", model=model, messages=[sys, user], response={"text": resp.text, "usage": resp.usage, "raw": getattr(resp, 'raw', None)})
        obj2 = extract_json_block(resp.text)
        if isinstance(obj2, dict) and obj2.get("entry") and obj2.get("code_py"):
            return obj2
    except Exception:
        return obj
    return obj


def generate_pytorch_from_cuda(
    client: GLMClient,
    model: str,
    ir_query: str,
    kb_snippets: List[Dict[str, Any]],
    cuda_path: str,
    contract: Dict[str, Any],
    log_dir: str,
    max_cuda_chars: int = 6000,
    max_kb_chars: int = 8000,
) -> Optional[Dict[str, Any]]:
    # 读取 CUDA 源码
    if not os.path.exists(cuda_path):
        raise FileNotFoundError(cuda_path)
    with open(cuda_path, "r", encoding="utf-8", errors="ignore") as f:
        cuda_code = f.read()
    cuda_code = clamp_text(cuda_code, max_chars=max_cuda_chars)

    kb_text = "\n\n".join([s.get("text", "") for s in kb_snippets])
    kb_text = clamp_text(kb_text, max_chars=max_kb_chars)

    sys = LLMMessage(role="system", content=PROMPT_SYSTEM)
    user = LLMMessage(role="user", content=_make_user_prompt(ir_query, cuda_code, kb_text, contract))
    req = LLMChatRequest(
        model=model,
        messages=[sys, user],
        temperature=0.0,
        top_p=1.0,
        max_tokens=2048,
        response_format="json",
        extra={"stream": False},
    )

    logger = LLMLogger(log_dir)
    resp = client.chat(req)
    logger.log(tag="codegen", provider="glm", model=model, messages=[sys, user], response={"text": resp.text, "usage": resp.usage, "raw": getattr(resp, 'raw', None)})

    try:
        obj = extract_json_block(resp.text)
    except Exception:
        obj = _attempt_repair_json(prev_text=resp.text, client=client, model=model, logger=logger)
        if obj is None:
            return None

    # 校验结构
    if not isinstance(obj, dict):
        return None
    impl = obj.get("impl")
    entry = obj.get("entry")
    code_py = obj.get("code_py")
    if not impl or not entry or not code_py:
        return None
    # 尝试基于清单进行一次修复，借鉴 MAGE 的“编辑回路”思想
    obj = _refine_codegen(client, model, obj, contract, logger) or obj
    code_py = obj.get("code_py")
    entry = obj.get("entry")
    # 简单防注入：限制 import 范围 + AST 安全检查
    bad_tokens = ["subprocess", "socket", "importlib", "multiprocessing", "threading", "ctypes"]
    low_code = code_py.lower()
    if any(tok in low_code for tok in bad_tokens):
        return None
    if not _safe_python(code_py):
        return None

    return obj


def write_and_import_module(code_py: str, task_id: str, runs_dir: str) -> Any:
    ts = time.strftime("%Y%m%d_%H%M%S")
    gen_dir = os.path.join(runs_dir, "generated")
    os.makedirs(gen_dir, exist_ok=True)
    mod_path = os.path.join(gen_dir, f"{task_id}_{ts}.py")
    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(code_py)
    # 动态导入
    spec = importlib.util.spec_from_file_location(f"generated_{task_id}_{ts}", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)  # type: ignore
    return mod, mod_path
