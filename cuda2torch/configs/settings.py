import os
from dataclasses import dataclass


@dataclass
class Settings:
    device_preferred: int = int(os.environ.get("CUDA2TORCH_DEVICE", 3))
    dtype_default: str = os.environ.get("CUDA2TORCH_DTYPE", "float32")
    kb_root: str = os.environ.get("CUDA2TORCH_KB", os.path.join(os.path.dirname(__file__), "..", "core", "kb"))
    log_dir: str = os.environ.get("CUDA2TORCH_LOG", os.path.join(os.path.dirname(__file__), "..", "..", "runs"))
    llm_provider: str = os.environ.get("CUDA2TORCH_LLM_PROVIDER", "")  # e.g., 'glm'
    llm_model: str = os.environ.get("CUDA2TORCH_LLM_MODEL", "")
    llm_base_url: str = os.environ.get("CUDA2TORCH_LLM_BASE_URL", "")
    llm_api_key: str = os.environ.get("CUDA2TORCH_LLM_API_KEY", "")
    use_llm_planner: bool = os.environ.get("CUDA2TORCH_USE_LLM_PLANNER", "0") == "1"
    use_llm_codegen: bool = os.environ.get("CUDA2TORCH_USE_LLM_CODEGEN", "0") == "1"
    seed: int = int(os.environ.get("CUDA2TORCH_SEED", 42))

    def resolve_device(self):
        import torch
        if torch.cuda.is_available():
            idx = self.device_preferred
            if idx < torch.cuda.device_count():
                return torch.device(f"cuda:{idx}")
            return torch.device("cuda")
        return torch.device("cpu")
