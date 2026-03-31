from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class Config:
    # 内存参数
    page_size: int = 2 * 1024 * 1024  # 2MB
    virtual_size: int = 256 * 1024 * 1024 * 1024  # 256GB
    min_maintain_blocks: int = 100
    max_maintain_blocks: int = 200
    is_worker: bool = False
    master_pid: int = None
    manager_devices = {
        0: {"enabled": True, "memory_usage": 0.95},
        # 5: {"enabled": True, "memory_usage": 0.95},
        # 6: {"enabled": True, "memory_usage": 0.95},
        # 7: {"enabled": True, "memory_usage": 0.95},
    }

    def __getitem__(self, key):
        return getattr(self, key)
    
    @classmethod
    def get(self, name: str, default=None):
        return getattr(self, name, default)
    
    @classmethod
    def set(cls, name: str, value):
        setattr(cls, name, value)

    @classmethod
    def get_manager_device_configs(cls) -> Dict[int, "MemoryManagerDeviceConfig"]:
        raw_configs = getattr(cls, "manager_devices", {}) or {}
        default_page_size = cls.get("page_size", 2 * 1024 * 1024)
        normalized: Dict[int, MemoryManagerDeviceConfig] = {}

        for raw_device_id, raw_config in raw_configs.items():
            device_id = int(raw_device_id)
            if isinstance(raw_config, MemoryManagerDeviceConfig):
                page_size = raw_config.page_size or default_page_size
                normalized[device_id] = MemoryManagerDeviceConfig(
                    device_id=device_id,
                    enabled=raw_config.enabled,
                    memory_usage=raw_config.memory_usage,
                    page_size=page_size,
                )
                continue

            cfg = dict(raw_config)
            normalized[device_id] = MemoryManagerDeviceConfig(
                device_id=device_id,
                enabled=cfg.get("enabled", True),
                memory_usage=cfg.get("memory_usage", 0.95),
                page_size=cfg.get("page_size", default_page_size),
            )

        return dict(sorted(normalized.items()))


@dataclass(frozen=True)
class MemoryManagerDeviceConfig:
    device_id: int
    enabled: bool = True
    memory_usage: float = 0.95
    page_size: Optional[int] = None
