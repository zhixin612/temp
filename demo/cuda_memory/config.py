import os
import random
import string
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Config:
    # 内存参数
    page_size: int = 2 * 1024 * 1024  # 2MB
    virtual_size: int = 256 * 1024 * 1024 * 1024  # 256GB
    min_maintain_blocks: int = 100
    max_maintain_blocks: int = 200
    is_worker: bool = False
    master_pid: int = None

    def __getitem__(self, key):
        return getattr(self, key)
    
    @classmethod
    def get(self, name: str, default=None):
        return getattr(self, name, default)
    
    @classmethod
    def set(cls, name: str, value):
        setattr(cls, name, value)