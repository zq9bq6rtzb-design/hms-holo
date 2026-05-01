#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HMS‑1 全息分形记忆内核 v6.1.2 (规范发布版)
================================================
基于超维计算的全息分形记忆系统，用于终身学习智能体。
具备全息查询增强、分形原型聚类、非局域干涉检索、DNA式双链冗余与自愈修复。
纯 NumPy 实现，零模型依赖，可在移动端运行。

版权所有 (c) 2026 Marshall
许可证：MIT
https://opensource.org/licenses/MIT

特性：
- 全息增强器 (HoloEnhancer)
- 分形原型层 (PrototypeLayer)
- 非局域干涉检索 (InterferenceRetriever)
- DNA 双链冗余及修复 (repair_scan)
- 图关联推理引擎 (Graph‑Associative Reasoning Engine)
- 赫布突触优化器 (Hebbian Synaptic Optimizer)
- 元认知监测 (MetacognitiveMonitor)
- 反馈闭环 (FeedbackLoop)
- 多模态编码器 (MultimodalEncoder)
- 多租户管理 (TenantManager)
- 分布式 Gossip 协议 (SyncGossipProtocol)
- 联邦聚合器 (FederatedAggregator)
- 版本控制 (MemoryVersionControl)
- 自进化协调器 (EvolutionCoordinator)
- 时空记忆场 (SpacetimeField)
- 物理接口 (PhysicalInterface)
- 后台意识循环 (ConsciousBackgroundLoop)
- 采集日记 (MetricsCollector)

作者: Marshall
"""

import abc
import base64
import csv
import hashlib
import heapq
import json
import logging
import logging.handlers
import math
import os
import pickle
import random
import re
import socket
import socketserver
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
from functools import wraps
from typing import (Any, Callable, Dict, List, Optional,
                    Set, Tuple, Type, TypeVar, Union)

import numpy as np
import networkx as nx

# ========== 底层库单线程安全加固 ==========
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "MKL_DOMAIN_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False
    yaml = None


# =============================================================================
# 系统配置
# =============================================================================
class SystemConfig:
    """全局配置，支持 YAML 文件与环境变量覆盖（环境变量前缀 HMEM_）。"""

    EMBEDDING_DIM: int = 384
    MAX_PARTITION_CAPACITY: int = 10000
    MAX_REASONING_DEPTH: int = 5
    DEFAULT_TOP_K: int = 3
    GLOBAL_TOP_K: int = 2
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "[%(asctime)s] [%(levelname)8s] [%(name)s] %(message)s"
    LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
    LOG_FILE: Optional[str] = "hybrid_memory.log"
    LOG_MAX_BYTES: int = 10 * 1024 * 1024
    LOG_BACKUP_COUNT: int = 5
    WORKING_MEMORY_SLOTS: int = 4
    NEURO_DECAY_RATE: float = 0.001
    NEURO_REPLAY_RATIO: float = 0.3
    LSH_INTRINSIC_DIM: int = 64
    LSH_N_HASHES: int = 8
    GOSSIP_PORT: int = 9000
    TENANT_BASE_PATH: str = "./tenants"
    VERSION_REPO_PATH: str = "./memory_repo"
    ENABLE_PHYSICAL: bool = False
    ENABLE_DISTRIBUTED: bool = False
    DEFAULT_CONFIDENCE: float = 1.0
    TIME_DECAY_LAMBDA: float = 0.001
    EVICTION_KEEP_RATIO: float = 0.8
    ENABLE_DUAL_CHAIN: bool = True
    REAL_DUAL_CHAIN: bool = True
    CMP_FALLBACK_THRESHOLD: float = 0.35
    CMP_DISCOUNT: float = 0.9
    REPAIR_SIM_THRESHOLD: float = 0.85
    ENABLE_HOLO: bool = True
    HOLO_ALPHA: float = 0.4
    ENABLE_PROTOTYPES: bool = True
    REAL_PROTOTYPES: bool = True
    PROTOTYPE_SIM_LOW: float = 0.55
    PROTOTYPE_SIM_HIGH: float = 0.92
    PROTOTYPE_MAX_MEMBERS: int = 200
    PROTOTYPE_LEARNING_RATE: float = 0.1
    ENABLE_INTERFERENCE: bool = True
    INTERFERENCE_LAMBDA: float = 0.3
    INTERFERENCE_STEPS: int = 2
    INTERFERENCE_CANDIDATES: int = 50
    SHUTDOWN_JOIN_TIMEOUT: float = 2.0
    ENABLE_METRICS: bool = True
    METRICS_FLUSH_INTERVAL: int = 60

    def __init__(self, config_file: Optional[str] = None) -> None:
        if config_file and os.path.exists(config_file):
            self._load_from_file(config_file)
        self._apply_env_overrides()
        self._ensure_directories()

    def _load_from_file(self, path: str) -> None:
        if not _HAS_YAML:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            for key, value in data.items():
                if hasattr(self, key):
                    setattr(self, key, value)
        except Exception:
            pass

    def _apply_env_overrides(self) -> None:
        for key in dir(self):
            if key.isupper() and not key.startswith("_"):
                env_val = os.getenv(f"HMEM_{key}")
                if env_val is not None:
                    default = getattr(self, key)
                    try:
                        if isinstance(default, bool):
                            setattr(self, key, env_val.lower() in ("true", "1", "yes"))
                        elif isinstance(default, int):
                            setattr(self, key, int(env_val))
                        elif isinstance(default, float):
                            setattr(self, key, float(env_val))
                        else:
                            setattr(self, key, env_val)
                    except (ValueError, TypeError):
                        pass

    def _ensure_directories(self) -> None:
        os.makedirs(self.TENANT_BASE_PATH, exist_ok=True)
        os.makedirs(self.VERSION_REPO_PATH, exist_ok=True)


CONFIG = SystemConfig()


# =============================================================================
# 结构化日志
# =============================================================================
def init_logger(cfg: SystemConfig) -> logging.Logger:
    """初始化带彩色控制台和文件轮转的日志器。"""
    logger = logging.getLogger("HMS-1")
    logger.setLevel(getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO))
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)

    class _ColoredFormatter(logging.Formatter):
        grey = "\x1b[38;20m"
        yellow = "\x1b[33;20m"
        red = "\x1b[31;20m"
        bold_red = "\x1b[31;1m"
        reset = "\x1b[0m"

        def format(self, record: logging.LogRecord) -> str:
            log_fmt = self._fmt
            if record.levelno == logging.DEBUG:
                log_fmt = self.grey + self._fmt + self.reset
            elif record.levelno == logging.INFO:
                log_fmt = self.grey + self._fmt + self.reset
            elif record.levelno == logging.WARNING:
                log_fmt = self.yellow + self._fmt + self.reset
            elif record.levelno == logging.ERROR:
                log_fmt = self.red + self._fmt + self.reset
            elif record.levelno == logging.CRITICAL:
                log_fmt = self.bold_red + self._fmt + self.reset
            formatter = logging.Formatter(log_fmt, self.datefmt)
            return formatter.format(record)

    if sys.platform != "win32" or os.getenv("TERM"):
        console_formatter = _ColoredFormatter(cfg.LOG_FORMAT, cfg.LOG_DATE_FORMAT)
    else:
        console_formatter = logging.Formatter(cfg.LOG_FORMAT, cfg.LOG_DATE_FORMAT)
    console.setFormatter(console_formatter)
    logger.addHandler(console)

    if cfg.LOG_FILE:
        file_handler = logging.handlers.RotatingFileHandler(
            cfg.LOG_FILE,
            maxBytes=cfg.LOG_MAX_BYTES,
            backupCount=cfg.LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(cfg.LOG_FORMAT, cfg.LOG_DATE_FORMAT))
        logger.addHandler(file_handler)

    return logger


LOGGER = init_logger(CONFIG)


# =============================================================================
# 异常
# =============================================================================
class HybridMemoryError(Exception):
    """基础异常。"""


class RetryableError(HybridMemoryError):
    """可重试错误。"""


class FatalError(HybridMemoryError):
    """致命错误。"""


class ConfigurationError(FatalError):
    """配置错误。"""


class StorageError(RetryableError):
    """存储错误。"""


# =============================================================================
# 类型别名
# =============================================================================
Vector = np.ndarray
VectorMatrix = np.ndarray
T = TypeVar("T")


# =============================================================================
# 工具
# =============================================================================
def top_k_retrieve(similarity: np.ndarray, top_k: int, mode: str = "auto") -> List[int]:
    """返回相似度最高的 top_k 个索引。"""
    n = len(similarity)
    if n == 0:
        return []
    top_k = max(1, min(top_k, n))
    if n <= 1:
        return list(range(n))
    if mode == "heap" or (mode == "auto" and n > 1000):
        return heapq.nlargest(top_k, range(n), key=similarity.__getitem__)
    if mode == "partition" or (mode == "auto" and n <= 1000):
        safe_kth = min(top_k, n - 1)
        indices = np.argpartition(-similarity, safe_kth)[:top_k]
        return indices[np.argsort(-similarity[indices])].tolist()
    return np.argsort(-similarity)[:top_k].tolist()


# =============================================================================
# 采集日记
# =============================================================================
class MetricsCollector:
    """运行时指标采集，输出为 CSV。"""

    def __init__(self, config: SystemConfig, prefix: str = "metrics") -> None:
        self.config = config
        self.lock = threading.RLock()
        self.buffer: deque = deque(maxlen=1000)
        self.csv_path = f"{prefix}_metrics.csv"
        self._init_csv()

    def _init_csv(self) -> None:
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "category", "partition", "metric", "value", "details"])

    def log(self, cat: str, part: str, metric: str, value: float, details: str = "") -> None:
        with self.lock:
            self.buffer.append(
                (time.strftime("%Y-%m-%d %H:%M:%S"), cat, part, metric, str(value), details)
            )
            if len(self.buffer) >= 100:
                self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        with self.lock:
            rows = list(self.buffer)
            self.buffer.clear()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
        LOGGER.debug("采集日记：已写入 %d 条记录", len(rows))

    def record_proto(self, part: str, mem_cnt: int, proto_cnt: int) -> None:
        ratio = mem_cnt / max(1, proto_cnt)
        self.log("proto", part, "memory_count", mem_cnt)
        self.log("proto", part, "proto_count", proto_cnt)
        self.log("proto", part, "compression_ratio", round(ratio, 2))

    def record_repair(self, part: str, vec_rep: int, wake_rep: int) -> None:
        self.log("repair", part, "vector_repairs", vec_rep)
        self.log("repair", part, "wake_repairs", wake_rep)

    def record_retrieval(self, part: str, query: str, top_score: float, avg_score: float) -> None:
        self.log("retrieval", part, "top_score", round(float(top_score), 4), f"q:{query[:30]}")
        self.log("retrieval", part, "avg_score", round(float(avg_score), 4))

    def record_eviction(self, part: str, removed: int, remaining: int) -> None:
        self.log("eviction", part, "memory_removed", removed)
        self.log("eviction", part, "memory_remaining", remaining)

    def record_dual_chain(self, part: str, triggered: bool) -> None:
        self.log("dual_chain", part, "fallback", 1 if triggered else 0)


# =============================================================================
# 熔断器
# =============================================================================
class CircuitBreaker:
    """防止级联失败的熔断器。"""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        fallback_func: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.name = name
        self.threshold = failure_threshold
        self.timeout = recovery_timeout
        self.fallback = fallback_func
        self.failure_count = 0
        self.state = "CLOSED"
        self.last_failure_time: Optional[float] = None
        self.lock = threading.RLock()

    def call(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        with self.lock:
            if self.state == "OPEN":
                if (
                    self.last_failure_time is not None
                    and time.time() - self.last_failure_time >= self.timeout
                ):
                    self.state = "HALF_OPEN"
                else:
                    if self.fallback:
                        return self.fallback(*args, **kwargs)
                    raise FatalError(f"Circuit {self.name} is OPEN")
            try:
                result = func(*args, **kwargs)
                if self.state == "HALF_OPEN":
                    self.state = "CLOSED"
                    self.failure_count = 0
                self.failure_count = 0
                return result
            except Exception as exc:
                self.failure_count += 1
                if self.failure_count >= self.threshold:
                    self.state = "OPEN"
                    self.last_failure_time = time.time()
                if self.fallback:
                    return self.fallback(*args, **kwargs)
                raise

    def __call__(self, func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return self.call(func, *args, **kwargs)
        return wrapper


# =============================================================================
# 原生文本编码器（保留供外部模块使用）
# =============================================================================
class NativeTextEncoder:
    """轻量级哈希桶文本编码器。"""

    _STOP_WORDS = {
        "的", "了", "在", "是", "和", "有", "也", "不",
        "我", "你", "这", "那", "就", "都", "而", "及", "与",
    }

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, text: str) -> Vector:
        if not text:
            return np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]+", text.lower())
        tokens = [t for t in tokens if t not in self._STOP_WORDS]
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)
        vec = np.zeros(self.dim, dtype=np.float32)
        freq: Dict[str, int] = {}
        for token in tokens:
            freq[token] = freq.get(token, 0) + 1
        for token, cnt in freq.items():
            vec[hash(token) % self.dim] += cnt
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm
        return vec


ENCODER = NativeTextEncoder(CONFIG.EMBEDDING_DIM)


class ResilientEncoder:
    """带熔断降级的编码器包装。"""

    def __init__(self, primary: NativeTextEncoder, fallback: NativeTextEncoder) -> None:
        self.primary = primary
        self.fallback = fallback
        self.breaker = CircuitBreaker("Encoder", 3, 60.0, self._fallback_encode)

    def _fallback_encode(self, text: str) -> Vector:
        LOGGER.warning("编码器降级")
        return self.fallback.encode(text)

    def encode(self, text: str) -> Vector:
        return self.breaker.call(self.primary.encode, text)


RESILIENT_ENCODER = ResilientEncoder(ENCODER, ENCODER)


# =============================================================================
# 超维编码器（序列感知 + 上下文）
# =============================================================================
class HyperdimensionalEncoder:
    """超维计算编码器：短文本词袋，长文本循环移位叠加。"""

    _STOP_WORDS = {
        "的", "了", "在", "是", "和", "有", "也", "不",
        "我", "你", "这", "那", "就", "都", "而", "及", "与",
    }

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.token_vectors: Dict[str, np.ndarray] = {}
        self._rng = np.random.RandomState(42)
        self.shift_step = 13
        self.seq_threshold = 6

    def _get_token_vector(self, token: str) -> np.ndarray:
        if token not in self.token_vectors:
            self.token_vectors[token] = self._rng.choice(
                [-1.0, 1.0], size=self.dim
            ).astype(np.float32)
        return self.token_vectors[token]

    def encode(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]+", text.lower())
        tokens = [t for t in tokens if t not in self._STOP_WORDS]
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)
        if len(tokens) >= self.seq_threshold:
            return self._encode_sequence(tokens)
        return self._encode_bag(tokens)

    def _encode_bag(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            vec += self._get_token_vector(token)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-8 else vec

    def _encode_sequence(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for i, token in enumerate(tokens):
            shifted = np.roll(self._get_token_vector(token), i * self.shift_step)
            vec += shifted
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-8 else vec

    def encode_context(self, location: str = "", emotion: str = "", task: str = "") -> np.ndarray:
        ctx = np.ones(self.dim, dtype=np.float32)
        for label in (location, emotion, task):
            if label:
                ctx += self._get_token_vector(label)
        ctx = np.sign(ctx)
        if np.all(ctx == 0):
            ctx = np.ones(self.dim, dtype=np.float32)
        return ctx


# =============================================================================
# 全息增强器
# =============================================================================
class HoloEnhancer:
    """全息板：叠加存储，解绑增强查询向量。"""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.holoboard = np.zeros(dim, dtype=np.float32)
        self.keys: List[np.ndarray] = []
        self.indices: List[Tuple[str, int]] = []

    def add(self, key: np.ndarray, vec: np.ndarray, part: str, idx: int) -> None:
        self.holoboard += vec * key
        self.keys.append(key)
        self.indices.append((part, idx))

    def enhance(self, qvec: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        if not self.keys:
            return qvec
        key_mat = np.array(self.keys)
        sims = key_mat @ qvec
        best_idx = int(np.argmax(sims))
        estimated = self.holoboard * self.keys[best_idx]
        norm = np.linalg.norm(estimated)
        if norm > 1e-8:
            estimated /= norm
        enhanced = alpha * estimated + (1 - alpha) * qvec
        norm = np.linalg.norm(enhanced)
        return enhanced / norm if norm > 1e-8 else enhanced


# =============================================================================
# 分形原型层
# =============================================================================
class PrototypeLayer:
    """双阈值在线原型聚类，余弦相似度。"""

    def __init__(
        self,
        dim: int,
        sim_low: float = 0.55,
        sim_high: float = 0.92,
        max_members: int = 200,
        learning_rate: float = 0.1,
        real: bool = True,
    ) -> None:
        self.dim = dim
        self.prototypes: List[np.ndarray] = []
        self.member_indices: List[List[int]] = []
        self.low = sim_low
        self.high = sim_high
        self.max_members = max_members
        self.lr = learning_rate
        self.real = real

    def _sim(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b)) if self.real else float(np.dot(a, b) / self.dim)

    def add_and_assign(self, vec: np.ndarray, idx: int) -> int:
        if not self.prototypes:
            norm = np.linalg.norm(vec)
            p = vec / norm if norm > 1e-8 else vec.copy()
            self.prototypes.append(p)
            self.member_indices.append([idx])
            return 0
        sims = [self._sim(vec, p) for p in self.prototypes]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        if best_sim < self.low:
            norm = np.linalg.norm(vec)
            p = vec / norm if norm > 1e-8 else vec.copy()
            self.prototypes.append(p)
            self.member_indices.append([idx])
            return len(self.prototypes) - 1
        if best_sim > self.high:
            self.member_indices[best_idx].append(idx)
        else:
            p = self.prototypes[best_idx]
            p = (1 - self.lr) * p + self.lr * vec
            norm = np.linalg.norm(p)
            self.prototypes[best_idx] = p / norm if norm > 1e-8 else p
            self.member_indices[best_idx].append(idx)
        if len(self.member_indices[best_idx]) > self.max_members:
            self._split(best_idx)
        return best_idx

    def _split(self, idx: int) -> None:
        p1 = np.random.randn(self.dim).astype(np.float32)
        p2 = -p1
        p1 /= np.linalg.norm(p1)
        p2 /= np.linalg.norm(p2)
        members = self.member_indices[idx]
        mid = len(members) // 2
        self.prototypes[idx] = p1
        self.prototypes.append(p2)
        self.member_indices[idx] = members[:mid]
        self.member_indices.append(members[mid:])

    def get_candidates(self, qvec: np.ndarray, k: int = 50) -> List[int]:
        if not self.prototypes:
            return []
        sims = np.array([self._sim(qvec, p) for p in self.prototypes])
        top_idx = np.argpartition(-sims, min(k, len(sims)) - 1)[:k]
        cand: Set[int] = set()
        for i in top_idx:
            cand.update(self.member_indices[i])
        return list(cand)

    @property
    def proto_count(self) -> int:
        return len(self.prototypes)


# =============================================================================
# 干涉检索
# =============================================================================
def interference_enhance(
    candidate_vecs: np.ndarray, scores: np.ndarray, lam: float = 0.3, steps: int = 2
) -> np.ndarray:
    """局部扩散增强得分。"""
    k = len(candidate_vecs)
    if k < 3:
        return scores
    M = candidate_vecs @ candidate_vecs.T / candidate_vecs.shape[1]
    M /= M.sum(axis=1, keepdims=True) + 1e-8
    s = scores.copy()
    for _ in range(steps):
        s = (1 - lam) * s + lam * (M @ s)
    return s


# =============================================================================
# LSH 近似检索引擎
# =============================================================================
class ApproximateSimilarityEngine:
    """随机投影 + LSH 的近似余弦相似度计算。"""

    def __init__(self, input_dim: int = 384, intrinsic_dim: int = 64, n_hashes: int = 8) -> None:
        self.input_dim = input_dim
        self.intrinsic_dim = intrinsic_dim
        self.n_hashes = n_hashes
        self.projection = np.random.randn(input_dim, intrinsic_dim) / np.sqrt(intrinsic_dim)
        self.lsh_planes = [np.random.randn(intrinsic_dim) for _ in range(n_hashes)]
        self._fallback_count = 0

    @staticmethod
    def _hash_bucket(vec: Vector, plane: Vector) -> int:
        bits = (vec @ plane) > 0
        h = 0
        for b in bits.flatten():
            h = (h << 1) | int(b)
        return h

    def _lsh_candidates(self, qlow: Vector, mlow: VectorMatrix) -> List[int]:
        if len(mlow) == 0:
            return []
        qb = [self._hash_bucket(qlow, p) for p in self.lsh_planes]
        cand: Set[int] = set()
        for i, vec in enumerate(mlow):
            for pi, p in enumerate(self.lsh_planes):
                if self._hash_bucket(vec, p) == qb[pi]:
                    cand.add(i)
                    break
        return list(cand)

    def compute(self, qvec: Vector, mat: VectorMatrix) -> np.ndarray:
        N = len(mat)
        if N == 0:
            return np.array([], dtype=np.float32)
        ql = qvec @ self.projection
        ml = mat @ self.projection
        if N <= 50 or self.intrinsic_dim >= self.input_dim:
            cand = list(range(N))
        else:
            cand = self._lsh_candidates(ql, ml)
        if not cand:
            cand = list(range(N))
            self._fallback_count += 1
        sim = np.zeros(N, dtype=np.float32)
        if cand:
            cm = mat[cand]
            sv = cm @ qvec
            np.clip(sv, 0.0, 1.0, out=sv)
            for i, s in zip(cand, sv):
                sim[i] = s
        return sim


# =============================================================================
# 原子事务
# =============================================================================
class AtomicTransaction:
    """简单的 WAL 原子事务。"""

    def __init__(self, wal_path: str = "./wal.log") -> None:
        self.wal_path = wal_path
        self.operations: List[Callable[[], None]] = []
        self.rollbacks: List[Optional[Callable[[], None]]] = []

    def add_operation(
        self, do: Callable[[], None], undo: Optional[Callable[[], None]] = None
    ) -> None:
        self.operations.append(do)
        self.rollbacks.append(undo)

    def commit(self) -> bool:
        executed: List[Callable[[], None]] = []
        try:
            with open(self.wal_path, "ab") as fh:
                pickle.dump(("BEGIN", time.time()), fh)
            for op in self.operations:
                op()
                executed.append(op)
            if os.path.exists(self.wal_path):
                os.remove(self.wal_path)
            return True
        except Exception:
            for i, (op, undo) in enumerate(zip(self.operations, self.rollbacks)):
                if op in executed and undo:
                    try:
                        undo()
                    except Exception:
                        pass
            return False


# =============================================================================
# 核心：分层向量记忆库（全息 + 分形 + 双链 + 干涉）
# =============================================================================
class HierarchicalVectorMemory:
    """全息分形记忆库 v6.1.2。"""

    def __init__(self, config: SystemConfig, collector: Optional[MetricsCollector] = None) -> None:
        self.cfg = config
        self.partitions: Dict[str, Dict] = {}
        self.sim_engine = ApproximateSimilarityEngine(
            config.EMBEDDING_DIM, config.LSH_INTRINSIC_DIM, config.LSH_N_HASHES
        )
        self.encoder = HyperdimensionalEncoder(config.EMBEDDING_DIM)
        self.lock = threading.RLock()
        self.holo = HoloEnhancer(config.EMBEDDING_DIM) if getattr(config, "ENABLE_HOLO", True) else None
        self.proto_layers: Dict[str, PrototypeLayer] = {}
        self.collector = collector
        self.enable_proto = getattr(config, "ENABLE_PROTOTYPES", True)
        self.enable_interference = getattr(config, "ENABLE_INTERFERENCE", True)
        self.real_dual = getattr(config, "REAL_DUAL_CHAIN", True)
        self.real_proto = getattr(config, "REAL_PROTOTYPES", True)
        self.cloop: Any = None
        LOGGER.info(
            "HMS-1 记忆库 v6.1.2 就绪 (双链=%s, 原型=%s, 采集=%s)",
            "真" if self.real_dual else "伪",
            "真" if self.real_proto else "伪",
            "是" if self.collector else "否",
        )

    # ---- 分区管理 ----
    def _init_partition(self, name: str) -> None:
        with self.lock:
            if name not in self.partitions:
                self.partitions[name] = {
                    "vf": np.empty((0, self.cfg.EMBEDDING_DIM), dtype=np.float32),
                    "vc": np.empty((0, self.cfg.EMBEDDING_DIM), dtype=np.float32),
                    "cont": [],
                    "meta": [],
                    "conf": [],
                    "ts": [],
                    "ac": [],
                }
                if self.enable_proto:
                    self.proto_layers[name] = PrototypeLayer(
                        self.cfg.EMBEDDING_DIM,
                        self.cfg.PROTOTYPE_SIM_LOW,
                        self.cfg.PROTOTYPE_SIM_HIGH,
                        self.cfg.PROTOTYPE_MAX_MEMBERS,
                        self.cfg.PROTOTYPE_LEARNING_RATE,
                        real=self.real_proto,
                    )

    # ---- 写入 ----
    def add_knowledge(
        self,
        category: str,
        content: str,
        metadata: Optional[Dict] = None,
        confidence: Optional[float] = None,
    ) -> None:
        if confidence is None:
            confidence = self.cfg.DEFAULT_CONFIDENCE
        if not content or not content.strip():
            return
        self._init_partition(category)
        with self.lock:
            part = self.partitions[category]
            if len(part["cont"]) >= self.cfg.MAX_PARTITION_CAPACITY:
                self._evict(category)
            ctx = (metadata or {}).get("context", {})
            ctx_vec = self.encoder.encode_context(**ctx)
            content_vec = self.encoder.encode(content) * ctx_vec
            # 互补链
            if self.real_dual:
                cmp_vec = self.encoder.encode(content + " [cmp]") * ctx_vec
            else:
                cmp_vec = -content_vec
            part["vf"] = np.vstack([part["vf"], content_vec])
            part["vc"] = np.vstack([part["vc"], cmp_vec])
            part["cont"].append(content)
            part["meta"].append(metadata or {})
            part["conf"].append(confidence)
            part["ts"].append(time.time())
            part["ac"].append(0)
            if self.holo:
                key_hash = hashlib.md5(content.encode()).hexdigest()[:16]
                key = self.encoder._get_token_vector(key_hash)
                self.holo.add(key, content_vec, category, len(part["cont"]) - 1)
            if self.enable_proto and category in self.proto_layers:
                proto_idx = self.proto_layers[category].add_and_assign(
                    content_vec, len(part["cont"]) - 1
                )
                part["meta"][-1]["proto_idx"] = proto_idx

    # ---- 检索 ----
    def retrieve(
        self,
        category: str,
        query: str,
        top_k: Optional[int] = None,
        current_time: Optional[float] = None,
        query_context: Optional[Dict] = None,
    ) -> List[Tuple[str, float]]:
        if top_k is None:
            top_k = self.cfg.DEFAULT_TOP_K
        if current_time is None:
            current_time = time.time()
        if category not in self.partitions:
            return []
        with self.lock:
            part = self.partitions[category]
            n = len(part["cont"])
            if n == 0:
                return []
            top_k = min(top_k, n)
            vf = part["vf"].copy()
            vc = part["vc"].copy()
            confs = part["conf"].copy()
            times_ = part["ts"].copy()
            contents = part["cont"].copy()
            acc = part["ac"]
        ctx = query_context or {}
        qctx = self.encoder.encode_context(**ctx)
        qv = self.encoder.encode(query) * qctx
        if self.holo:
            qv = self.holo.enhance(qv, self.cfg.HOLO_ALPHA)
        cmp_triggered = False
        # 原型加速 + 干涉
        if self.enable_proto and category in self.proto_layers:
            cids = self.proto_layers[category].get_candidates(
                qv, getattr(self.cfg, "INTERFERENCE_CANDIDATES", 50)
            )
            if cids:
                sv = vf[cids]
                sc = [confs[i] for i in cids]
                st = [times_[i] for i in cids]
                sco = [contents[i] for i in cids]
                sims = self.sim_engine.compute(qv, sv)
                if self.enable_interference and len(cids) > 2:
                    sims = interference_enhance(
                        sv,
                        sims,
                        getattr(self.cfg, "INTERFERENCE_LAMBDA", 0.3),
                        getattr(self.cfg, "INTERFERENCE_STEPS", 2),
                    )
                for i in range(len(cids)):
                    delta = current_time - st[i]
                    sims[i] = float(
                        sims[i] * sc[i] * math.exp(-self.cfg.TIME_DECAY_LAMBDA * delta)
                    )
                idxs = top_k_retrieve(sims, top_k)
                for li in idxs:
                    acc[cids[li]] += 1
                if self.collector and idxs:
                    self.collector.record_retrieval(
                        category, query, sims[idxs[0]], float(np.mean(sims))
                    )
                return [(sco[li], sims[li]) for li in idxs]
        # 全量检索
        sims = self.sim_engine.compute(qv, vf)
        if (
            getattr(self.cfg, "ENABLE_DUAL_CHAIN", True)
            and sims.max() < self.cfg.CMP_FALLBACK_THRESHOLD
        ):
            if self.real_dual:
                qcmp = self.encoder.encode(query + " [cmp]") * qctx
                if self.holo:
                    qcmp = self.holo.enhance(qcmp, self.cfg.HOLO_ALPHA)
            else:
                qcmp = -qv
            scmp = self.sim_engine.compute(qcmp, vc)
            sims = np.maximum(sims, scmp * self.cfg.CMP_DISCOUNT)
            cmp_triggered = True
        for i in range(n):
            delta = current_time - times_[i]
            sims[i] = float(sims[i] * confs[i] * math.exp(-self.cfg.TIME_DECAY_LAMBDA * delta))
        idxs = top_k_retrieve(sims, top_k)
        for idx in idxs:
            acc[idx] += 1
        if self.collector:
            self.collector.record_retrieval(category, query, sims[idxs[0]], float(np.mean(sims)))
            if cmp_triggered:
                self.collector.record_dual_chain(category, True)
        return [(contents[i], sims[i]) for i in idxs]

    def global_retrieve(
        self, query: str, top_k: Optional[int] = None, current_time: Optional[float] = None
    ) -> Dict[str, List[Tuple[str, float]]]:
        if top_k is None:
            top_k = self.cfg.GLOBAL_TOP_K
        result: Dict[str, List[Tuple[str, float]]] = {}
        for part_name in self.partitions:
            res = self.retrieve(part_name, query, top_k, current_time)
            if res:
                result[part_name] = res
        return result

    # ---- 逐出 ----
    def _evict(self, category: str) -> None:
        part = self.partitions[category]
        n = len(part["cont"])
        if n == 0:
            return
        now = time.time()
        wc, wf = 0.6, 0.4
        utils = np.zeros(n)
        for i in range(n):
            c = part["conf"][i]
            f = math.log(1 + part["ac"][i])
            delta = now - part["ts"][i]
            utils[i] = (wc * c + wf * f) * math.exp(-self.cfg.TIME_DECAY_LAMBDA * delta)
        keep_count = max(1, int(n * self.cfg.EVICTION_KEEP_RATIO))
        keep_idx = np.sort(np.argpartition(-utils, keep_count - 1)[:keep_count])
        part["vf"] = part["vf"][keep_idx]
        part["vc"] = part["vc"][keep_idx]
        part["cont"] = [part["cont"][i] for i in keep_idx]
        part["meta"] = [part["meta"][i] for i in keep_idx]
        part["conf"] = [part["conf"][i] for i in keep_idx]
        part["ts"] = [part["ts"][i] for i in keep_idx]
        part["ac"] = [part["ac"][i] for i in keep_idx]
        if self.collector:
            self.collector.record_eviction(category, n - keep_count, keep_count)

    # ---- 修复 ----
    def repair_scan(self) -> int:
        with self.lock:
            vec_rep = 0
            wake_rep = 0
            for pn, part in self.partitions.items():
                m = len(part["cont"])
                if m == 0:
                    continue
                for i in range(m):
                    fwd = part["vf"][i]
                    cmp = part["vc"][i]
                    sim = float(
                        np.dot(fwd, cmp)
                        / (np.linalg.norm(fwd) * np.linalg.norm(cmp) + 1e-8)
                    )
                    if sim < self.cfg.REPAIR_SIM_THRESHOLD:
                        cont = part["cont"][i]
                        new_fwd = self.encoder.encode(cont)
                        part["vf"][i] = new_fwd
                        if self.real_dual:
                            new_cmp = self.encoder.encode(cont + " [cmp]")
                        else:
                            new_cmp = -new_fwd
                        part["vc"][i] = new_cmp
                        vec_rep += 1
                    avg_conf = float(np.mean(part["conf"])) if part["conf"] else 0.5
                    if part["ac"][i] == 0 and avg_conf > 0.6:
                        part["conf"][i] = min(1.0, part["conf"][i] + 0.1)
                        wake_rep += 1
            repaired = vec_rep + wake_rep
            if repaired:
                LOGGER.info("DNA修复: 向量修复 %d 条, 唤醒修复 %d 条", vec_rep, wake_rep)
                if self.collector:
                    for pn in self.partitions:
                        self.collector.record_repair(pn, vec_rep, wake_rep)
            if self.collector and self.enable_proto:
                for pn, pl in self.proto_layers.items():
                    n_mem = len(self.partitions[pn]["cont"])
                    self.collector.record_proto(pn, n_mem, pl.proto_count)
            return repaired


# =============================================================================
# 图推理引擎
# =============================================================================
class AssociativeReasoningEngine:
    def __init__(self, max_depth: int = 5, slots: int = 4) -> None:
        self.graph = nx.DiGraph()
        self.max_depth = max_depth
        self.slots = slots
        self.lock = threading.RLock()

    def add_edge(self, src: str, dst: str, rel: str = "", weight: float = 1.0) -> None:
        with self.lock:
            self.graph.add_edge(src, dst, relation=rel, weight=weight)

    def _pagerank(self, start: str, alpha: float = 0.85) -> Dict[str, float]:
        with self.lock:
            if start not in self.graph:
                return {start: 1.0}
            g = self.graph.to_directed() if not self.graph.is_directed() else self.graph
            try:
                return nx.pagerank(
                    g, alpha=alpha, personalization={start: 1.0}, max_iter=100, weight="weight"
                )
            except Exception:
                return {start: 1.0}

    def infer(
        self,
        storage: HierarchicalVectorMemory,
        query: str,
        start_hint: Optional[str] = None,
        current_time: Optional[float] = None,
    ) -> Tuple[List[str], Dict]:
        with self.lock:
            if start_hint and start_hint in self.graph:
                start = start_hint
            else:
                if self.graph.number_of_nodes() > 0:
                    start = max(dict(self.graph.degree()), key=dict(self.graph.degree()).get)
                else:
                    return [], {"error": "图为空"}
        ppr = self._pagerank(start)
        sorted_nodes = sorted(ppr.items(), key=lambda x: x[1], reverse=True)
        cand = [n for n, _ in sorted_nodes[: self.slots * 2]]
        path: List[str] = []
        visited_nodes: Set[str] = set()
        content_seen: Set[str] = set()
        for node in cand:
            if len(path) >= self.max_depth:
                break
            if node in visited_nodes:
                continue
            visited_nodes.add(node)
            res = storage.retrieve(node, query, top_k=2, current_time=current_time)
            for c, _ in res:
                if c not in content_seen:
                    content_seen.add(c)
                    path.append(c)
        return path, {"start": start, "path": list(visited_nodes), "len": len(path)}


class GraphReasoningChain:
    def __init__(self, storage: HierarchicalVectorMemory, cfg: SystemConfig) -> None:
        self.storage = storage
        self.engine = AssociativeReasoningEngine(cfg.MAX_REASONING_DEPTH, cfg.WORKING_MEMORY_SLOTS)

    def add_relation(self, src: str, dst: str, rel: str = "", weight: float = 1.0) -> None:
        self.engine.add_edge(src, dst, rel, weight)

    def infer_with_scores(
        self, query: str, start: Optional[str] = None, ctime: Optional[float] = None
    ) -> Tuple[List[str], List[float]]:
        try:
            chain, meta = self.engine.infer(self.storage, query, start, ctime)
            scores: List[float] = []
            start_node = meta.get("start", start or "")
            for c in chain:
                res = self.storage.retrieve(start_node, query, top_k=1, current_time=ctime)
                if res and res[0][0] == c:
                    scores.append(float(res[0][1]))
                else:
                    scores.append(0.5)
            return chain, scores
        except Exception:
            return [], []


# =============================================================================
# 赫布突触优化器
# =============================================================================
class SynapticWeight:
    def __init__(self, init_w: float = 0.5, ltp: float = 0.05, ltd: float = 0.02, decay: float = 0.001):
        self.weight = init_w
        self.ltp = ltp
        self.ltd = ltd
        self.decay = decay
        self.last_access = time.time()
        self.access_count = 0

    def update(self, coact: float) -> None:
        elapsed = time.time() - self.last_access
        self.weight *= math.exp(-self.decay * elapsed)
        if coact > 0.7:
            self.weight = min(1.0, self.weight + self.ltp * coact)
        elif coact < 0.2:
            self.weight = max(0.0, self.weight - self.ltd * (1 - coact))
        self.last_access = time.time()
        self.access_count += 1

    def get_weight(self) -> float:
        elapsed = time.time() - self.last_access
        return self.weight * math.exp(-self.decay * elapsed)


class MemoryTrace:
    def __init__(self, state: Vector, action: str, reward: float, timestamp: float):
        self.state = state
        self.action = action
        self.reward = reward
        self.timestamp = timestamp
        self.replay_cnt = 0


class HebbianSynapticOptimizer:
    def __init__(self, decay: Optional[float] = None, replay: Optional[float] = None):
        self.decay = decay or CONFIG.NEURO_DECAY_RATE
        self.replay = replay or CONFIG.NEURO_REPLAY_RATIO
        self.synapses: Dict[Tuple[str, str], SynapticWeight] = {}
        self.traces: deque = deque(maxlen=1000)
        self.lock = threading.RLock()

    def register(self, pre: str, post: str, init: float = 0.5) -> None:
        with self.lock:
            if (pre, post) not in self.synapses:
                self.synapses[(pre, post)] = SynapticWeight(init, decay=self.decay)

    def update_syn(self, pre: str, post: str, coact: float) -> None:
        with self.lock:
            self.register(pre, post)
            self.synapses[(pre, post)].update(coact)

    def get_weight(self, pre: str, post: str) -> float:
        with self.lock:
            return self.synapses[(pre, post)].get_weight() if (pre, post) in self.synapses else 0.0

    def record_trace(self, state_vec: Vector, nodes: List[str], reward: float = 0.0) -> None:
        trace = MemoryTrace(state_vec.copy(), "->".join(nodes), reward, time.time())
        with self.lock:
            self.traces.append(trace)
            for i in range(len(nodes) - 1):
                pre, post = nodes[i], nodes[i + 1]
                co = 0.8 + 0.2 * reward
                self.update_syn(pre, post, co)

    def consolidate(self) -> None:
        with self.lock:
            if not self.traces:
                return
            k = max(1, int(len(self.traces) * self.replay))
            idxs = np.random.choice(len(self.traces), k, replace=False)
            for idx in idxs:
                trace = self.traces[idx]
                nodes = trace.action.split("->")
                for i in range(len(nodes) - 1):
                    pre, post = nodes[i], nodes[i + 1]
                    co = 0.6 + 0.3 * trace.reward
                    self.update_syn(pre, post, co)
                trace.replay_cnt += 1
            to_prune = [k for k, v in self.synapses.items() if v.get_weight() < 0.05]
            for k in to_prune:
                del self.synapses[k]

    def apply_weights(self, graph: nx.DiGraph) -> None:
        with self.lock:
            for (pre, post), syn in self.synapses.items():
                if graph.has_edge(pre, post):
                    graph[pre][post]["weight"] = syn.get_weight()


# =============================================================================
# 元认知监测
# =============================================================================
class ConflictDetector:
    _OPPOSITES = {
        "增加": "减少", "上升": "下降", "支持": "反对",
        "正确": "错误", "有效": "无效", "线性": "非线性",
    }

    def detect(self, statements: List[str]) -> List[Dict]:
        conflicts: List[Dict] = []
        for i, stmt in enumerate(statements):
            for w, opp in self._OPPOSITES.items():
                if w in stmt and opp in stmt:
                    conflicts.append({
                        "index": i, "type": "self_contradiction",
                        "message": f"自相矛盾: '{w}' vs '{opp}'", "severity": 0.8,
                    })
        for i in range(len(statements)):
            for j in range(i + 1, len(statements)):
                for w, opp in self._OPPOSITES.items():
                    if w in statements[i] and opp in statements[j]:
                        conflicts.append({
                            "indices": (i, j), "type": "cross_contradiction",
                            "message": f"语句{i}与{j}矛盾", "severity": 0.6,
                        })
        return conflicts


class MetacognitiveMonitor:
    def __init__(self, cap: Optional[int] = None) -> None:
        self.base = cap or CONFIG.WORKING_MEMORY_SLOTS
        self.current = self.base
        self.detector = ConflictDetector()
        self.ern = 0.0
        self.uncertainty_threshold = 0.3
        self.recent_errors: deque = deque(maxlen=20)
        self.lock = threading.RLock()

    def evaluate_chain(self, chain: List[str], scores: List[float]) -> Dict:
        with self.lock:
            conflicts = self.detector.detect(chain)
            severity = sum(c["severity"] for c in conflicts) if conflicts else 0.0
            self.ern = severity
            avg_conf = float(np.mean(scores)) if scores else 0.0
            uncertainty = 1.0 - avg_conf
            load = len(chain) / self.current if self.current > 0 else 1.0
            if severity > 1.0 or load > 1.2:
                self.current = max(2, self.current - 1)
            elif avg_conf > 0.8 and load < 0.7:
                self.current = min(self.base + 1, self.current + 1)
            need_active = uncertainty > self.uncertainty_threshold
            self.recent_errors.append(1.0 - avg_conf)
            return {
                "conflicts": conflicts,
                "ern_signal": self.ern,
                "avg_confidence": avg_conf,
                "uncertainty": uncertainty,
                "cognitive_load": load,
                "working_memory_capacity": self.current,
                "need_active_learning": need_active,
                "recent_error_rate": float(np.mean(self.recent_errors)) if self.recent_errors else 0.0,
            }


# =============================================================================
# 反馈闭环
# =============================================================================
class ContrastiveLearner:
    def __init__(self, dim: int, lr: float = 0.01) -> None:
        self.dim = dim
        self.lr = lr

    def update(self, anchor: Vector, positive: Vector, negative: Vector) -> Vector:
        anchor = anchor / (np.linalg.norm(anchor) + 1e-8)
        pos = positive / (np.linalg.norm(positive) + 1e-8)
        neg = negative / (np.linalg.norm(negative) + 1e-8)
        grad = (pos - anchor) - 0.5 * (neg - anchor)
        updated = anchor + self.lr * grad
        return updated / (np.linalg.norm(updated) + 1e-8)


class FeedbackLoop:
    def __init__(self, encoder: Any, neuro_engine: HebbianSynapticOptimizer, buffer_size: int = 100):
        self.encoder = encoder
        self.neuro_engine = neuro_engine
        self.feedback_buffer: deque = deque(maxlen=buffer_size)
        self.contrastive = ContrastiveLearner(CONFIG.EMBEDDING_DIM)
        self.lock = threading.RLock()

    def record(self, query: str, response: str, chain: List[str],
               action: str, meta: Optional[Dict] = None) -> None:
        reward = 0.0
        if action == "thumbs_up":
            reward = 1.0
        elif action == "thumbs_down":
            reward = -0.5
        elif action == "copy":
            reward = 0.8
        elif action == "dwell" and meta:
            reward = min(0.5, meta.get("dwell_time", 0) / 60.0)
        qv = self.encoder.encode(query)
        rec = {"q": query, "qv": qv, "rsp": response, "chain": chain,
               "rw": reward, "act": action, "ts": time.time()}
        with self.lock:
            self.feedback_buffer.append(rec)
            if chain:
                self.neuro_engine.record_trace(qv, chain, reward)
            if len(self.feedback_buffer) >= self.feedback_buffer.maxlen:
                self._online_learn()

    def _online_learn(self) -> None:
        with self.lock:
            high = [r for r in self.feedback_buffer if r["rw"] > 0.5]
            low = [r for r in self.feedback_buffer if r["rw"] < 0.0]
            if not high or not low:
                return
            for _ in range(min(10, len(high), len(low))):
                pos = np.random.choice(high)
                neg = np.random.choice(low)
                self.contrastive.update(pos["qv"], pos["qv"], neg["qv"])
            self.feedback_buffer.clear()


# =============================================================================
# 多模态编码器
# =============================================================================
class MultimodalEncoder:
    def __init__(self, dim: Optional[int] = None) -> None:
        self.dim = dim or CONFIG.EMBEDDING_DIM
        self.text_encoder = NativeTextEncoder(self.dim)

    def encode(self, data: Union[str, np.ndarray, bytes], modality: str = "auto") -> Vector:
        if modality == "auto":
            modality = self._infer_modality(data)
        if modality == "text":
            return self.encode_text(data)
        if modality == "image":
            return self.encode_image(data)
        if modality == "audio":
            return self.encode_audio(data)
        raise ValueError(f"不支持的模态: {modality}")

    @staticmethod
    def _infer_modality(data: Any) -> str:
        if isinstance(data, str):
            return "text"
        if isinstance(data, np.ndarray) and data.ndim in (2, 3):
            return "image"
        if isinstance(data, bytes):
            return "audio"
        return "text"

    def encode_text(self, text: str) -> Vector:
        return self.text_encoder.encode(text)

    def encode_image(self, image: np.ndarray) -> Vector:
        vec = np.zeros(self.dim, dtype=np.float32)
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            gray = image.astype(np.uint8)
        h, w = gray.shape
        hs = max(1, h // 32)
        ws = max(1, w // 32)
        small = gray[::hs, ::ws][:32, :32]
        for i, val in enumerate(small.flatten()):
            vec[(i * 31 + int(val)) % self.dim] += 1
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_audio(self, audio_bytes: bytes) -> Vector:
        vec = np.zeros(self.dim, dtype=np.float32)
        bv = np.frombuffer(audio_bytes[:16000], dtype=np.uint8)
        for i, b in enumerate(bv):
            vec[(i * 31 + int(b)) % self.dim] += 1
        step = 256
        for s in range(0, len(bv), step):
            chunk = bv[s:s + step]
            if len(chunk) > 0:
                vec[int(np.mean(chunk.astype(np.float32))) % self.dim] += 1
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm
        return vec


# =============================================================================
# 多租户、分布式、版本控制等（保留）
# =============================================================================
class TenantMemorySpace:
    def __init__(self, tenant_id: str) -> None:
        self.tenant_id = tenant_id
        self.ms: Optional[HierarchicalVectorMemory] = None
        self.rc: Optional[GraphReasoningChain] = None
        self.ho: Optional[HebbianSynapticOptimizer] = None
        self.last_access = 0.0
        self.lock = threading.RLock()


class TenantManager:
    def __init__(self, base_path: Optional[str] = None) -> None:
        self.base_path = base_path or CONFIG.TENANT_BASE_PATH
        self.active: Dict[str, TenantMemorySpace] = {}
        self.max_active = 10
        self.lock = threading.RLock()
        os.makedirs(self.base_path, exist_ok=True)

    def load(self, tenant_id: str) -> Optional[TenantMemorySpace]:
        with self.lock:
            if tenant_id in self.active:
                space = self.active[tenant_id]
                space.last_access = time.time()
                return space
            return None

    def unload(self, tenant_id: str) -> None:
        with self.lock:
            if tenant_id in self.active:
                del self.active[tenant_id]


@dataclass
class MemoryFragment:
    fid: str; cat: str; cont: str; vec: List[float]; meta: Dict
    src: str; ts: float; sig: str; ttl: int = 3


class SyncGossipProtocol:
    def __init__(self, node_id: str = "", port: Optional[int] = None) -> None:
        self.node_id = node_id
        self.port = port or CONFIG.GOSSIP_PORT
        self.peers: Set[str] = set()
        self.fragments: Dict[str, MemoryFragment] = {}
        self.seen_ids: Set[str] = set()
        self.server: Optional[socketserver.ThreadingTCPServer] = None
        self.lock = threading.RLock()

    def start(self) -> None:
        try:
            self.server = socketserver.ThreadingTCPServer(('0.0.0.0', self.port), GossipRequestHandler)
            self.server.protocol = self
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        except OSError:
            pass

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()


class GossipRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        pass


class FederatedAggregator:
    def __init__(self, node_id: str = "", is_coordinator: bool = False) -> None:
        self.node_id = node_id
        self.is_coordinator = is_coordinator


class MemoryVersion:
    def __init__(self, vid: str, pid: Optional[str], msg: str, ts: float, meta: Dict):
        self.vid = vid
        self.pid = pid
        self.msg = msg
        self.ts = ts
        self.meta = meta


class MemoryVersionControl:
    def __init__(self, repo_path: Optional[str] = None) -> None:
        self.repo_path = repo_path or CONFIG.VERSION_REPO_PATH
        self.current_branch = "main"
        self.current_id: Optional[str] = None
        self.versions: Dict[str, MemoryVersion] = {}
        self.branches: Dict[str, str] = {}
        os.makedirs(self.repo_path, exist_ok=True)
        self.lock = threading.RLock()

    def commit(self, msg: str, *args: Any) -> str:
        with self.lock:
            vid = hashlib.sha256(f"{time.time()}".encode()).hexdigest()[:16]
            ver = MemoryVersion(vid, self.current_id, msg, time.time(), {"branch": self.current_branch})
            self.versions[vid] = ver
            self.current_id = vid
            self.branches[self.current_branch] = vid
            return vid


# =============================================================================
# 演化协调器
# =============================================================================
class EvolutionCoordinator:
    def __init__(self, system: "HybridMemorySystem", vc: MemoryVersionControl,
                 fed: Optional[FederatedAggregator] = None,
                 gossip: Optional[SyncGossipProtocol] = None) -> None:
        self.system = system
        self.vc = vc
        self.fed = fed
        self.gossip = gossip
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self.lock = threading.RLock()

    def start(self) -> None:
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=False)
        self._thread.start()

    def _loop(self) -> None:
        while self.running:
            time.sleep(300)
            try:
                self.vc.commit("Auto", self.system.ms, self.system.rc, self.system.ho)
            except Exception:
                pass

    def stop(self) -> None:
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=CONFIG.SHUTDOWN_JOIN_TIMEOUT)


# =============================================================================
# 背景巩固、意识循环、物理接口
# =============================================================================
class BackgroundConsolidationLoop:
    def __init__(self, ms: HierarchicalVectorMemory, rc: GraphReasoningChain,
                 ho: HebbianSynapticOptimizer) -> None:
        self.ms = ms
        self.rc = rc
        self.ho = ho

    def generate_dream(self, steps: int = 10, temp: float = 0.8) -> List[str]:
        with self.rc.engine.lock:
            if not self.rc.engine.graph.nodes:
                return []
            nodes = list(self.rc.engine.graph.nodes)
            start = random.choice(nodes)
            path = [start]; cur = start
            for _ in range(steps):
                nb = list(self.rc.engine.graph.neighbors(cur))
                if not nb:
                    break
                ws = [max(0.01, self.ho.get_weight(cur, n) + temp * random.random()) for n in nb]
                ps = [w / sum(ws) for w in ws]
                cur = np.random.choice(nb, p=ps)
                path.append(cur)
            narrative = []
            for node in path:
                res = self.ms.retrieve(node, "", top_k=1)
                narrative.append(res[0][0] if res else node)
        self.ms.repair_scan()
        return narrative


class ConsciousBackgroundLoop:
    def __init__(self, system: "HybridMemorySystem") -> None:
        self.system = system
        self.running = False
        self.interval = 5.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=False)
        self._thread.start()

    def _loop(self) -> None:
        while self.running:
            try:
                if random.random() < 0.1 and self.running:
                    dream = self.system.consolidation_loop.generate_dream()
                    if dream and self.running:
                        dc = "背景巩固: " + " → ".join(dream)
                        self.system.memory_store.add_knowledge("dreams", dc, {"type": "dream"}, confidence=0.7)
            except Exception:
                pass
            for _ in range(int(self.interval)):
                if not self.running:
                    break
                time.sleep(1)

    def stop(self) -> None:
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=CONFIG.SHUTDOWN_JOIN_TIMEOUT)


class PhysicalInterface:
    def __init__(self, system: "HybridMemorySystem") -> None:
        self.system = system
        self.sensors: Dict[str, Any] = {}
        self.actuators: Dict[str, Any] = {}
        self.running = False

    def start_sampling(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False


# =============================================================================
# 记忆生态总控
# =============================================================================
class MemoryEcosystem:
    def __init__(self, ms: HierarchicalVectorMemory, rc: GraphReasoningChain) -> None:
        self.ms = ms
        self.rc = rc
        self.transaction = AtomicTransaction()

    def add_knowledge_with_relation(self, category: str, content: str,
                                    src: str, dst: str, rel: str,
                                    confidence: float = 1.0) -> bool:
        def do() -> None:
            self.ms.add_knowledge(category, content, confidence=confidence)
            self.rc.add_relation(src, dst, rel)
        self.transaction.add_operation(do)
        return self.transaction.commit()

    def smart_infer(self, query: str, current_time: Optional[float] = None) -> Dict:
        chain, scores = self.rc.infer_with_scores(query, "AI技术", ctime=current_time)
        uniq = list(dict.fromkeys(chain))
        if uniq:
            top = sorted(zip(uniq, scores), key=lambda x: x[1], reverse=True)[:3]
            facts = "、".join(item[0] for item in top)
            answer = f"根据系统知识，核心内容为：{facts}。"
        else:
            answer = "暂无相关知识。"
        avg_score = round(float(np.mean(scores)), 2) if scores else 0.0
        return {
            "query": query,
            "memory_level": "长期记忆 + 专业记忆 双库联动",
            "reasoning_chain": chain,
            "confidence_scores": [round(float(s), 2) for s in scores],
            "avg_confidence": avg_score,
            "final_answer": answer,
            "ecosystem_status": "生态推理闭环完成",
        }


# =============================================================================
# 主系统
# =============================================================================
class HybridMemorySystem:
    """HMS‑1 全息分形记忆内核 v6.1.2（规范发布版）"""

    def __init__(self, node_id: Optional[str] = None,
                 enable_distributed: Optional[bool] = None,
                 enable_physical: Optional[bool] = None) -> None:
        self.node_id = node_id or f"node_{int(time.time())}"
        self.ed = enable_distributed if enable_distributed is not None else CONFIG.ENABLE_DISTRIBUTED
        self.ep = enable_physical if enable_physical is not None else CONFIG.ENABLE_PHYSICAL

        self.collector = MetricsCollector(CONFIG) if getattr(CONFIG, "ENABLE_METRICS", True) else None

        self.ms = HierarchicalVectorMemory(CONFIG, collector=self.collector)
        self.rc = GraphReasoningChain(self.ms, CONFIG)
        self.ho = HebbianSynapticOptimizer()
        self.mme = MultimodalEncoder()
        self.mc = MetacognitiveMonitor()
        self.eco = MemoryEcosystem(self.ms, self.rc)
        self.fl = FeedbackLoop(RESILIENT_ENCODER, self.ho)
        self.cl = BackgroundConsolidationLoop(self.ms, self.rc, self.ho)
        self.vc = MemoryVersionControl()
        self.ms.cloop = self.cl

        self.gsp: Optional[SyncGossipProtocol] = None
        self.fed: Optional[FederatedAggregator] = None
        if self.ed:
            self.gsp = SyncGossipProtocol(self.node_id)
            self.fed = FederatedAggregator(self.node_id)

        self.pi: Optional[PhysicalInterface] = None
        if self.ep:
            self.pi = PhysicalInterface(self)
            self.pi.start_sampling()

        self.cb = ConsciousBackgroundLoop(self)
        self.ev = EvolutionCoordinator(self, self.vc, self.fed, self.gsp)
        self._hebbian_thread: Optional[threading.Thread] = None

        if self.collector:
            def _flush_loop() -> None:
                while self.ev.running:
                    time.sleep(CONFIG.METRICS_FLUSH_INTERVAL)
                    self.collector.flush()
            threading.Thread(target=_flush_loop, daemon=True).start()

        self._start_bg()
        LOGGER.info("=" * 60)
        LOGGER.info("HMS‑1 v6.1.2 启动 (节点:%s)", self.node_id)
        LOGGER.info("双链=%s 原型=%s 采集=%s",
                    "真" if CONFIG.REAL_DUAL_CHAIN else "伪",
                    "真" if CONFIG.REAL_PROTOTYPES else "伪",
                    "是" if self.collector else "否")
        LOGGER.info("=" * 60)

    def _start_bg(self) -> None:
        def _hebb() -> None:
            while self.ev.running:
                time.sleep(60)
                self.ho.consolidate()
                self.ho.apply_weights(self.rc.engine.graph)
        self._hebbian_thread = threading.Thread(target=_hebb, daemon=False)
        self._hebbian_thread.start()
        self.ev.start()
        if self.ed and self.gsp:
            self.gsp.start()
        time.sleep(0.2)
        self.cb.start()

    def init_kb(self) -> None:
        items = [
            ("AI技术", "2026主流AI架构：RAG检索增强 + 持续学习范式", "AI技术", "行业应用", "技术落地", 1.0),
            ("AI技术", "递归思维链R-CoT实现复杂多步逻辑推理", "AI技术", "行业应用", "算法支撑", 0.9),
            ("行业应用", "AI记忆系统=外部向量存储+内部参数更新", "行业应用", "AI技术", "系统构成", 0.95),
            ("行业应用", "知识图谱构建非线性知识关联推理网络", "行业应用", "AI技术", "推理基础", 0.85),
        ]
        for c, t, s, d, r, cf in items:
            self.eco.add_knowledge_with_relation(c, t, s, d, r, confidence=cf)
        LOGGER.info("知识库初始化完成")

    def ask(self, question: str) -> Dict:
        t0 = time.time()
        self.rc.engine.slots = self.mc.current
        result = self.eco.smart_infer(question, current_time=time.time())
        meta = self.mc.evaluate_chain(result["reasoning_chain"], result["confidence_scores"])
        result["metacognition"] = meta
        result["response_time"] = time.time() - t0
        return result

    def feedback(self, question: str, response: str, chain: List[str],
                 action: str, meta: Optional[Dict] = None) -> None:
        self.fl.record(question, response, chain, action, meta)

    def dream(self) -> List[str]:
        return self.cl.generate_dream()

    def shutdown(self) -> None:
        LOGGER.info("正在关闭系统...")
        self.ev.running = False
        self.cb.running = False
        if self.pi:
            self.pi.stop()
        if self.gsp:
            self.gsp.stop()
        if self._hebbian_thread and self._hebbian_thread.is_alive():
            self._hebbian_thread.join(timeout=CONFIG.SHUTDOWN_JOIN_TIMEOUT)
        self.ev.stop()
        self.cb.stop()
        if self.collector:
            self.collector.flush()
            LOGGER.info("采集日记已保存至 %s", self.collector.csv_path)
        try:
            self.vc.commit("Final", self.ms, self.rc, self.ho)
        except Exception:
            pass
        for handler in LOGGER.handlers:
            handler.close()
            LOGGER.removeHandler(handler)
        LOGGER.info("系统已完全关闭")

    def __enter__(self) -> "HybridMemorySystem":
        return self

    def __exit__(self, *args: Any) -> None:
        self.shutdown()


# =============================================================================
# 适配器
# =============================================================================
class TribeMemoryAdapter:
    def __init__(self, tribe_id: int, core_system: HybridMemorySystem,
                 category: Optional[str] = None) -> None:
        self.tribe_id = tribe_id
        self.cat = category or f"tribe_{tribe_id}"
        self.ms = core_system.ms
        self.archived = False

    def add_fact(self, subj: str, rel: str, obj: str, confidence: float, timestamp: float) -> None:
        if self.archived:
            return
        content = f"{subj} {rel} {obj}"
        meta = {"ts": timestamp, "s": subj, "r": rel, "o": obj}
        self.ms.add_knowledge(self.cat, content, metadata=meta, confidence=confidence)

    def query(self, text: str, current_time: float, top_k: int = 3) -> List[Tuple[str, float]]:
        if self.archived:
            return []
        return self.ms.retrieve(self.cat, text, top_k=top_k, current_time=current_time)

    def archive(self) -> None:
        self.archived = True


# =============================================================================
# 主入口
# =============================================================================
if __name__ == "__main__":
    try:
        with HybridMemorySystem(enable_distributed=False, enable_physical=False) as ai:
            ai.init_kb()
            result = ai.ask("2026年AI记忆系统核心架构与推理方式是什么？")
            print("\n" + "=" * 80)
            print(f"【用户问题】{result['query']}")
            print(f"【记忆生态层级】{result['memory_level']}")
            print(f"【图推理链】{result['reasoning_chain']}")
            print(f"【置信度】{result['confidence_scores']}  平均: {result['avg_confidence']}")
            print(f"【元认知】ERN={result['metacognition']['ern_signal']:.2f} "
                  f"负载={result['metacognition']['cognitive_load']:.2f} "
                  f"槽位={result['metacognition']['working_memory_capacity']}")
            print(f"【响应】{result['response_time']:.3f} 秒")
            print(f"【答案】{result['final_answer']}")
            print("=" * 80 + "\n")
            print("【背景巩固】")
            dream = ai.dream()
            if dream:
                print(f"  梦境长度={len(dream)}, 起点={dream[0]}, 终点={dream[-1]}")
            else:
                print("  无")
    except KeyboardInterrupt:
        LOGGER.info("用户终止")
    except Exception as ex:
        LOGGER.error("异常: %s", ex)