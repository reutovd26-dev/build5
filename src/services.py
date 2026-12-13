"""Реестр сервис-специфичных моделей (F-MSV-01).

Мультисервисная архитектура хранит отдельную модель на каждый сервис:

    models/
        default/                 # fallback-модель (F-MSV-02)
            model.pt             # PyTorch-чекпоинт
            model_meta.json      # метаданные чекпоинта
            model.onnx           # ONNX для лёгкого режима
            model_onnx.json      # метаданные ONNX
        checkout/
            model.pt ...
        payments/
            model.onnx ...
        history/                 # история версий (F-RET-05), не сервис

Модуль — чистый слой хранения: пути, проверка имён, перечисление сервисов.
Он не зависит от PyTorch/Flask и используется CLI обучения (F-MSV-05),
REST API (F-MSV-03) и селектором сервиса в дашборде (F-MSV-04).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SERVICE = "default"

# Имя сервиса = имя каталога: безопасное для файловой системы, без путей.
_SERVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# Каталоги внутри models/, которые не являются сервисами.
RESERVED_DIRS = frozenset({"history"})

CHECKPOINT_NAME = "model.pt"
ONNX_NAME = "model.onnx"
ONNX_META_NAME = "model_onnx.json"


def normalize_service(name: str | None) -> str:
    """Нормализует имя сервиса; пустое/None → ``default``.

    Бросает ``ValueError`` на именах, опасных для файловой системы
    (разделители путей, ``..``, скрытые каталоги, зарезервированные имена),
    чтобы параметр ``service`` из API не мог выйти за пределы models/.
    """
    if name is None:
        return DEFAULT_SERVICE
    value = str(name).strip()
    if not value:
        return DEFAULT_SERVICE
    if value.lower() in RESERVED_DIRS:
        raise ValueError(f"Имя сервиса зарезервировано: {value!r}")
    if not _SERVICE_RE.match(value):
        raise ValueError(
            f"Недопустимое имя сервиса {value!r}: разрешены буквы, цифры, "
            " '_', '-', '.' (до 64 символов, без разделителей путей)"
        )
    return value


@dataclass(frozen=True)
class ServicePaths:
    """Пути файлов модели одного сервиса внутри models/{service}/."""

    service: str
    dir: Path
    checkpoint: Path
    checkpoint_meta: Path
    onnx: Path
    onnx_meta: Path

    @property
    def has_checkpoint(self) -> bool:
        return self.checkpoint.exists()

    @property
    def has_onnx(self) -> bool:
        return self.onnx.exists()

    def exists(self) -> bool:
        """Есть ли у сервиса хотя бы одна модель (ONNX или PyTorch)."""
        return self.has_checkpoint or self.has_onnx

    def as_dict(self) -> dict:
        return {
            "service": self.service,
            "dir": str(self.dir),
            "has_checkpoint": self.has_checkpoint,
            "has_onnx": self.has_onnx,
        }


def service_paths(model_dir: str | Path, service: str | None) -> ServicePaths:
    """Пути модели сервиса: ``models/{service}/model.onnx`` и сопутствующие файлы."""
    name = normalize_service(service)
    directory = Path(model_dir) / name
    checkpoint = directory / CHECKPOINT_NAME
    return ServicePaths(
        service=name,
        dir=directory,
        checkpoint=checkpoint,
        checkpoint_meta=checkpoint.with_name(checkpoint.stem + "_meta.json"),
        onnx=directory / ONNX_NAME,
        onnx_meta=directory / ONNX_META_NAME,
    )


def ensure_service_dir(model_dir: str | Path, service: str | None) -> ServicePaths:
    """Создаёт каталог сервиса (если нужно) и возвращает его пути."""
    paths = service_paths(model_dir, service)
    paths.dir.mkdir(parents=True, exist_ok=True)
    return paths


def has_service_model(model_dir: str | Path, service: str | None) -> bool:
    """Есть ли у сервиса собственная модель (ONNX или чекпоинт)."""
    return service_paths(model_dir, service).exists()


def list_services(model_dir: str | Path) -> list[dict]:
    """Сервисы с моделями: ``default`` первым, остальные по алфавиту.

    Каталоги без моделей и зарезервированные (``history``) не попадают
    в список. Возвращает словари ``ServicePaths.as_dict()``.
    """
    root = Path(model_dir)
    if not root.is_dir():
        return []
    found: list[ServicePaths] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in RESERVED_DIRS or child.name.startswith("."):
            continue
        try:
            name = normalize_service(child.name)
        except ValueError:
            continue
        paths = service_paths(root, name)
        if paths.exists():
            found.append(paths)
    found.sort(key=lambda p: (p.service != DEFAULT_SERVICE, p.service))
    return [paths.as_dict() for paths in found]
