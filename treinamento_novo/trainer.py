"""Pipeline de transfer learning e publicação dos melhores pesos."""

import shutil
from pathlib import Path

import yaml


def validate_dataset(data_yaml: str | Path) -> Path:
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.exists():
        raise RuntimeError(f"Dataset inexistente: {yaml_path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    root = Path(data.get("path", yaml_path.parent)).expanduser()
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    names = data.get("names", {})
    if isinstance(names, dict):
        class_ids = {int(key): str(value) for key, value in names.items()}
    else:
        class_ids = {index: str(value) for index, value in enumerate(names)}
    if not class_ids:
        raise RuntimeError("O dataset não possui classes cadastradas em 'names'.")

    observed_by_split: dict[str, set[int]] = {}
    samples_by_split: dict[str, dict[int, int]] = {}
    for split in ("train", "val"):
        images_dir = root / str(data.get(split, f"images/{split}"))
        labels_dir = root / "labels" / split
        images = [path for path in images_dir.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}] if images_dir.exists() else []
        labels = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        if not images or not labels:
            raise RuntimeError(
                f"Conjunto '{split}' vazio: capture pelo menos cinco amostras anotadas antes do fine-tuning."
            )
        observed: set[int] = set()
        sample_counts: dict[int, int] = {}
        for label_path in labels:
            classes_in_file: set[int] = set()
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if fields:
                    try:
                        class_id = int(fields[0])
                        observed.add(class_id)
                        classes_in_file.add(class_id)
                    except ValueError as exc:
                        raise RuntimeError(f"Classe inválida em {label_path}: {fields[0]}") from exc
            for class_id in classes_in_file:
                sample_counts[class_id] = sample_counts.get(class_id, 0) + 1
        observed_by_split[split] = observed
        samples_by_split[split] = sample_counts

    for class_id, class_name in class_ids.items():
        missing = [split for split, observed in observed_by_split.items() if class_id not in observed]
        if missing:
            raise RuntimeError(
                f"A classe {class_id} ({class_name}) não possui anotação em: {', '.join(missing)}. "
                "Capture pelo menos cinco amostras por classe."
            )
        train_count = samples_by_split["train"].get(class_id, 0)
        val_count = samples_by_split["val"].get(class_id, 0)
        if train_count < 4 or val_count < 1:
            raise RuntimeError(
                f"A classe {class_id} ({class_name}) possui {train_count} amostras em train e "
                f"{val_count} em val; mínimo: 4 em train e 1 em val."
            )
    return yaml_path


def validate_segmentation_dataset(data_yaml: str | Path) -> Path:
    """Valida presença de polígonos por instância no formato YOLO Segment."""
    yaml_path = validate_dataset(data_yaml)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    root = Path(data.get("path", yaml_path.parent)).expanduser()
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    for split in ("train", "val"):
        for label_path in (root / "labels" / split).glob("*.txt"):
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8-sig").splitlines(), start=1
            ):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) < 7 or len(fields) % 2 == 0:
                    raise RuntimeError(
                        f"Anotação sem polígono em {label_path.name}:{line_number}. "
                        "O treino de segmentação exige ao menos três pontos por saco."
                    )
    return yaml_path


def train_model(
    data_yaml: str | Path = "dataset/data.yaml",
    epochs: int = 50,
    base_model: str | Path = "yolov8n.pt",
    image_size: int = 640,
    output_model: str | Path = "models/custom_best.pt",
) -> Path:
    """Treina YOLOv8 e copia ``best.pt`` para o local estável do projeto."""
    if epochs < 1:
        raise ValueError("epochs deve ser maior que zero.")
    yaml_path = validate_dataset(data_yaml)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics não instalado. Execute pip install -r requirements.txt") from exc

    project_dir = Path("training_runs").resolve()
    result = YOLO(str(base_model)).train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=image_size,
        project=str(project_dir),
        name="custom",
        exist_ok=True,
    )
    save_dir = Path(getattr(result, "save_dir", project_dir / "custom"))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        fallback = project_dir / "custom" / "weights" / "best.pt"
        best_weights = fallback if fallback.exists() else best_weights
    if not best_weights.exists():
        raise RuntimeError(f"Treino terminou, mas best.pt não foi encontrado em {save_dir}.")

    destination = Path(output_model).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, destination)
    return destination


def train_segmentation_model(
    data_yaml: str | Path = "dataset/data.yaml",
    epochs: int = 50,
    base_model: str | Path = "yolov8n-seg.pt",
    image_size: int = 640,
    output_model: str | Path = "models/custom_seg_best.pt",
) -> Path:
    """Treina segmentação de instâncias e publica os melhores pesos."""
    if epochs < 1:
        raise ValueError("epochs deve ser maior que zero.")
    yaml_path = validate_segmentation_dataset(data_yaml)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics não instalado. Execute pip install -r requirements.txt") from exc

    project_dir = Path("training_runs").resolve()
    result = YOLO(str(base_model)).train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=image_size,
        project=str(project_dir),
        name="custom_seg",
        exist_ok=True,
    )
    save_dir = Path(getattr(result, "save_dir", project_dir / "custom_seg"))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise RuntimeError(f"Treino terminou, mas best.pt não foi encontrado em {save_dir}.")
    destination = Path(output_model).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, destination)
    return destination
