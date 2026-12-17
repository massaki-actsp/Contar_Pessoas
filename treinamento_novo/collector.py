"""Coleta de imagens e anotações YOLO pela webcam."""

from pathlib import Path
import re
from typing import Any

import cv2
import yaml


class WebcamCollector:
    """Captura frames, seleciona ROI e mantém um dataset YOLO válido."""

    def __init__(self, class_name: str, camera: int = 0, dataset_dir: str | Path = "dataset") -> None:
        if not class_name.strip():
            raise ValueError("O nome da classe não pode ser vazio.")
        self.class_name = class_name.strip()
        self.camera = camera
        self.dataset_dir = Path(dataset_dir).resolve()
        self.yaml_path = self.dataset_dir / "data.yaml"
        self.class_names = self._load_names()
        if self.class_name not in self.class_names:
            self.class_names.append(self.class_name)
        self.class_id = self.class_names.index(self.class_name)
        self._prepare_dirs()
        self._write_yaml()
        self.selected_roi: tuple[int, int, int, int] | None = None
        self.saved_count = self._count_images()

    def _prepare_dirs(self) -> None:
        for split in ("train", "val"):
            (self.dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _load_names(self) -> list[str]:
        if not self.yaml_path.exists():
            return []
        try:
            data = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8")) or {}
            names = data.get("names", [])
            if isinstance(names, dict):
                return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
            return [str(name) for name in names]
        except (OSError, yaml.YAMLError, ValueError) as exc:
            raise RuntimeError(f"data.yaml inválido: {exc}") from exc

    def _write_yaml(self) -> None:
        data: dict[str, Any] = {
            "path": self.dataset_dir.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "names": {index: name for index, name in enumerate(self.class_names)},
        }
        self.yaml_path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    def _count_images(self) -> int:
        prefix = self._safe_class_name() + "_"
        return sum(
            1
            for path in (self.dataset_dir / "images").rglob("*.jpg")
            if path.stem.startswith(prefix)
        )

    def _safe_class_name(self) -> str:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", self.class_name).strip("_") or "classe"

    def _auto_roi(self, frame) -> tuple[int, int, int, int] | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [contour for contour in contours if cv2.contourArea(contour) > frame.shape[0] * frame.shape[1] * 0.01]
        if not valid:
            return None
        return tuple(map(int, cv2.boundingRect(max(valid, key=cv2.contourArea))))

    def save_sample(self, frame) -> tuple[Path, Path]:
        if self.selected_roi is None:
            raise ValueError("Selecione uma caixa antes de salvar.")
        x, y, width, height = self.selected_roi
        frame_height, frame_width = frame.shape[:2]
        if width <= 2 or height <= 2:
            raise ValueError("A caixa selecionada é pequena ou inválida.")
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        width = min(width, frame_width - x)
        height = min(height, frame_height - y)

        # Cada quinta amostra vai para validação: divisão reproduzível 80/20.
        split = "val" if (self.saved_count + 1) % 5 == 0 else "train"
        safe_name = self._safe_class_name()
        stem = f"{safe_name}_{self.saved_count + 1:06d}"
        image_path = self.dataset_dir / "images" / split / f"{stem}.jpg"
        label_path = self.dataset_dir / "labels" / split / f"{stem}.txt"
        x1, y1 = x / frame_width, y / frame_height
        x2, y2 = (x + width) / frame_width, (y + height) / frame_height
        if not cv2.imwrite(str(image_path), frame):
            raise RuntimeError(f"Falha ao salvar imagem: {image_path}")
        label_path.write_text(
            f"{self.class_id} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} "
            f"{x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}\n",
            encoding="utf-8",
        )
        self.saved_count += 1
        return image_path, label_path

    def run_action(self, allow_next: bool = False) -> str:
        """Executa a coleta e retorna ``next``, ``train`` ou ``quit``.

        ``allow_next`` habilita a tecla ``n`` usada pelo fluxo multiclasse para
        avançar ao próximo produto sem iniciar o treinamento prematuramente.
        """
        capture = cv2.VideoCapture(self.camera)
        if not capture.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera {self.camera}.")
        action = "quit"
        window = "Coleta YOLO - estoque"
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("A webcam parou de fornecer frames.")
                preview = frame.copy()
                if self.selected_roi:
                    x, y, width, height = self.selected_roi
                    cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 255, 0), 2)
                lines = [
                    f"Classe {self.class_id}: {self.class_name} | Amostras: {self.saved_count}",
                    "s=selecionar ROI  a=auto-sugestao  c/ESPACO=salvar",
                    (
                        "r=limpar ROI  n=proxima classe  q/ESC=sair"
                        if allow_next
                        else "r=limpar ROI  t=treinar  q/ESC=sair"
                    ),
                ]
                for index, text in enumerate(lines):
                    cv2.putText(preview, text, (12, 28 + index * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
                cv2.imshow(window, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    roi = cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False)
                    self.selected_roi = tuple(map(int, roi)) if roi[2] > 0 and roi[3] > 0 else None
                elif key == ord("a"):
                    self.selected_roi = self._auto_roi(frame)
                    print("Auto-sugestão criada." if self.selected_roi else "Nenhuma região sugerida.")
                elif key in (ord("c"), 32):
                    try:
                        image_path, _ = self.save_sample(frame)
                        print(f"Amostra salva: {image_path}")
                    except ValueError as exc:
                        print(f"Aviso: {exc}")
                elif key == ord("r"):
                    self.selected_roi = None
                elif key == ord("n") and allow_next:
                    action = "next"
                    break
                elif key == ord("t"):
                    if allow_next:
                        print("Ainda existem classes pendentes. Pressione 'n' para continuar.")
                    else:
                        action = "train"
                        break
                elif key in (ord("q"), 27):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()
        return action

    def run(self) -> bool:
        """Mantém compatibilidade com a coleta de uma única classe."""
        return self.run_action(allow_next=False) == "train"
