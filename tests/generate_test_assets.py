"""Gera imagens e vídeo determinísticos para testes manuais do modo OpenCV."""

from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_DIR / "test_assets"
WIDTH = 640
HEIGHT = 480
FPS = 30.0
LINE_Y = HEIGHT // 2


def background() -> np.ndarray:
    """Cria um cenário fixo com textura leve para estabilizar o MOG2."""
    frame = np.full((HEIGHT, WIDTH, 3), (42, 46, 52), dtype=np.uint8)
    for x in range(0, WIDTH, 40):
        cv2.line(frame, (x, 0), (x, HEIGHT), (45, 49, 55), 1)
    for y in range(0, HEIGHT, 40):
        cv2.line(frame, (0, y), (WIDTH, y), (45, 49, 55), 1)
    cv2.line(frame, (0, LINE_Y), (WIDTH, LINE_Y), (0, 210, 210), 2)
    cv2.putText(
        frame,
        "LINHA DE TESTE",
        (12, LINE_Y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 210, 210),
        2,
        cv2.LINE_AA,
    )
    return frame


def draw_test_object(frame: np.ndarray, center_x: int, center_y: int, color: tuple[int, int, int]) -> None:
    """Desenha uma silhueta grande o bastante para superar ``--area-min 600``."""
    cv2.circle(frame, (center_x, center_y - 38), 18, color, -1, cv2.LINE_AA)
    cv2.rectangle(
        frame,
        (center_x - 24, center_y - 20),
        (center_x + 24, center_y + 48),
        color,
        -1,
    )
    cv2.line(frame, (center_x - 12, center_y + 48), (center_x - 18, center_y + 78), color, 10)
    cv2.line(frame, (center_x + 12, center_y + 48), (center_x + 18, center_y + 78), color, 10)


def moving_frame(center_x: int, center_y: int, color: tuple[int, int, int]) -> np.ndarray:
    frame = background()
    draw_test_object(frame, center_x, center_y, color)
    return frame


def interpolate(start: int, end: int, index: int, count: int) -> int:
    fraction = index / max(1, count - 1)
    return round(start + (end - start) * fraction)


def generate() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    video_path = ASSETS_DIR / "cruzamento_sintetico.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Não foi possível criar {video_path}")

    # O fundo inicial permite que o MOG2 aprenda o cenário antes do movimento.
    for _ in range(45):
        writer.write(background())

    entry_frames = 100
    for index in range(entry_frames):
        y = interpolate(70, 395, index, entry_frames)
        writer.write(moving_frame(210, y, (70, 210, 90)))

    for _ in range(30):
        writer.write(background())

    exit_frames = 100
    for index in range(exit_frames):
        y = interpolate(395, 70, index, exit_frames)
        writer.write(moving_frame(430, y, (220, 120, 55)))

    for _ in range(30):
        writer.write(background())
    writer.release()

    start = moving_frame(210, 90, (70, 210, 90))
    end = moving_frame(430, 390, (220, 120, 55))
    cv2.imwrite(str(ASSETS_DIR / "opencv_cenario_entrada.png"), start)
    cv2.imwrite(str(ASSETS_DIR / "opencv_cenario_saida.png"), end)

    people_image = cv2.imread(str(ASSETS_DIR / "pessoas_ultralytics.jpg"))
    if people_image is not None:
        # Anima uma imagem real para permitir teste de rastreamento/contagem YOLO.
        resized_people = cv2.resize(people_image, (360, HEIGHT), interpolation=cv2.INTER_AREA)
        yolo_video = ASSETS_DIR / "pessoas_movimento_yolo.mp4"
        yolo_writer = cv2.VideoWriter(
            str(yolo_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (WIDTH, HEIGHT),
        )
        if not yolo_writer.isOpened():
            raise RuntimeError(f"Não foi possível criar {yolo_video}")

        def translated_people(offset_y: int) -> np.ndarray:
            canvas = np.full((HEIGHT, WIDTH, 3), (30, 30, 30), dtype=np.uint8)
            source_y1 = max(0, -offset_y)
            source_y2 = min(HEIGHT, HEIGHT - offset_y)
            target_y1 = max(0, offset_y)
            target_y2 = target_y1 + max(0, source_y2 - source_y1)
            if source_y2 > source_y1:
                canvas[target_y1:target_y2, 140:500] = resized_people[source_y1:source_y2]
            return canvas

        for _ in range(30):
            yolo_writer.write(translated_people(-120))
        movement_frames = 150
        for index in range(movement_frames):
            offset = interpolate(-120, 90, index, movement_frames)
            yolo_writer.write(translated_people(offset))
        for _ in range(30):
            yolo_writer.write(translated_people(90))
        yolo_writer.release()
        print(f"Criado: {yolo_video}")

    print(f"Criado: {video_path}")
    print(f"Criado: {ASSETS_DIR / 'opencv_cenario_entrada.png'}")
    print(f"Criado: {ASSETS_DIR / 'opencv_cenario_saida.png'}")


if __name__ == "__main__":
    generate()
