"""CLI de detecção e contagem dos objetos visíveis no quadro atual."""

import argparse
import sys
from pathlib import Path

WINDOW_NAME = "Contagem em tempo real - q para sair"
CAMERA_SELECTOR_NAME = "Webcam (0-3)"
CONFIDENCE_SELECTOR_NAME = "Confianca minima (%)"
CAMERA_LABELS = (
    "Nativa",
    "Externa",
    "Smartphone traseira",
    "Smartphone frontal",
)


def parse_source(value: str) -> int | str:
    """Converte somente números puros em índices de câmera."""
    return int(value) if value.isdigit() else value


def prepare_camera_indices(source: int, configured: list[int]) -> tuple[list[int], int]:
    """Relaciona a câmera inicial às quatro opções exibidas no seletor."""
    indices = list(configured)
    if len(indices) != len(CAMERA_LABELS):
        raise ValueError("São necessários quatro índices de câmera.")
    if source in indices:
        return indices, indices.index(source)
    indices[0] = source
    return indices, 0


def camera_description(option: int, indices: list[int]) -> str:
    """Retorna o nome amigável e o índice OpenCV da câmera selecionada."""
    return f"Webcam: {option} - {CAMERA_LABELS[option]} (indice {indices[option]})"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Contagem de pessoas/objetos em vídeo.")
    parser.add_argument("--video", default="0", help="Arquivo, RTSP ou índice da câmera (padrão: 0).")
    parser.add_argument("--modo", choices=("yolo", "opencv"), default="yolo")
    parser.add_argument("--modelo", default="yolov8n-seg.pt", help="Pesos YOLO Segment .pt.")
    parser.add_argument("--classes", type=int, nargs="+", default=[0], help="IDs das classes YOLO.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confiança mínima do YOLO.")
    parser.add_argument("--area-min", type=int, default=1200, help="Área mínima no modo OpenCV.")
    parser.add_argument("--camera-width", type=int, default=1920, help="Largura solicitada à webcam.")
    parser.add_argument("--camera-height", type=int, default=1080, help="Altura solicitada à webcam.")
    parser.add_argument(
        "--camera-indices",
        type=int,
        nargs=4,
        default=[0, 1, 2, 3],
        metavar=("NATIVA", "EXTERNA", "TRASEIRA", "FRONTAL"),
        help="Índices OpenCV associados às quatro opções do seletor.",
    )
    parser.add_argument(
        "--salvar-saida",
        nargs="?",
        const="saida_processada.mp4",
        default=None,
        metavar="ARQUIVO",
        help="Salva MP4; caminho é opcional.",
    )
    parser.add_argument(
        "--servidor-mobile",
        action="store_true",
        help="Inicia a interface HTTPS para um smartphone na mesma rede.",
    )
    parser.add_argument(
        "--porta",
        type=int,
        default=5000,
        help="Porta da interface móvel (padrão: 5000).",
    )
    return parser


def draw_overlay(
    frame,
    detections,
    selected_camera: str | None = None,
    status_message: str | None = None,
    alerts=None,
    roi=None,
    pile_analysis=None,
    confidence: float | None = None,
    validation=None,
) -> None:
    import cv2
    import numpy as np

    assignments = (pile_analysis or {}).get("assignments", {})
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection.bbox
        center = detection.centroid
        if detection.mask and len(detection.mask) >= 3:
            polygon = np.asarray(detection.mask, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [polygon], True, (60, 220, 60), 2)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 220, 60), 2)
        cv2.circle(frame, center, 4, (0, 0, 255), -1)
        track_label = f" ID:{detection.track_id}" if detection.track_id is not None else ""
        location = assignments.get(index, {})
        pile_label = f" P{location.get('pile_id')} C{location.get('layer')}" if location else ""
        label = f"{detection.class_name}{track_label}{pile_label} {detection.confidence:.2f}"
        cv2.putText(frame, label, (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 2)
    for pile in (pile_analysis or {}).get("piles", []):
        x1, y1, x2, y2 = pile["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 40), 2)
        cv2.putText(
            frame,
            f"Pilha {pile['id']}: {pile['total_count']} sacos / {pile['layer_count']} camadas",
            (x1, min(frame.shape[0] - 8, y2 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 180, 40),
            2,
        )
    cv2.putText(
        frame,
        f"Contagem Total: {len(detections)}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Pilhas: {(pile_analysis or {}).get('pile_count', 0)} | Altura maxima: {(pile_analysis or {}).get('max_layers', 0)} camadas",
        (15, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 220, 255),
        2,
    )
    if selected_camera:
        cv2.putText(
            frame,
            selected_camera,
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (100, 230, 255),
            2,
        )
    if confidence is not None:
        cv2.putText(
            frame,
            f"Confianca minima: {confidence:.0%}",
            (15, 132),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (100, 230, 255),
            2,
        )
    if validation is not None:
        cv2.putText(frame, f"Validador: {validation['raw_count']} brutas / {validation['rejected_count']} descartadas",
                    (15, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 230, 255), 2)
    if status_message:
        cv2.putText(
            frame,
            status_message,
            (15, 164),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 80, 255),
            2,
        )
    if roi:
        height, width = frame.shape[:2]
        x1, y1 = int(roi["x"] * width), int(roi["y"] * height)
        x2 = int((roi["x"] + roi["width"]) * width)
        y2 = int((roi["y"] + roi["height"]) * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 3)
    if alerts:
        message = " | ".join(alert["message"] for alert in alerts)
        height, width = frame.shape[:2]
        cv2.rectangle(frame, (0, height - 58), (width, height), (0, 0, 190), -1)
        cv2.putText(frame, message, (15, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)


def run(args: argparse.Namespace) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV não está instalado. Execute: pip install -r requirements.txt"
        ) from exc

    from detectors.opencv_tracker import OpenCVTracker
    from detectors.yolo_segmentation import YOLOSegmentationTracker
    from monitoring_config import MonitoringConfig
    from instance_validator import validate_instances
    from pile_analyzer import PileAnalyzer
    from alert_stabilizer import AlertStabilizer

    if not 0.0 < args.conf <= 1.0:
        raise ValueError("--conf deve estar no intervalo (0, 1].")

    source = parse_source(args.video)
    camera_mode = isinstance(source, int)
    camera_indices: list[int] = []
    active_camera_option = 0
    if camera_mode:
        camera_indices, active_camera_option = prepare_camera_indices(
            source, args.camera_indices
        )
    capture = cv2.VideoCapture(source)
    if camera_mode:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    if not capture.isOpened():
        raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {args.video}")

    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("A fonte foi aberta, mas não forneceu frames.")

    height, width = frame.shape[:2]
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or fps > 240:
        fps = 30.0
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    def create_detector():
        return (
            YOLOSegmentationTracker(args.modelo, args.classes, args.conf)
            if args.modo == "yolo"
            else OpenCVTracker(min_area=args.area_min)
        )

    detector = create_detector()
    monitoring = MonitoringConfig(Path(__file__).resolve().parent / "config" / "monitoring.json")
    pile_analyzer = PileAnalyzer()
    stabilizer = AlertStabilizer()
    if camera_mode:
        cv2.createTrackbar(
            CAMERA_SELECTOR_NAME,
            WINDOW_NAME,
            active_camera_option,
            len(CAMERA_LABELS) - 1,
            lambda _position: None,
        )
    if args.modo == "yolo":
        cv2.createTrackbar(
            CONFIDENCE_SELECTOR_NAME,
            WINDOW_NAME,
            max(1, round(args.conf * 100)),
            100,
            lambda _position: None,
        )

    writer = None
    if args.salvar_saida:
        output = Path(args.salvar_saida)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Não foi possível criar o vídeo: {output}")

    current_count = 0
    camera_status: str | None = None
    camera_status_frames = 0
    try:
        while ok:
            active_confidence = None
            if args.modo == "yolo":
                raw_confidence = cv2.getTrackbarPos(CONFIDENCE_SELECTOR_NAME, WINDOW_NAME)
                confidence_percent = max(1, raw_confidence)
                if confidence_percent != raw_confidence:
                    cv2.setTrackbarPos(CONFIDENCE_SELECTOR_NAME, WINDOW_NAME, confidence_percent)
                active_confidence = confidence_percent / 100.0
                detector.confidence = active_confidence
            validator_config = monitoring.validator_config()
            validation = validate_instances(
                monitoring.filter_detections(detector.detect(frame), frame.shape),
                frame.shape,
                validator_config,
                min_confidence=active_confidence,
            )
            detections = validation.detections
            pile_analysis = pile_analyzer.analyze(detections)
            evaluation = stabilizer.update(monitoring.evaluate(detections, pile_analysis),
                context=(monitoring.rules_snapshot(), monitoring.roi_snapshot(), active_confidence, validator_config))
            current_count = len(detections)
            selected_camera = (
                camera_description(active_camera_option, camera_indices)
                if camera_mode
                else None
            )
            draw_overlay(
                frame,
                detections,
                selected_camera,
                camera_status if camera_status_frames > 0 else None,
                evaluation["alerts"],
                monitoring.roi_snapshot(),
                pile_analysis,
                active_confidence,
                validation.diagnostics(),
            )
            if writer is not None:
                writer_frame = frame
                if frame.shape[1] != width or frame.shape[0] != height:
                    writer_frame = cv2.resize(frame, (width, height))
                writer.write(writer_frame)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if camera_mode:
                requested_option = cv2.getTrackbarPos(
                    CAMERA_SELECTOR_NAME, WINDOW_NAME
                )
                if requested_option != active_camera_option:
                    requested_index = camera_indices[requested_option]
                    new_capture = cv2.VideoCapture(requested_index)
                    new_capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
                    new_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
                    new_ok, new_frame = (
                        new_capture.read() if new_capture.isOpened() else (False, None)
                    )
                    if new_ok and new_frame is not None:
                        capture.release()
                        capture = new_capture
                        frame = new_frame
                        ok = True
                        stabilizer.reset()
                        active_camera_option = requested_option
                        detector = create_detector()
                        camera_status = (
                            f"Camera alterada para {CAMERA_LABELS[requested_option]}"
                        )
                        camera_status_frames = 90
                        continue

                    new_capture.release()
                    cv2.setTrackbarPos(
                        CAMERA_SELECTOR_NAME, WINDOW_NAME, active_camera_option
                    )
                    camera_status = (
                        f"Camera indisponivel: {CAMERA_LABELS[requested_option]} "
                        f"(indice {requested_index})"
                    )
                    camera_status_frames = 120

            if camera_status_frames > 0:
                camera_status_frames -= 1
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Finalizado. Última contagem visível: {current_count}")
    return 0


def main() -> int:
    try:
        args = build_parser().parse_args()
        if args.servidor_mobile:
            from mobile_server import run_mobile_server

            mobile_model = args.modelo
            custom_model = Path("models/custom_seg_best.pt")
            if args.modelo == "yolov8n-seg.pt" and custom_model.exists():
                mobile_model = str(custom_model)
                print(f"Modelo personalizado selecionado automaticamente: {mobile_model}")
            return run_mobile_server(
                model_path=mobile_model,
                classes=args.classes,
                confidence=args.conf,
                mode=args.modo,
                min_area=args.area_min,
                port=args.porta,
            )
        return run(args)
    except (RuntimeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
