"""CLI do módulo de coleta e treinamento."""

import argparse
import sys
from pathlib import Path


DEFAULT_STOCK_CLASSES = ("pacote_acucar", "saco_cimento")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Coleta anotada e fine-tuning YOLOv8 Segment.")
    parser.add_argument("--classe", help="Nome da classe a coletar, por exemplo: capacete.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--modelo-base", default="yolov8n-seg.pt")
    parser.add_argument("--treinar-agora", action="store_true", help="Treina dataset existente sem abrir a webcam.")
    parser.add_argument(
        "--perfil-estoque",
        action="store_true",
        help="Coleta sequencial de pacote_acucar e saco_cimento (ou --classes-estoque).",
    )
    parser.add_argument(
        "--classes-estoque",
        nargs="+",
        default=list(DEFAULT_STOCK_CLASSES),
        metavar="CLASSE",
        help="Classes coletadas pelo perfil de estoque.",
    )
    parser.add_argument(
        "--listar-classes",
        action="store_true",
        help="Lista IDs e nomes cadastrados no dataset e encerra.",
    )
    return parser


def dataset_classes(dataset_dir: str | Path) -> list[str]:
    import yaml

    yaml_path = Path(dataset_dir) / "data.yaml"
    if not yaml_path.exists():
        return []
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = data.get("names", {})
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
    return [str(name) for name in names]


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.listar_classes:
            names = dataset_classes(args.dataset)
            if not names:
                print("Nenhuma classe cadastrada.")
            for class_id, name in enumerate(names):
                print(f"{class_id}: {name}")
            return 0

        should_train = args.treinar_agora
        if args.perfil_estoque and not args.treinar_agora:
            from .collector import WebcamCollector

            classes = list(dict.fromkeys(name.strip() for name in args.classes_estoque if name.strip()))
            if not classes:
                raise ValueError("Informe ao menos uma classe em --classes-estoque.")
            print("Fluxo de estoque:", ", ".join(classes))
            for index, class_name in enumerate(classes):
                is_last = index == len(classes) - 1
                print(f"\nColetando {index + 1}/{len(classes)}: {class_name}")
                collector = WebcamCollector(class_name, args.cam, args.dataset)
                action = collector.run_action(allow_next=not is_last)
                if action == "quit":
                    should_train = False
                    break
                if action == "train":
                    should_train = True
                    break
        elif not args.treinar_agora:
            if not args.classe:
                raise ValueError("Informe --classe ou use --perfil-estoque.")
            from .collector import WebcamCollector

            collector = WebcamCollector(args.classe, args.cam, args.dataset)
            should_train = collector.run()
        if should_train:
            from .trainer import train_segmentation_model

            model_path = train_segmentation_model(
                Path(args.dataset) / "data.yaml",
                epochs=args.epochs,
                base_model=args.modelo_base,
            )
            names = dataset_classes(args.dataset)
            class_ids = " ".join(str(index) for index in range(len(names)))
            print(f"\nModelo pronto: {model_path}")
            print("Classes:", ", ".join(f"{index}={name}" for index, name in enumerate(names)))
            print(f"Execute: python main.py --modelo \"{model_path}\" --classes {class_ids}")
        else:
            print("Coleta encerrada. As amostras permanecem no dataset.")
        return 0
    except (RuntimeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
