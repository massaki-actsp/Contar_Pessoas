"""Coleta de referências de pallet e amostras de segmentação."""
import csv
import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import yaml


def registrar(admin, dados, foto):
    tipo, destino = dados["origem"], dados["destino"]
    seq = dados["sequencia"].strip()
    if tipo not in ("real", "sintetico", "diagnostico"):
        raise ValueError("Origem inválida.")
    if destino not in ("avaliacao", "train", "val"):
        raise ValueError("Destino inválido.")
    if destino == "val" and tipo != "real":
        raise ValueError("Reserve a validação do treino para cenas reais.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", seq):
        raise ValueError("Use 1 a 64 letras sem acento, números, - ou _ na sequência.")
    total, altura = int(dados["total"]), int(dados["altura"])
    if not 0 <= altura <= total or bool(total) != bool(altura):
        raise ValueError("Confira o total e a altura. Use 0 e 0 para uma cena vazia.")
    tempo = int(dados.get("ms", "-1"))
    if tempo < -1:
        raise ValueError("Tempo inválido.")
    polys = json.loads(dados.get("polygons", "[]"))
    if not isinstance(polys, list) or (destino != "avaliacao" and len(polys) != total):
        raise ValueError("Finalize um contorno por saco antes de salvar para treino.")
    if destino == "avaliacao" and polys:
        raise ValueError("A avaliação recebe apenas as referências. Salve contornos no treino.")
    frame = cv2.imdecode(np.frombuffer(foto, np.uint8), cv2.IMREAD_COLOR) if foto else None
    if frame is None:
        raise ValueError("Quadro inválido.")
    digest = hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).hexdigest()
    root = admin.root
    registros = root / "coleta.csv"
    with admin.lock:
        if registros.exists():
            with registros.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    mesmo = row["sequencia"].casefold() == seq.casefold()
                    if mesmo and (row["destino"], row["origem"]) != (destino, tipo):
                        raise ValueError("Esta sequência já pertence a outra origem ou divisão.")
                    if mesmo and tempo >= 0 and int(row["ms"]) >= tempo:
                        raise ValueError("Selecione um instante posterior no vídeo.")
                    if row["hash"] == digest and (destino != "avaliacao" or not mesmo or tempo < 0):
                        raise ValueError("Imagem repetida na coleta.")
        if destino == "avaliacao":
            pasta = root / "avaliacao" / tipo
            (pasta / "imagens").mkdir(parents=True, exist_ok=True)
            path = pasta / "imagens" / (uuid4().hex + ".png")
            if not cv2.imwrite(str(path), frame):
                raise OSError("Falha ao gravar o quadro.")
            anexar(pasta / "casos.csv", dict(sequencia=seq, imagem="imagens/"+path.name,
                                             total=total, altura=altura))
        else:
            path = admin.save_sample(foto, "Acucar", polys, negative=not total, split_override=destino)
        anexar(registros, dict(sequencia=seq, imagem=path.relative_to(root).as_posix(),
                               total=total, altura=altura, origem=tipo, destino=destino,
                               ms=tempo, hash=digest))
    return dict(file=path.name, split=destino, instances=total)


def anexar(path, row):
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)


def pacote(admin):
    out = tempfile.SpooledTemporaryFile(max_size=8*1024*1024)
    with admin.lock, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        root = admin.root
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            pasta = admin.dataset / sub
            z.writestr("dataset/"+sub+"/", b"")
            for path in pasta.glob("*"):
                allowed = {".txt"} if sub.startswith("labels") else {".jpg", ".jpeg", ".png"}
                if path.is_file() and path.suffix.lower() in allowed and path.resolve().is_relative_to(root):
                    z.write(path, path.relative_to(root))
        if (admin.dataset / "data.yaml").exists():
            z.writestr("dataset/data.yaml", yaml.safe_dump(dict(
                train="images/train", val="images/val",
                names=dict(enumerate(admin._classes()))), allow_unicode=True))
        for path in [root/"coleta.csv", *(root/"avaliacao").glob("*/casos.csv"),
                     *(root/"avaliacao").glob("*/imagens/*.png")]:
            if path.is_file() and path.resolve().is_relative_to(root):
                z.write(path, path.relative_to(root))
    out.seek(0)
    return out


def instalar_editor(app, admin):
    from flask import request, jsonify, send_file

    @app.post("/api/admin/coleta")
    def coleta_pallet():
        try:
            return jsonify(registrar(admin, request.form, request.files["image"].read()))
        except (KeyError, ValueError, TypeError, cv2.error) as exc:
            return jsonify(error=str(exc)), 400
        except OSError:
            return jsonify(error="Falha de gravação. Verifique o espaço e as permissões."), 500

    @app.get("/api/admin/pacote")
    def exportar_coleta():
        if request.remote_addr not in ("127.0.0.1", "::1"):
            return jsonify(error="Abra o painel em localhost no computador servidor para exportar."), 403
        return send_file(pacote(admin), as_attachment=True, download_name="pallet.zip",
                         mimetype="application/zip")
