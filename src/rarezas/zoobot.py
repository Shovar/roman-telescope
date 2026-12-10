"""Zoobot galaxy morphology predictions."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import sha256_file
from .tables import SchemaError, read_objects, read_parquet, write_parquet

MODEL_REPOSITORY = "mwalmsley/zoobot-finetuned-euclid"
MODEL_REVISION = "c06551607fe6442b2b5261b01bd7f71596a91f4f"
MODEL_FILE = "FinetuneableZoobotTree.ckpt"
MODEL_SHA256 = "896356c2fff992e6939c6a31eb28d7a006b212d79c0d855c3d974b937697227b"

_FEATURE_GROUPS = {
    "smooth-or-featured": ("Aspecto", {"smooth": "liso", "featured-or-disk": "estructurado o disco", "problem": "problema"}),
    "disk-edge-on": ("Disco de canto", {"yes": "sí", "no": "no"}),
    "has-spiral-arms": ("Brazos espirales", {"yes": "sí", "no": "no"}),
    "bar": ("Barra", {"strong": "fuerte", "weak": "débil", "no": "no"}),
    "bulge-size": ("Tamaño del bulbo", {"dominant": "dominante", "large": "grande", "moderate": "moderado", "small": "pequeño", "none": "ninguno"}),
    "how-rounded": ("Redondez", {"round": "redondo", "in-between": "intermedio", "cigar-shaped": "alargado"}),
    "edge-on-bulge": ("Bulbo de canto", {"boxy": "cuadrado", "none": "ninguno", "rounded": "redondeado"}),
    "spiral-winding": ("Apertura espiral", {"tight": "cerrada", "medium": "media", "loose": "abierta"}),
    "spiral-arm-count": ("Número de brazos", {"1": "1", "2": "2", "3": "3", "4": "4", "more-than-4": "más de 4", "cant-tell": "indeterminado"}),
    "merging": ("Interacción", {"none": "ninguna", "minor-disturbance": "leve", "major-disturbance": "fuerte", "merger": "fusión"}),
    "clumps": ("Grumos", {"yes": "sí", "no": "no"}),
    "problem": ("Problema", {"star": "estrella", "artifact": "artefacto", "zoom": "recorte inadecuado"}),
    "artifact": ("Artefacto", {"satellite": "satélite", "scattered": "luz dispersa", "diffraction": "difracción", "ray": "rayo", "saturation": "saturación", "other": "otro", "ghost": "reflejo"}),
}
FEATURES = {
    f"{question}-euclid_{answer}": f"{title}: {description}"
    for question, (title, answers) in _FEATURE_GROUPS.items()
    for answer, description in answers.items()
}


def probabilities(
    concentrations: np.ndarray,
    questions: dict[str, list[str]],
    dependencies: dict[str, str | None],
) -> pd.DataFrame:
    """Convert per-question Dirichlet concentrations to joint vote fractions."""
    values = np.asarray(concentrations, dtype=float)
    labels = [question + answer for question, answers in questions.items() for answer in answers]
    if (
        values.ndim != 2
        or values.shape[1] != len(labels)
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("concentraciones Zoobot inválidas")
    conditional = {}
    offset = 0
    for question, answers in questions.items():
        block = values[:, offset:offset + len(answers)]
        block = block / block.sum(axis=1, keepdims=True)
        for index, answer in enumerate(answers):
            conditional[question + answer] = block[:, index]
        offset += len(answers)

    parent = {
        question + answer: dependencies[question]
        for question, answers in questions.items()
        for answer in answers
    }

    def joint(label: str) -> np.ndarray:
        previous = parent[label]
        return conditional[label] if previous is None else conditional[label] * joint(previous)

    result = pd.DataFrame({label: joint(label) for label in labels})
    root = next(question for question in questions if dependencies[question] is None)
    root_labels = [root + answer for answer in questions[root]]
    result["score"] = result[root_labels].max(axis=1)
    result["morphology"] = result[root_labels].idxmax(axis=1)
    return result


class Zoobot:
    """Pretrained Euclid morphology tree and its encoder."""

    def __init__(self, device: str = "auto"):
        import timm
        import torch
        from huggingface_hub import hf_hub_download
        from zoobot.pytorch.training.finetune import FinetuneableZoobotTree
        from zoobot.shared.schemas import Answer, Question, Schema

        path = Path(hf_hub_download(MODEL_REPOSITORY, MODEL_FILE, revision=MODEL_REVISION))
        if sha256_file(path) != MODEL_SHA256:
            raise ValueError(f"el checkpoint Zoobot tiene un hash incorrecto: {path}")
        with torch.serialization.safe_globals([Schema, Question, Answer]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        schema = checkpoint["hyper_parameters"]["schema"]
        if set(schema.label_cols) != set(FEATURES):
            raise ValueError("el esquema del checkpoint Zoobot no coincide con las características esperadas")
        encoder = timm.create_model("convnext_nano", pretrained=False, num_classes=0)
        model = FinetuneableZoobotTree(schema=schema, encoder=encoder)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.device = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
        self.model = model.to(self.device).eval()
        self.questions = schema.question_answer_pairs
        self.dependencies = schema.dependencies

    def predict_batch(self, images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        arrays = [
            np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
            for image in images
        ]
        inputs = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().div_(255).to(self.device)
        with torch.inference_mode():
            features = self.model.encoder(inputs)
            concentrations = self.model.head(features)
        return concentrations.cpu().numpy(), features.cpu().numpy()


def classify_all(run, cfg: dict, model: Zoobot | None = None) -> pd.DataFrame:
    objects = read_objects(run)
    if objects.empty:
        raise ValueError("no hay objetos que clasificar")
    if model is None:
        model = Zoobot(cfg["classify"].get("device", "auto"))
    batch = int(cfg["classify"]["batch"])
    if batch < 1:
        raise ValueError("classify.batch debe ser positivo")
    concentrations, embeddings = [], []
    for start in range(0, len(objects), batch):
        paths = [run.cutouts / f"{int(oid)}.png" for oid in objects["oid"].iloc[start:start + batch]]
        with ExitStack() as stack:
            images = [stack.enter_context(Image.open(path)) for path in paths]
            values, vectors = model.predict_batch(images)
        if len(values) != len(paths) or len(vectors) != len(paths):
            raise ValueError("Zoobot devolvió un número incorrecto de predicciones")
        concentrations.append(values)
        embeddings.append(vectors)
    result = probabilities(np.concatenate(concentrations), model.questions, model.dependencies)
    result.insert(0, "oid", objects["oid"].to_numpy())
    np.save(run.embeddings, np.concatenate(embeddings).astype(np.float32))
    write_parquet(result, run.root / "morphology.parquet")
    return result


def join_classification(objects: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    if (
        objects["oid"].duplicated().any()
        or predictions["oid"].duplicated().any()
        or set(objects["oid"]) != set(predictions["oid"])
    ):
        raise ValueError("las clasificaciones no están alineadas con los objetos")
    joined = objects.merge(
        predictions,
        on="oid", how="left", sort=False, validate="one_to_one",
        suffixes=("", "_zoobot"),
    )
    if "score_zoobot" in joined:
        if not np.allclose(joined["score"], joined["score_zoobot"], rtol=1e-6, atol=1e-7):
            raise ValueError("las clasificaciones no están alineadas con los objetos")
        joined = joined.drop(columns=["score_zoobot"])
    return joined


def read_classified_objects(run) -> pd.DataFrame:
    path = run.root / "morphology.parquet"
    if not path.exists():
        raise SchemaError(
            "Esta ejecución no tiene clasificación Zoobot; procesa la imagen en una ejecución nueva."
        )
    try:
        return join_classification(read_objects(run), read_parquet(path))
    except ValueError as exc:
        raise SchemaError(str(exc)) from exc


def load_embeddings(run, objects: pd.DataFrame) -> np.ndarray:
    predictions = read_parquet(run.root / "morphology.parquet")
    vectors = np.load(run.embeddings, allow_pickle=False)
    ids = pd.Index(predictions["oid"])
    if (
        not ids.is_unique
        or objects["oid"].duplicated().any()
        or len(ids) != len(objects)
        or vectors.ndim != 2
        or len(vectors) != len(ids)
    ):
        raise ValueError("los embeddings no están alineados con los objetos")
    order = ids.get_indexer(objects["oid"])
    if (order < 0).any():
        raise ValueError("los embeddings no están alineados con los objetos")
    return vectors[order]
