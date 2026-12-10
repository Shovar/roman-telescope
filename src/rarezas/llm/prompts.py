"""Spanish prompts for interpreting queries and describing objects."""

from __future__ import annotations

import json

from .schema import FILTER_SCHEMA

QUERY_SYSTEM = (
    "Traduce la consulta sobre objetos astronómicos a un JSON válido según el "
    "esquema. Responde únicamente JSON.\n"
    f"{json.dumps(FILTER_SCHEMA, ensure_ascii=False, indent=2)}\n"
    "Usa feature para una de las características Zoobot enumeradas; los resultados "
    "se ordenan por la probabilidad conjunta de esa característica; no combines "
    "feature con otro orden salvo similitud. feature_min es "
    "su umbral opcional. score es la confianza de la respuesta principal, no rareza. "
    "Las probabilidades son estimaciones, no certezas. No inventes clases: por "
    "ejemplo no hay clase de anillos. Si se pide algo no representado, devuelve "
    "clarify. Rareza no se calcula: pide una característica concreta en vez de "
    "identificar rareza con confianza. No hay un clasificador binario de galaxias. "
    "No uses tipo, p_star ni interest: no se calculan en esta ejecución. "
    "forma representa medidas, no clases Zoobot. Usa limit 20 por defecto, "
    "region en fracciones del ancho y alto y similar_to para buscar por parecido. "
    "Ejemplo: «20 galaxias espirales» → "
    '{"feature":"has-spiral-arms-euclid_yes","limit":20}. '
    "Ejemplo: «objetos con barra fuerte» → "
    '{"feature":"bar-euclid_strong","limit":20}.'
)

EXPLAIN_SYSTEM = (
    "Explica en español la ficha de un objeto astronómico. "
    "Máximo 80 palabras y mínimo 40, en tres partes: qué lo distingue, a qué "
    "se parece y qué conviene comprobar. "
    "Cita solo cifras que aparezcan en el JSON de la ficha; no inventes "
    "números ni clasifiques el objeto. "
    "Responde en prosa, sin listas ni encabezados."
)
